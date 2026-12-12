"""FastAPI application for PR-Sentry: webhook ingestion, repo indexing, and HITL approval."""

import hashlib
import hmac
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from app.agent import AgentState, build_triage_graph
from app.config import get_settings
from app.database import close_pool, get_db_conn, init_db
from app.indexer import index_repository
from app.schemas import (
    ApproveRunRequest,
    ApproveRunResponse,
    IndexRepoRequest,
    IndexRepoResponse,
    RunStatusResponse,
    SimulatedIncidentRequest,
    TriageReport,
    WebhookTriggerResponse,
)

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database schema and LangGraph checkpointer on startup."""
    init_db()
    yield
    close_pool()


app = FastAPI(
    title="PR-Sentry",
    description="Autonomous PR & CI Incident Triage Agent with Hybrid RRF and HITL Approval",
    version="1.0.0",
    lifespan=lifespan,
)


def _verify_github_signature(payload_body: bytes, signature_header: str | None, secret: str) -> bool:
    """Verify GitHub X-Hub-Signature-256 HMAC-SHA256 digest in constant time."""
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected_mac = hmac.new(
        key=secret.encode("utf-8"),
        msg=payload_body,
        digestmod=hashlib.sha256,
    ).hexdigest()
    expected_sig = f"sha256={expected_mac}"
    return hmac.compare_digest(expected_sig, signature_header)


def _create_run_record(
    thread_id: str,
    repo_name: str,
    repo_path: str,
    event_type: str,
) -> None:
    """Insert initial run tracking row in PostgreSQL."""
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO triage_runs (thread_id, repo_name, repo_path, event_type, status)
                VALUES (%s, %s, %s, %s, 'running')
                """,
                (thread_id, repo_name, repo_path, event_type),
            )


def _run_triage_background(initial_state: AgentState) -> None:
    """Execute the LangGraph triage workflow up to the HITL interrupt."""
    thread_id = initial_state["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}
    try:
        graph = build_triage_graph(with_checkpointer=True)
        graph.invoke(initial_state, config=config)
        logger.info("Triage run %s paused at HITL approval gate.", thread_id)
    except Exception as exc:
        logger.exception("Triage run %s failed: %s", thread_id, exc)
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE triage_runs
                    SET status = 'failed', feedback = %s, updated_at = NOW()
                    WHERE thread_id = %s
                    """,
                    (str(exc), thread_id),
                )


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness and database connectivity probe."""
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
    return {"status": "ok", "service": "pr-sentry"}


@app.post("/index-repo", response_model=IndexRepoResponse)
async def index_repo_endpoint(req: IndexRepoRequest) -> IndexRepoResponse:
    """Index a local or remote Git repository into pgvector + tsvector."""
    try:
        result = await run_in_threadpool(
            index_repository,
            repo_path=req.repo_path,
            repo_name=req.repo_name,
            git_url=req.git_url,
            clear_existing=req.clear_existing,
        )
        return IndexRepoResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        logger.exception("Repo indexing failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/webhooks/github", response_model=WebhookTriggerResponse, status_code=status.HTTP_202_ACCEPTED)
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
    x_github_event: str = Header(default="pull_request"),
) -> WebhookTriggerResponse:
    """
    Receive GitHub webhook events (pull_request, check_run, workflow_run) or simulated
    CI failure payloads signed with X-Hub-Signature-256.
    """
    raw_body = await request.body()
    if not _verify_github_signature(raw_body, x_hub_signature_256, settings.github_webhook_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Hub-Signature-256 signature.",
        )

    try:
        payload: dict[str, Any] = json.loads(raw_body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid JSON: {exc}")

    repo_obj = payload.get("repository") or {}
    repo_name = repo_obj.get("name") or payload.get("repo_name") or "default-repo"
    repo_path = repo_obj.get("local_path") or payload.get("repo_path") or f"./repos/{repo_name}"

    pr_obj = payload.get("pull_request") or {}
    pr_number = pr_obj.get("number") or payload.get("pr_number")
    title = (
        pr_obj.get("title")
        or (payload.get("check_run") or {}).get("name")
        or payload.get("title")
        or f"GitHub {x_github_event} incident"
    )

    diff_text = payload.get("diff_text") or ""
    if not diff_text and pr_obj.get("diff_url"):
        try:
            headers = {"Accept": "application/vnd.github.v3.diff"}
            if settings.github_token:
                headers["Authorization"] = f"Bearer {settings.github_token}"
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(pr_obj["diff_url"], headers=headers)
                if resp.status_code == 200:
                    diff_text = resp.text
        except Exception as exc:
            logger.warning("Could not fetch PR diff_url: %s", exc)

    ci_logs = (
        payload.get("ci_logs")
        or ((payload.get("check_run") or {}).get("output") or {}).get("summary")
        or ((payload.get("check_run") or {}).get("output") or {}).get("text")
        or ""
    )

    thread_id = f"triage-{uuid.uuid4().hex[:12]}"
    await run_in_threadpool(_create_run_record, thread_id, repo_name, repo_path, x_github_event)

    initial_state: AgentState = {
        "thread_id": thread_id,
        "repo_name": repo_name,
        "repo_path": repo_path,
        "event_type": x_github_event,
        "title": title,
        "pr_number": pr_number,
        "diff_text": diff_text,
        "ci_logs": ci_logs,
        "parsed_incident": None,
        "retrieved_chunks": [],
        "tool_outputs": [],
        "search_queries": [],
        "target_symbols": [],
        "iteration": 0,
        "grader_decision": None,
        "triage_report": None,
        "approved": None,
        "reviewer": "",
        "feedback": "",
        "published": False,
        "github_comment_url": None,
        "error": None,
    }

    background_tasks.add_task(_run_triage_background, initial_state)
    return WebhookTriggerResponse(
        thread_id=thread_id,
        status="queued",
        event_type=x_github_event,
        repo_name=repo_name,
        message="Triage agent queued in background; poll GET /runs/{thread_id} for HITL review.",
    )


@app.post("/incidents/simulate", response_model=WebhookTriggerResponse, status_code=status.HTTP_202_ACCEPTED)
async def simulate_incident(
    req: SimulatedIncidentRequest,
    background_tasks: BackgroundTasks,
) -> WebhookTriggerResponse:
    """Trigger a triage run directly with a simulated CI failure or PR diff payload."""
    thread_id = f"triage-{uuid.uuid4().hex[:12]}"
    await run_in_threadpool(_create_run_record, thread_id, req.repo_name, req.repo_path, "simulated_ci")

    initial_state: AgentState = {
        "thread_id": thread_id,
        "repo_name": req.repo_name,
        "repo_path": req.repo_path,
        "event_type": "simulated_ci",
        "title": req.title,
        "pr_number": req.pr_number,
        "diff_text": req.diff_text,
        "ci_logs": req.ci_logs,
        "parsed_incident": None,
        "retrieved_chunks": [],
        "tool_outputs": [],
        "search_queries": [],
        "target_symbols": [],
        "iteration": 0,
        "grader_decision": None,
        "triage_report": None,
        "approved": None,
        "reviewer": "",
        "feedback": "",
        "published": False,
        "github_comment_url": None,
        "error": None,
    }
    background_tasks.add_task(_run_triage_background, initial_state)
    return WebhookTriggerResponse(
        thread_id=thread_id,
        status="queued",
        event_type="simulated_ci",
        repo_name=req.repo_name,
        message="Simulated incident triage queued.",
    )


@app.get("/runs/{thread_id}", response_model=RunStatusResponse)
async def get_run_status(thread_id: str) -> RunStatusResponse:
    """Inspect persisted LangGraph state and triage report for a run."""
    def _fetch() -> RunStatusResponse:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM triage_runs WHERE thread_id = %s", (thread_id,))
                run_row = cur.fetchone()

        if not run_row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

        graph = build_triage_graph(with_checkpointer=True)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        values = snapshot.values if snapshot and snapshot.values else {}
        next_nodes = list(snapshot.next) if snapshot and snapshot.next else []

        report_dict = values.get("triage_report")
        report_model = TriageReport.model_validate(report_dict) if report_dict else None

        return RunStatusResponse(
            thread_id=thread_id,
            status=run_row["status"],
            repo_name=run_row["repo_name"],
            iteration=values.get("iteration", 0),
            triage_report=report_model,
            next_nodes=next_nodes,
            tool_outputs=values.get("tool_outputs", []),
            error=run_row["feedback"] if run_row["status"] == "failed" else None,
        )

    return await run_in_threadpool(_fetch)


@app.post("/runs/{thread_id}/approve", response_model=ApproveRunResponse)
async def approve_run(thread_id: str, req: ApproveRunRequest) -> ApproveRunResponse:
    """
    Human-in-the-Loop approval gate endpoint.
    Resumes the interrupted LangGraph run to publish the GitHub PR comment or log rejection.
    """
    def _resume() -> ApproveRunResponse:
        graph = build_triage_graph(with_checkpointer=True)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)

        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Checkpoint not found for thread_id.")

        if "human_approval_gate" not in (snapshot.next or ()):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Run is not awaiting approval (next={list(snapshot.next or ())}).",
            )

        graph.update_state(
            config,
            {
                "approved": req.approved,
                "reviewer": req.reviewer,
                "feedback": req.feedback,
            },
        )
        final_state = graph.invoke(None, config=config)

        report_dict = final_state.get("triage_report")
        report_model = TriageReport.model_validate(report_dict) if report_dict else None

        return ApproveRunResponse(
            thread_id=thread_id,
            status="approved" if req.approved else "rejected",
            published=bool(final_state.get("published", False)),
            github_comment_url=final_state.get("github_comment_url"),
            triage_report=report_model,
            feedback=req.feedback,
        )

    return await run_in_threadpool(_resume)
