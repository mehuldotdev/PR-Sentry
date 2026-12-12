"""LangGraph Autonomous PR & CI Incident Triage Agent with HITL interrupt."""

import json
import logging
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.config import get_settings
from app.database import get_checkpointer, get_db_conn
from app.indexer import hybrid_search
from app.schemas import GraderDecision, ParsedIncident, TriageReport
from app.tools import (
    find_symbol_references,
    get_git_blame_and_history,
    verify_patch_syntax,
)

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """Persistent LangGraph state for a single PR/CI triage run."""

    thread_id: str
    repo_name: str
    repo_path: str
    event_type: str
    title: str
    pr_number: Optional[int]
    diff_text: str
    ci_logs: str
    parsed_incident: Optional[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    tool_outputs: list[dict[str, Any]]
    search_queries: list[str]
    target_symbols: list[str]
    iteration: int
    grader_decision: Optional[dict[str, Any]]
    triage_report: Optional[dict[str, Any]]
    approved: Optional[bool]
    reviewer: str
    feedback: str
    published: bool
    github_comment_url: Optional[str]
    error: Optional[str]


def _extract_retry_delay(exc: Exception, default_delay: float) -> float:
    """Parse server-suggested retryDelay seconds from Gemini 429 error text."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    if match:
        return min(65.0, float(match.group(1)) + 1.5)
    return default_delay


def _call_gemini_structured(prompt: str, schema: type[BaseModel]) -> BaseModel:
    """Invoke Gemini with strict Pydantic structured output and 429 backoff retries."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    client = genai.Client(api_key=settings.gemini_api_key)
    max_attempts = 4

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            if response.parsed is not None:
                return response.parsed
            return schema.model_validate_json(response.text)
        except (genai_errors.ClientError, genai_errors.ServerError) as exc:
            status_code = getattr(exc, "code", None)
            if status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
                default_wait = 15.0 * (attempt + 1) if status_code == 429 else 4.0 * (attempt + 1)
                delay = _extract_retry_delay(exc, default_delay=default_wait)
                logger.warning("Gemini API %s transient error; retrying in %.1fs...", status_code, delay)
                time.sleep(delay)
                continue
            raise


def _update_run_status(
    thread_id: str,
    status: str,
    reviewer: str = "",
    feedback: str = "",
    github_comment_url: str = "",
) -> None:
    """Persist run status metadata in triage_runs table."""
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE triage_runs
                SET status = %s,
                    reviewer = CASE WHEN %s <> '' THEN %s ELSE reviewer END,
                    feedback = CASE WHEN %s <> '' THEN %s ELSE feedback END,
                    github_comment_url = CASE WHEN %s <> '' THEN %s ELSE github_comment_url END,
                    updated_at = NOW()
                WHERE thread_id = %s
                """,
                (
                    status,
                    reviewer,
                    reviewer,
                    feedback,
                    feedback,
                    github_comment_url,
                    github_comment_url,
                    thread_id,
                ),
            )


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------


def parse_diff_node(state: AgentState) -> dict[str, Any]:
    """Parse incoming PR diff and/or CI stack trace into files, symbols, and queries."""
    prompt = f"""You are a Staff Incident Triage Engineer.
Analyze the following PR diff and/or CI failure logs and extract structured investigation targets.

Title: {state.get('title', '')}
Event Type: {state.get('event_type', '')}

--- PR DIFF ---
{state.get('diff_text', '')[:12000]}

--- CI LOGS / STACK TRACE ---
{state.get('ci_logs', '')[:12000]}

Extract:
1. affected_files: relative file paths mentioned in the diff or traceback.
2. symbols: exact function, method, class, or variable names involved.
3. error_signatures: exception names, error strings, or failed assertions.
4. search_queries: 2-4 concise queries (combining exact symbol names and semantic concepts) to search the codebase.
5. summary: concise technical summary of the failure.
"""
    parsed: ParsedIncident = _call_gemini_structured(prompt, ParsedIncident)
    queries = list(parsed.search_queries)
    if not queries:
        queries = [parsed.summary] + parsed.symbols[:2]

    return {
        "parsed_incident": parsed.model_dump(),
        "search_queries": queries,
        "target_symbols": parsed.symbols[:5],
        "iteration": 0,
    }


def hybrid_retrieve_node(state: AgentState) -> dict[str, Any]:
    """Query PostgreSQL Hybrid RRF index (pgvector + tsvector) and merge results."""
    repo_name = state["repo_name"]
    queries = state.get("search_queries") or []
    existing = state.get("retrieved_chunks") or []

    by_key: dict[tuple[str, int, int], dict[str, Any]] = {
        (c["file_path"], c["start_line"], c["end_line"]): c for c in existing
    }

    for q in queries[:3]:
        if not q.strip():
            continue
        hits = hybrid_search(repo_name=repo_name, query=q, top_k=6)
        for hit in hits:
            key = (hit["file_path"], hit["start_line"], hit["end_line"])
            prev = by_key.get(key)
            if prev is None or hit["rrf_score"] > prev.get("rrf_score", 0.0):
                by_key[key] = hit

    merged = sorted(by_key.values(), key=lambda x: x.get("rrf_score", 0.0), reverse=True)[:15]
    return {"retrieved_chunks": merged}


def tool_execution_node(state: AgentState) -> dict[str, Any]:
    """Run deterministic local git blame/history and symbol reference tools."""
    repo_path = state["repo_path"]
    repo_name = state["repo_name"]
    parsed = state.get("parsed_incident") or {}
    retrieved = state.get("retrieved_chunks") or []
    tool_outputs = list(state.get("tool_outputs") or [])

    # Determine target files for git blame & history
    candidate_files: list[str] = list(parsed.get("affected_files") or [])
    for chunk in retrieved[:3]:
        if chunk["file_path"] not in candidate_files:
            candidate_files.append(chunk["file_path"])

    seen_blame_files = {
        out["file_path"]
        for out in tool_outputs
        if out.get("tool") == "get_git_blame_and_history"
    }

    for fpath in candidate_files[:3]:
        if fpath in seen_blame_files:
            continue
        # Find matching chunk line range if available
        matching_chunk = next((c for c in retrieved if c["file_path"] == fpath), None)
        l_start = matching_chunk["start_line"] if matching_chunk else 1
        l_end = matching_chunk["end_line"] if matching_chunk else 60
        blame_res = get_git_blame_and_history(
            repo_path=repo_path,
            file_path=fpath,
            line_start=l_start,
            line_end=l_end,
        )
        tool_outputs.append({"tool": "get_git_blame_and_history", **blame_res})

    # Find symbol references for blast radius
    seen_symbols = {
        out["symbol_name"]
        for out in tool_outputs
        if out.get("tool") == "find_symbol_references"
    }
    for sym in (state.get("target_symbols") or [])[:4]:
        if sym in seen_symbols:
            continue
        ref_res = find_symbol_references(repo_name=repo_name, symbol_name=sym, limit=15)
        tool_outputs.append({"tool": "find_symbol_references", **ref_res})

    return {"tool_outputs": tool_outputs}


def grader_node(state: AgentState) -> dict[str, Any]:
    """Evaluate whether gathered context is sufficient to prove root cause."""
    settings = get_settings()
    iteration = state.get("iteration", 0) + 1

    chunks_summary = "\n\n".join(
        f"[{c['file_path']}:{c['start_line']}-{c['end_line']}] ({c['symbol_name']}, rrf={c['rrf_score']:.4f})\n{c['content'][:1500]}"
        for c in (state.get("retrieved_chunks") or [])[:10]
    )
    tools_summary = json.dumps(state.get("tool_outputs") or [], indent=2)[:8000]

    prompt = f"""You are a Staff Engineer reviewing evidence gathered for an incident triage.
Determine whether the retrieved code and tool outputs are SUFFICIENT to pinpoint the exact buggy file, buggy function, root cause, blast radius, and a syntactically valid fix.

Iteration: {iteration} / {settings.max_grader_iterations}
Parsed Incident: {json.dumps(state.get('parsed_incident') or {})}
CI Logs: {state.get('ci_logs', '')[:3000]}

--- RETRIEVED CODE CHUNKS ---
{chunks_summary}

--- TOOL OUTPUTS (GIT BLAME & SYMBOL REFERENCES) ---
{tools_summary}

If context is incomplete and another retrieval pass would help, set is_sufficient=False and provide refined_queries and target_symbols.
"""
    decision: GraderDecision = _call_gemini_structured(prompt, GraderDecision)

    updates: dict[str, Any] = {
        "iteration": iteration,
        "grader_decision": decision.model_dump(),
    }
    if not decision.is_sufficient and iteration < settings.max_grader_iterations:
        if decision.refined_queries:
            updates["search_queries"] = decision.refined_queries
        if decision.target_symbols:
            updates["target_symbols"] = decision.target_symbols

    return updates


def route_after_grader(
    state: AgentState,
) -> Literal["hybrid_retrieve_node", "generate_report_node"]:
    """Loop back to hybrid_retrieve_node if context is insufficient and under max iterations."""
    settings = get_settings()
    decision = state.get("grader_decision") or {}
    iteration = state.get("iteration", 1)
    if not decision.get("is_sufficient", True) and iteration < settings.max_grader_iterations:
        return "hybrid_retrieve_node"
    return "generate_report_node"


def generate_report_node(state: AgentState) -> dict[str, Any]:
    """Synthesize final structured TriageReport and verify patch syntax via AST."""
    chunks_context = "\n\n".join(
        f"=== {c['file_path']}:{c['start_line']}-{c['end_line']} ({c['symbol_name']}) ===\n{c['content']}"
        for c in (state.get("retrieved_chunks") or [])[:12]
    )
    tools_context = json.dumps(state.get("tool_outputs") or [], indent=2)[:10000]

    # Also read full content of top affected file if it exists locally for accurate patching
    full_file_hint = ""
    parsed = state.get("parsed_incident") or {}
    for rel in (parsed.get("affected_files") or [])[:2]:
        candidate = Path(state["repo_path"]) / rel
        if candidate.exists() and candidate.is_file():
            content = candidate.read_text(encoding="utf-8", errors="replace")
            full_file_hint += f"\n=== FULL LOCAL FILE: {rel} ===\n{content[:12000]}\n"

    prompt = f"""You are a Staff AI & Distributed Systems Engineer producing a production incident triage report.
Use ONLY facts observed in the diff, CI logs, retrieved code, and tool outputs.

Title: {state.get('title', '')}
Diff: {state.get('diff_text', '')[:6000]}
CI Logs: {state.get('ci_logs', '')[:6000]}

--- RETRIEVED CODE ---
{chunks_context}

--- FULL AFFECTED FILES ---
{full_file_hint}

--- TOOL OUTPUTS ---
{tools_context}

Produce a TriageReport:
- buggy_file: exact relative path of the primary buggy file.
- buggy_function: exact function or method name (without class prefix if standalone, or ClassName.method_name).
- root_cause: precise technical explanation citing exact variables/lines/commits.
- severity: critical, high, medium, or low.
- blast_radius: callers/endpoints/modules found via find_symbol_references.
- verified_diff_patch: clean unified diff showing the minimal fix.
- proposed_full_file: the complete, valid corrected file content for buggy_file so AST verification can parse it.
- confidence_score: 0.0 to 1.0.
- evidence_citations: list of file:line references and commit SHAs.
"""
    report: TriageReport = _call_gemini_structured(prompt, TriageReport)

    # Deterministic AST syntax verification
    patch_input = report.proposed_full_file.strip() or report.verified_diff_patch
    syntax_res = verify_patch_syntax(
        file_path=report.buggy_file,
        proposed_patch=patch_input,
        repo_path=state["repo_path"],
    )

    # One self-correction attempt if AST syntax check fails
    if not syntax_res["valid"]:
        repair_prompt = f"""The previous patch for {report.buggy_file} failed AST syntax verification:
Error: {syntax_res['error']} at line {syntax_res['line']}

Fix the syntax error and return the corrected TriageReport with valid proposed_full_file and verified_diff_patch.
Original proposed_full_file:
{patch_input[:12000]}
"""
        report = _call_gemini_structured(repair_prompt, TriageReport)
        patch_input = report.proposed_full_file.strip() or report.verified_diff_patch
        syntax_res = verify_patch_syntax(
            file_path=report.buggy_file,
            proposed_patch=patch_input,
            repo_path=state["repo_path"],
        )

    report.syntax_valid = bool(syntax_res["valid"])
    tool_outputs = list(state.get("tool_outputs") or [])
    tool_outputs.append({"tool": "verify_patch_syntax", **syntax_res})

    _update_run_status(state["thread_id"], status="awaiting_approval")

    return {
        "triage_report": report.model_dump(),
        "tool_outputs": tool_outputs,
    }


def _infer_github_repo_slug(repo_path: str) -> Optional[str]:
    """Extract owner/repo slug from git remote origin URL if present."""
    proc = subprocess.run(
        ["git", "-C", repo_path, "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    url = proc.stdout.strip()
    match = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", url)
    return match.group(1) if match else None


def human_approval_gate(state: AgentState) -> dict[str, Any]:
    """
    HITL gate executed AFTER human approval/rejection resumes the graph.
    Publishes GitHub PR review comment when approved, or logs rejection feedback.
    """
    settings = get_settings()
    approved = bool(state.get("approved", False))
    reviewer = state.get("reviewer") or "staff-engineer"
    feedback = state.get("feedback") or ""
    report = state.get("triage_report") or {}

    if not approved:
        _update_run_status(
            state["thread_id"],
            status="rejected",
            reviewer=reviewer,
            feedback=feedback,
        )
        return {
            "published": False,
            "github_comment_url": None,
        }

    comment_body = (
        f"## PR-Sentry Automated Incident Triage\n\n"
        f"**Severity:** `{report.get('severity', 'unknown').upper()}` | "
        f"**Confidence:** `{report.get('confidence_score', 0.0):.2f}` | "
        f"**AST Syntax Valid:** `{report.get('syntax_valid', False)}`\n\n"
        f"**Buggy Location:** `{report.get('buggy_file')}` -> `{report.get('buggy_function')}`\n\n"
        f"### Root Cause\n{report.get('root_cause', '')}\n\n"
        f"### Blast Radius\n"
        + "\n".join(f"- `{item}`" for item in report.get("blast_radius", []))
        + f"\n\n### Verified Patch\n```diff\n{report.get('verified_diff_patch', '')}\n```\n\n"
        f"_Approved by `{reviewer}`"
        + (f" — {feedback}" if feedback else "")
        + "_"
    )

    comment_url = f"local://triage-reviews/{state['thread_id']}"
    pr_number = state.get("pr_number")
    slug = _infer_github_repo_slug(state["repo_path"])

    if settings.github_token and pr_number and slug:
        api_url = f"https://api.github.com/repos/{slug}/issues/{pr_number}/comments"
        try:
            resp = httpx.post(
                api_url,
                headers={
                    "Authorization": f"Bearer {settings.github_token}",
                    "Accept": "application/vnd.github+json",
                },
                json={"body": comment_body},
                timeout=15.0,
            )
            if resp.status_code in (200, 201):
                comment_url = resp.json().get("html_url", comment_url)
            else:
                logger.warning("GitHub comment API returned %s: %s", resp.status_code, resp.text)
        except Exception as exc:
            logger.warning("Failed to post GitHub PR comment: %s", exc)

    _update_run_status(
        state["thread_id"],
        status="approved",
        reviewer=reviewer,
        feedback=feedback,
        github_comment_url=comment_url,
    )
    return {
        "published": True,
        "github_comment_url": comment_url,
    }


def build_triage_graph(with_checkpointer: bool = True):
    """Build and compile the LangGraph PR-Sentry triage state machine."""
    builder = StateGraph(AgentState)

    builder.add_node("parse_diff_node", parse_diff_node)
    builder.add_node("hybrid_retrieve_node", hybrid_retrieve_node)
    builder.add_node("tool_execution_node", tool_execution_node)
    builder.add_node("grader_node", grader_node)
    builder.add_node("generate_report_node", generate_report_node)
    builder.add_node("human_approval_gate", human_approval_gate)

    builder.add_edge(START, "parse_diff_node")
    builder.add_edge("parse_diff_node", "hybrid_retrieve_node")
    builder.add_edge("hybrid_retrieve_node", "tool_execution_node")
    builder.add_edge("tool_execution_node", "grader_node")
    builder.add_conditional_edges(
        "grader_node",
        route_after_grader,
        {
            "hybrid_retrieve_node": "hybrid_retrieve_node",
            "generate_report_node": "generate_report_node",
        },
    )
    builder.add_edge("generate_report_node", "human_approval_gate")
    builder.add_edge("human_approval_gate", END)

    if with_checkpointer:
        checkpointer = get_checkpointer()
        return builder.compile(
            checkpointer=checkpointer,
            interrupt_before=["human_approval_gate"],
        )
    return builder.compile(interrupt_before=["human_approval_gate"])
