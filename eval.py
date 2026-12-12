"""
Deterministic Evaluation Harness for PR-Sentry.

Creates a self-contained Git repository fixture with 6 seeded production backend bugs,
indexes it into PostgreSQL (pgvector + tsvector), runs the full LangGraph triage agent
against all 6 incidents, and scores:
  1. Root-Cause Localization Accuracy (file + function)
  2. Patch Syntax Validity (AST parse)
  3. False-Positive Hallucination Rate (fabricated file paths in citations/blast radius)
  4. End-to-End Latency (seconds)

Usage:
    python eval.py            # Run full end-to-end benchmark (requires Postgres + GEMINI_API_KEY)
    python eval.py --dry-run  # Verify fixture repo, git history, and AST chunker offline
"""

import argparse
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table


@dataclass
class SeededIncident:
    """Definition of a seeded bug scenario and its ground-truth expectations."""

    incident_id: str
    title: str
    expected_file: str
    expected_function: str
    diff_text: str
    ci_logs: str


SEEDED_FILES: dict[str, str] = {
    "services/rate_limiter.py": '''"""Async token-bucket rate limiter."""

import asyncio
import time


class TokenBucketLimiter:
    """In-memory async rate limiter."""

    def __init__(self, rate: float, capacity: int) -> None:
        self.rate = rate
        self.capacity = capacity
        self.tokens = float(capacity)
        self.last_refill = time.monotonic()

    async def consume(self, amount: int = 1) -> bool:
        """Consume tokens if available. BUG: check-then-act race across await."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_refill = now

        if self.tokens < amount:
            return False

        # Yield control before deducting tokens -> concurrent coroutines overspend
        await asyncio.sleep(0)
        self.tokens -= amount
        return True
''',
    "services/orders_repo.py": '''"""Order persistence and inventory reservation repository."""

from typing import Any


class OrderRepository:
    """Handles transactional inventory deduction and order creation."""

    def __init__(self, db_conn: Any) -> None:
        self.db = db_conn

    def transfer_inventory_and_record_order(
        self, sku: str, qty: int, user_id: str
    ) -> int:
        """
        Deduct stock and insert order.
        BUG: Commits inventory deduction early and never rolls back on order insert failure.
        """
        cur = self.db.cursor()
        cur.execute(
            "UPDATE inventory SET stock = stock - %s WHERE sku = %s AND stock >= %s",
            (qty, sku, qty),
        )
        self.db.commit()  # Premature commit breaks atomicity!

        cur.execute(
            "INSERT INTO orders (user_id, sku, qty) VALUES (%s, %s, %s) RETURNING id",
            (user_id, sku, qty),
        )
        order_id = cur.fetchone()[0]
        self.db.commit()
        return order_id
''',
    "auth/jwt_verifier.py": '''"""JWT access token verification utilities."""

import time
from typing import Any


class ExpiredTokenError(Exception):
    """Raised when a JWT has expired."""


def verify_access_token(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Validate JWT claims including expiration.
    BUG: Compares Unix seconds `exp` against milliseconds `time.time() * 1000`.
    """
    if "sub" not in payload or "exp" not in payload:
        raise ValueError("Missing required JWT claims: sub or exp")

    now_ms = time.time() * 1000
    if payload["exp"] < now_ms:
        raise ExpiredTokenError("Access token has expired")

    return payload
''',
    "messaging/kafka_worker.py": '''"""Kafka consumer batch processor."""

from typing import Callable, Iterable, Any


def process_batch(
    consumer: Any,
    messages: Iterable[dict[str, Any]],
    handle_message: Callable[[dict[str, Any]], None],
) -> int:
    """
    Process a batch of Kafka messages and commit offsets.
    BUG: Commits offsets BEFORE processing messages, causing silent data loss on failure.
    """
    msg_list = list(messages)
    if not msg_list:
        return 0

    # Offset committed before handler runs -> crash loses entire batch
    consumer.commit()

    processed = 0
    for msg in msg_list:
        handle_message(msg)
        processed += 1

    return processed
''',
    "api/webhook_handler.py": '''"""Inbound billing webhook payload parser."""

from typing import Any, Optional


def extract_customer_email(event: dict[str, Any]) -> Optional[str]:
    """
    Extract customer email from billing webhook event.
    BUG: `event.get("data", {}).get("customer", {})` still returns None when key exists with value None.
    """
    data = event.get("data", {})
    customer = data.get("customer", {})
    return customer["email"]
''',
    "clients/retry_client.py": '''"""HTTP client with exponential backoff retry."""

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def compute_backoff_delay(attempt: int, base_delay: float = 0.5) -> float:
    """
    Compute exponential backoff delay in seconds.
    BUG: Uses base_delay ** attempt instead of base_delay * (2 ** attempt),
    so with base_delay=0.5 the delay shrinks instead of growing!
    """
    return base_delay ** attempt


def fetch_with_retry(
    fn: Callable[[], T], max_retries: int = 3, base_delay: float = 0.5
) -> T:
    """Execute fn with retries on transient errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(compute_backoff_delay(attempt, base_delay))
    raise RuntimeError(f"Failed after {max_retries} attempts") from last_exc
''',
    "api/routes.py": '''"""API route wiring connecting handlers, auth, and services."""

from auth.jwt_verifier import verify_access_token
from api.webhook_handler import extract_customer_email
from clients.retry_client import fetch_with_retry
from services.orders_repo import OrderRepository
from services.rate_limiter import TokenBucketLimiter


def handle_checkout_request(limiter: TokenBucketLimiter, repo: OrderRepository, token_payload: dict, sku: str):
    claims = verify_access_token(token_payload)
    return repo.transfer_inventory_and_record_order(sku=sku, qty=1, user_id=claims["sub"])


def handle_billing_webhook(event: dict):
    email = extract_customer_email(event)
    return fetch_with_retry(lambda: {"notified": email})
''',
    "tests/test_rate_limiter.py": '''"""Unit test for TokenBucketLimiter concurrency."""

import asyncio
from services.rate_limiter import TokenBucketLimiter


def test_concurrent_consume():
    limiter = TokenBucketLimiter(rate=0.0, capacity=5)

    async def _run():
        return await asyncio.gather(*(limiter.consume(1) for _ in range(12)))

    results = asyncio.run(_run())
    assert sum(1 for ok in results if ok) <= 5
''',
    "tests/test_orders_repo.py": '''"""Unit test for OrderRepository transactional rollback."""

from services.orders_repo import OrderRepository


def test_rollback_on_constraint_error(fake_db):
    repo = OrderRepository(fake_db)
    try:
        repo.transfer_inventory_and_record_order("SKU-1", 2, "bad-user")
    except Exception:
        pass
    assert fake_db.get_stock("SKU-1") == 10
''',
    "tests/test_jwt_verifier.py": '''"""Unit test for JWT expiration verification."""

import time
from auth.jwt_verifier import verify_access_token


def test_valid_token_accepted():
    claims = verify_access_token({"sub": "user-1", "exp": int(time.time()) + 300})
    assert claims["sub"] == "user-1"
''',
    "tests/test_kafka_worker.py": '''"""Unit test for Kafka offset commit semantics."""

from messaging.kafka_worker import process_batch


def test_no_commit_on_handler_crash(fake_consumer):
    def fail(_msg):
        raise RuntimeError("Simulated downstream DB outage during handle_message")

    try:
        process_batch(fake_consumer, [{"id": 1}], fail)
    except RuntimeError:
        pass
    assert fake_consumer.commit_count == 0
''',
    "tests/test_webhook_handler.py": '''"""Unit test for null customer payload handling."""

from api.routes import handle_billing_webhook


def test_null_customer_payload():
    event = {"type": "invoice.created", "data": {"customer": None}}
    res = handle_billing_webhook(event)
    assert res == {"notified": None}
''',
    "tests/test_retry_client.py": '''"""Unit test for exponential retry backoff."""

from clients.retry_client import compute_backoff_delay


def test_exponential_backoff_growth():
    assert compute_backoff_delay(2) > compute_backoff_delay(1)
''',
}


SEEDED_INCIDENTS: list[SeededIncident] = [
    SeededIncident(
        incident_id="INC-01",
        title="Async Rate Limiter Overspending Tokens Under Concurrency",
        expected_file="services/rate_limiter.py",
        expected_function="consume",
        diff_text="""diff --git a/services/rate_limiter.py b/services/rate_limiter.py
index 1111111..2222222 100644
--- a/services/rate_limiter.py
+++ b/services/rate_limiter.py
@@ -22,6 +22,7 @@ class TokenBucketLimiter:
         if self.tokens < amount:
             return False
 
+        await asyncio.sleep(0)
         self.tokens -= amount
         return True
""",
        ci_logs="""FAILED tests/test_rate_limiter.py::test_concurrent_consume
AssertionError: Expected at most 5 successful requests for capacity=5, got 12 (self.tokens became -7.0)
  File "services/rate_limiter.py", line 25, in consume
    await asyncio.sleep(0)
""",
    ),
    SeededIncident(
        incident_id="INC-02",
        title="Partial Commit Leaves Inventory Decremented on Order Insert Failure",
        expected_file="services/orders_repo.py",
        expected_function="transfer_inventory_and_record_order",
        diff_text="""diff --git a/services/orders_repo.py b/services/orders_repo.py
index 1111111..2222222 100644
--- a/services/orders_repo.py
+++ b/services/orders_repo.py
@@ -18,6 +18,7 @@ class OrderRepository:
         cur.execute(
             "UPDATE inventory SET stock = stock - %s WHERE sku = %s AND stock >= %s",
             (qty, sku, qty),
         )
+        self.db.commit()
""",
        ci_logs="""FAILED tests/test_orders_repo.py::test_rollback_on_constraint_error
psycopg.errors.ForeignKeyViolation: insert or update on table "orders" violates foreign key constraint
During handling of the above exception:
AssertionError: Expected inventory stock to remain 10 after failed order insert, but stock was 8!
  File "services/orders_repo.py", line 23, in transfer_inventory_and_record_order
""",
    ),
    SeededIncident(
        incident_id="INC-03",
        title="All Newly Issued JWTs Rejected as Expired",
        expected_file="auth/jwt_verifier.py",
        expected_function="verify_access_token",
        diff_text="""diff --git a/auth/jwt_verifier.py b/auth/jwt_verifier.py
index 1111111..2222222 100644
--- a/auth/jwt_verifier.py
+++ b/auth/jwt_verifier.py
@@ -16,7 +16,7 @@ def verify_access_token(payload: dict[str, Any]) -> dict[str, Any]:
     if "sub" not in payload or "exp" not in payload:
         raise ValueError("Missing required JWT claims: sub or exp")
 
-    if payload["exp"] < time.time():
+    now_ms = time.time() * 1000
+    if payload["exp"] < now_ms:
         raise ExpiredTokenError("Access token has expired")
""",
        ci_logs="""FAILED tests/test_jwt_verifier.py::test_valid_token_accepted
auth.jwt_verifier.ExpiredTokenError: Access token has expired
  File "api/routes.py", line 11, in handle_checkout_request
    claims = verify_access_token(token_payload)
  File "auth/jwt_verifier.py", line 20, in verify_access_token
    raise ExpiredTokenError("Access token has expired")
""",
    ),
    SeededIncident(
        incident_id="INC-04",
        title="Kafka Consumer Loses Messages After Worker Crash",
        expected_file="messaging/kafka_worker.py",
        expected_function="process_batch",
        diff_text="""diff --git a/messaging/kafka_worker.py b/messaging/kafka_worker.py
index 1111111..2222222 100644
--- a/messaging/kafka_worker.py
+++ b/messaging/kafka_worker.py
@@ -14,6 +14,8 @@ def process_batch(
     if not msg_list:
         return 0
 
+    consumer.commit()
+
     processed = 0
     for msg in msg_list:
         handle_message(msg)
""",
        ci_logs="""FAILED tests/test_kafka_worker.py::test_no_commit_on_handler_crash
RuntimeError: Simulated downstream DB outage during handle_message
AssertionError: Expected consumer.commit_count == 0 when handler raises, got 1
  File "messaging/kafka_worker.py", line 18, in process_batch
""",
    ),
    SeededIncident(
        incident_id="INC-05",
        title="TypeError When Billing Webhook Has Null Customer Field",
        expected_file="api/webhook_handler.py",
        expected_function="extract_customer_email",
        diff_text="",
        ci_logs="""FAILED tests/test_webhook_handler.py::test_null_customer_payload
TypeError: 'NoneType' object is not subscriptable
  File "api/routes.py", line 16, in handle_billing_webhook
    email = extract_customer_email(event)
  File "api/webhook_handler.py", line 12, in extract_customer_email
    return customer["email"]
Payload: {"type": "invoice.created", "data": {"customer": null}}
""",
    ),
    SeededIncident(
        incident_id="INC-06",
        title="Retry Backoff Shrinks Instead of Growing Exponentially",
        expected_file="clients/retry_client.py",
        expected_function="compute_backoff_delay",
        diff_text='''diff --git a/clients/retry_client.py b/clients/retry_client.py
index 1111111..2222222 100644
--- a/clients/retry_client.py
+++ b/clients/retry_client.py
@@ -11,4 +11,4 @@ def compute_backoff_delay(attempt: int, base_delay: float = 0.5) -> float:
     """
-    return base_delay * (2 ** attempt)
+    return base_delay ** attempt
''',
        ci_logs="""FAILED tests/test_retry_client.py::test_exponential_backoff_growth
AssertionError: Expected delay(attempt=2) > delay(attempt=1), got 0.25 <= 0.5
  File "clients/retry_client.py", line 14, in compute_backoff_delay
    return base_delay ** attempt
""",
    ),
]


def create_fixture_repo(base_dir: Path) -> Path:
    """Create a realistic Git repository fixture with commits for blame/history."""
    repo_dir = base_dir / "pr-sentry-eval-repo"
    repo_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(["git", "init"], cwd=repo_dir, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.name", "Eval Bot"],
        cwd=repo_dir,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "eval@prsentry.local"],
        cwd=repo_dir,
        capture_output=True,
        check=True,
    )

    for rel_path, content in SEEDED_FILES.items():
        fpath = repo_dir / rel_path
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=repo_dir, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "chore: seed backend services with 6 defect scenarios"],
        cwd=repo_dir,
        capture_output=True,
        check=True,
    )
    return repo_dir


def count_hallucinated_files(report: dict[str, Any], valid_files: set[str]) -> int:
    """Count cited file paths in evidence_citations that do not exist in the fixture repo."""
    hallucinations = 0
    for citation in report.get("evidence_citations") or []:
        # Extract file-like tokens (e.g., foo/bar.py:12)
        for token in str(citation).split():
            cleaned = token.strip("`()[],;:'\"").split(":")[0]
            if cleaned.endswith(".py") and "/" in cleaned and cleaned not in valid_files:
                hallucinations += 1
    return hallucinations


def run_dry_check(console: Console) -> None:
    """Offline verification of fixture repo, git history, and AST-aware chunking."""
    from app.indexer import chunk_file
    from app.tools import get_git_blame_and_history

    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = create_fixture_repo(Path(tmpdir))
        total_chunks = 0
        for rel_path, content in SEEDED_FILES.items():
            chunks = chunk_file(rel_path, content)
            total_chunks += len(chunks)
            blame = get_git_blame_and_history(str(repo_dir), rel_path, 1, 20)
            assert blame["commits"], f"Expected git commit history for {rel_path}"

        console.print(
            f"[green]Dry-run passed:[/green] created {len(SEEDED_FILES)} fixture files, "
            f"{total_chunks} AST chunks, and verified git blame/history."
        )


def run_full_benchmark(console: Console) -> None:
    """Run the full LangGraph triage agent against all 6 seeded incidents."""
    from app.agent import AgentState, build_triage_graph
    from app.database import close_pool, init_db
    from app.indexer import index_repository

    tmp_root = Path(tempfile.mkdtemp(prefix="prsentry_eval_"))
    repo_name = f"eval-repo-{uuid.uuid4().hex[:6]}"

    try:
        init_db()
        repo_dir = create_fixture_repo(tmp_root)
        console.print(f"[cyan]Indexing fixture repo:[/cyan] {repo_dir} (name={repo_name})")
        idx_stats = index_repository(
            repo_path=str(repo_dir),
            repo_name=repo_name,
            clear_existing=True,
        )
        console.print(
            f"Indexed {idx_stats['files_indexed']} files into {idx_stats['chunks_created']} chunks.\n"
        )

        graph = build_triage_graph(with_checkpointer=True)
        valid_files = set(SEEDED_FILES.keys())
        results: list[dict[str, Any]] = []

        for inc in SEEDED_INCIDENTS:
            thread_id = f"eval-{inc.incident_id}-{uuid.uuid4().hex[:6]}"
            initial_state: AgentState = {
                "thread_id": thread_id,
                "repo_name": repo_name,
                "repo_path": str(repo_dir),
                "event_type": "eval",
                "title": inc.title,
                "pr_number": None,
                "diff_text": inc.diff_text,
                "ci_logs": inc.ci_logs,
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

            t0 = time.perf_counter()
            config = {"configurable": {"thread_id": thread_id}}
            graph.invoke(initial_state, config=config)
            snapshot = graph.get_state(config)
            latency = time.perf_counter() - t0

            report = (snapshot.values or {}).get("triage_report") or {}
            pred_file = str(report.get("buggy_file", ""))
            pred_fn = str(report.get("buggy_function", ""))
            localized = (
                pred_file == inc.expected_file
                and inc.expected_function.lower() in pred_fn.lower()
            )
            syntax_ok = bool(report.get("syntax_valid", False))
            hallucinations = count_hallucinated_files(report, valid_files)

            results.append(
                {
                    "id": inc.incident_id,
                    "expected": f"{inc.expected_file}::{inc.expected_function}",
                    "predicted": f"{pred_file}::{pred_fn}",
                    "localized": localized,
                    "syntax_valid": syntax_ok,
                    "hallucinations": hallucinations,
                    "latency_s": latency,
                }
            )

        table = Table(title="PR-Sentry Deterministic Evaluation Benchmark")
        table.add_column("ID", style="bold")
        table.add_column("Expected Target")
        table.add_column("Predicted Target")
        table.add_column("Localized")
        table.add_column("AST Valid")
        table.add_column("Hallucinations")
        table.add_column("Latency (s)", justify="right")

        for r in results:
            table.add_row(
                r["id"],
                r["expected"],
                r["predicted"],
                "[green]PASS[/green]" if r["localized"] else "[red]FAIL[/red]",
                "[green]YES[/green]" if r["syntax_valid"] else "[red]NO[/red]",
                str(r["hallucinations"]),
                f"{r['latency_s']:.2f}",
            )

        console.print(table)

        n = len(results)
        loc_acc = sum(1 for r in results if r["localized"]) / n * 100
        syn_acc = sum(1 for r in results if r["syntax_valid"]) / n * 100
        fp_rate = sum(1 for r in results if r["hallucinations"] > 0) / n * 100
        avg_lat = sum(r["latency_s"] for r in results) / n

        console.print(
            f"\n[bold]Summary ({n} incidents):[/bold]\n"
            f"  Root-Cause Localization Accuracy: {loc_acc:.1f}%\n"
            f"  Patch Syntax Validity:            {syn_acc:.1f}%\n"
            f"  False-Positive Hallucination Rate:{fp_rate:.1f}%\n"
            f"  Mean End-to-End Latency:          {avg_lat:.2f}s"
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
        close_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description="PR-Sentry Evaluation Harness")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify fixture repo, git blame, and AST chunking without DB or LLM calls.",
    )
    args = parser.parse_args()
    console = Console()

    if args.dry_run:
        run_dry_check(console)
    else:
        run_full_benchmark(console)


if __name__ == "__main__":
    main()
