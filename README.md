# PR-Sentry

[![CI](https://github.com/mehuldotdev/PR-Sentry/actions/workflows/ci.yml/badge.svg)](https://github.com/mehuldotdev/PR-Sentry/actions/workflows/ci.yml)

**PR-Sentry** is a production-grade, event-driven **Autonomous PR & CI Incident Triage Agent** built with FastAPI, LangGraph (`PostgresSaver`), PostgreSQL (`pgvector` + `tsvector` GIN), and Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`).

It ingests Git repositories on AST/function boundaries, verifies incoming GitHub webhooks via HMAC-SHA256, investigates root causes using Hybrid Reciprocal Rank Fusion (RRF) search and deterministic local Git/AST tools, pauses at a Human-in-the-Loop (HITL) checkpoint before publishing PR reviews, and ships with a 6-scenario deterministic evaluation harness.

---

## Live Demo & Benchmark

![PR-Sentry Webhook Triage & Eval Demo](docs/demo.gif)

---

## Directory Structure

```text
PR-Sentry/
├── .github/workflows/ci.yml # GitHub Actions CI (compile + pytest)
├── docker-compose.yml       # PostgreSQL 16 + pgvector with healthcheck
├── requirements.txt         # Python 3.11+ dependencies
├── pyproject.toml           # pytest configuration
├── .env.example             # Environment variable template
├── eval.py                  # 6-bug seeded repo fixture & benchmark runner
├── docs/
│   └── demo.gif             # Animated triage & benchmark demo
├── tests/
│   └── test_pr_sentry.py    # Offline unit tests
├── README.md
└── app/
    ├── __init__.py
    ├── config.py            # Typed Pydantic settings
    ├── schemas.py           # API & Gemini structured output schemas
    ├── database.py          # psycopg3 pool, pgvector/GIN DDL, PostgresSaver
    ├── indexer.py           # AST-aware chunker & Hybrid RRF retriever
    ├── tools.py             # git blame/log, symbol refs, AST patch verifier
    ├── agent.py             # LangGraph state machine & HITL interrupt
    └── main.py              # FastAPI endpoints & HMAC-SHA256 webhook layer
```

---

## System Architecture

```text
+-------------------+       X-Hub-Signature-256        +----------------------+
|  GitHub Webhook   | -------------------------------> |   FastAPI Gateway    |
|  or CI Runner     |       POST /webhooks/github      |  (BackgroundTasks)   |
+-------------------+                                  +----------+-----------+
                                                                  |
                                                                  v
+-----------------------------------------------------------------------------+
|                    LangGraph State Machine (PostgresSaver)                  |
|                                                                             |
|  [parse_diff_node] ---> [hybrid_retrieve_node] ---> [tool_execution_node]   |
|     (Gemini 3.5)          (pgvector + tsvector)     (git blame, refs)       |
|                                  ^                            |             |
|                                  |  insufficient (<2 iters)   v             |
|                                  +-------------------- [grader_node]        |
|                                                               | sufficient  |
|                                                               v             |
|  [END] <--- [human_approval_gate] <--- (HITL INTERRUPT) <--- [generate_report_node]
|                    ^                                          (AST syntax   |
|                    | POST /runs/{thread_id}/approve            verified)    |
+--------------------+--------------------------------------------------------+
                     |
                     v
+-----------------------------------------------------------------------------+
|                 PostgreSQL 16 + pgvector (docker-compose.yml)               |
|  - code_chunks: VECTOR(768) HNSW + GENERATED TSVECTOR GIN                   |
|  - checkpoints / checkpoint_blobs / checkpoint_writes (LangGraph state)     |
|  - triage_runs: HITL audit log & reviewer feedback                          |
+-----------------------------------------------------------------------------+
```

---

## Hybrid Code Search (Reciprocal Rank Fusion)

Code triage fails when retrieval relies solely on dense embeddings (which miss exact symbol names like `TokenBucketLimiter` or `process_batch`) or solely on keyword search (which misses semantic intent like "premature commit breaks atomicity").

PR-Sentry runs both in a single PostgreSQL CTE query:
1. **Dense Vector Search (`pgvector`)**: `gemini-embedding-001` (768-dim) cosine distance (`<=>`) indexed via `HNSW`.
2. **Sparse Lexical Search (`tsvector` + `GIN`)**: `websearch_to_tsquery` (with `OR`-token `to_tsquery` fallback) ranked by `ts_rank_cd` over `file_path || symbol_name || content`.
3. **Reciprocal Rank Fusion (RRF)**:
   $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{vec}}(d)} + \frac{1}{k + \text{rank}_{\text{fts}}(d)} \quad (k = 60)$$

Chunks are created by `app/indexer.py` using Python's `ast.parse` (extracting functions, methods, and classes intact) and declaration-boundary chunking for non-Python files, skipping lockfiles and binaries.

---

## Human-in-the-Loop (HITL) State Machine

1. **Triage Execution**: `graph.invoke(initial_state, config)` runs `parse_diff_node` -> `hybrid_retrieve_node` -> `tool_execution_node` -> `grader_node` (up to `MAX_GRADER_ITERATIONS=2` loops) -> `generate_report_node`.
2. **AST Gate**: `generate_report_node` runs `verify_patch_syntax` (`ast.parse`) on the proposed fix, performing one automatic repair pass if a `SyntaxError` is detected.
3. **Persistent Interrupt**: Graph compilation uses `interrupt_before=["human_approval_gate"]` backed by `PostgresSaver`. The run pauses cleanly and survives server restarts.
4. **Engineer Review**:
   - Inspect report: `GET /runs/{thread_id}`
   - Approve & publish (or reject with feedback): `POST /runs/{thread_id}/approve`
   - FastAPI calls `graph.update_state(...)` and `graph.invoke(None, config)` to resume `human_approval_gate`.

---

## Local Setup

### 1. Start PostgreSQL 16 + pgvector
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
docker compose up -d
```

### 2. Create Python 3.11+ Virtual Environment & Install Dependencies
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the FastAPI Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Index a Repository & Trigger Triage
```bash
# 1. Index local repository
curl -X POST http://localhost:8000/index-repo \
  -H "Content-Type: application/json" \
  -d '{"repo_path": "/path/to/your/repo", "repo_name": "my-service"}'

# 2. Trigger simulated CI failure (or send signed GitHub webhook to /webhooks/github)
curl -X POST http://localhost:8000/incidents/simulate \
  -H "Content-Type: application/json" \
  -d '{
    "repo_name": "my-service",
    "repo_path": "/path/to/your/repo",
    "title": "CI Failure in checkout",
    "ci_logs": "Traceback... ExpiredTokenError"
  }'

# 3. Poll run status at HITL gate
curl http://localhost:8000/runs/<thread_id>

# 4. Approve and publish review
curl -X POST http://localhost:8000/runs/<thread_id>/approve \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "reviewer": "staff-eng", "feedback": "LGTM, verified fix."}'
```

---

## Evaluation Harness (`eval.py`)

`eval.py` spins up a temporary Git repository with 6 seeded production backend bugs, indexes it, runs the full LangGraph agent, and scores localization accuracy, AST syntax validity, hallucination rate, and latency:

```bash
# Offline check (fixture repo + git blame + AST chunking)
python eval.py --dry-run

# Full end-to-end benchmark (requires running Postgres + GEMINI_API_KEY)
python eval.py
```

### Seeded Benchmark Results (`gemini-3.5-flash-lite` + `gemini-embedding-001`)

| ID | Bug Category | Target File & Function | Localized | AST Valid | Hallucinations | Latency (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `INC-01` | Async check-then-act race condition | `services/rate_limiter.py::consume` | PASS | YES | 0 | 6.86 |
| `INC-02` | Premature SQL commit / missing rollback | `services/orders_repo.py::transfer_inventory_and_record_order` | PASS | YES | 0 | 6.85 |
| `INC-03` | JWT `exp` seconds vs milliseconds mismatch | `auth/jwt_verifier.py::verify_access_token` | PASS | YES | 0 | 6.35 |
| `INC-04` | Kafka offset committed before message handling | `messaging/kafka_worker.py::process_batch` | PASS | YES | 0 | 6.82 |
| `INC-05` | Unhandled `null` JSON object (`TypeError`) | `api/webhook_handler.py::extract_customer_email` | PASS | YES | 0 | 7.05 |
| `INC-06` | Inverted exponential retry backoff | `clients/retry_client.py::compute_backoff_delay` | PASS | YES | 0 | 6.43 |

**Measured Summary (6 incidents, 13 fixture files / 43 AST chunks):**
- **Root-Cause Localization Accuracy:** `100.0%` (6/6)
- **Patch Syntax Validity:** `100.0%` (6/6)
- **False-Positive Hallucination Rate:** `0.0%` (0/6)
- **Mean End-to-End Latency:** `6.73s`
