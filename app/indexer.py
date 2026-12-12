"""AST-aware repository indexer and PostgreSQL Hybrid RRF (pgvector + tsvector) retriever."""

import ast
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import get_settings
from app.database import get_db_conn

logger = logging.getLogger(__name__)

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "env",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".next",
    ".tox",
    "target",
    "coverage",
}

SKIP_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
    "uv.lock",
    "go.sum",
    "composer.lock",
    ".ds_store",
}

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z",
    ".whl", ".so", ".dylib", ".dll", ".exe", ".bin",
    ".pyc", ".pyo", ".class", ".o", ".a",
    ".woff", ".woff2", ".ttf", ".eot",
    ".db", ".sqlite", ".sqlite3", ".mp3", ".mp4", ".mov",
}

ALLOWED_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".kt", ".rb", ".php", ".c", ".cpp", ".h", ".hpp",
    ".sql", ".sh", ".bash", ".yaml", ".yml", ".toml", ".json",
    ".md", ".dockerfile", ".env.example",
}

MAX_FILE_BYTES = 512 * 1024  # 512 KB


@dataclass
class CodeChunk:
    """Represents a semantic code chunk extracted from a source file."""

    file_path: str
    symbol_name: str
    chunk_type: str
    start_line: int
    end_line: int
    content: str


def _is_binary_file(path: Path) -> bool:
    """Detect binary files by extension or NUL-byte inspection."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as f:
            sample = f.read(1024)
        return b"\x00" in sample
    except OSError:
        return True


def _should_index_file(path: Path) -> bool:
    """Return True if the file is a supported, non-lockfile, non-binary source file."""
    name_lower = path.name.lower()
    if name_lower in SKIP_FILENAMES:
        return False
    if _is_binary_file(path):
        return False
    try:
        if path.stat().st_size > MAX_FILE_BYTES or path.stat().st_size == 0:
            return False
    except OSError:
        return False

    suffix = path.suffix.lower()
    if suffix in ALLOWED_EXTENSIONS or name_lower in {"dockerfile", "makefile", "procfile"}:
        return True
    return False


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Slice 1-indexed inclusive line range from lines."""
    return "\n".join(lines[max(0, start_line - 1) : end_line])


def chunk_python_ast(rel_path: str, source: str) -> list[CodeChunk]:
    """Chunk a Python file along AST function, method, and class boundaries."""
    lines = source.splitlines()
    if not lines:
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_by_boundaries(rel_path, source)

    chunks: list[CodeChunk] = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            end = node.end_lineno or node.lineno
            # Include decorators if present
            if node.decorator_list:
                start = min(d.lineno for d in node.decorator_list)
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    symbol_name=node.name,
                    chunk_type="function",
                    start_line=start,
                    end_line=end,
                    content=_slice_lines(lines, start, end),
                )
            )
            covered_lines.update(range(start, end + 1))

        elif isinstance(node, ast.ClassDef):
            cls_start = node.lineno
            cls_end = node.end_lineno or node.lineno
            if node.decorator_list:
                cls_start = min(d.lineno for d in node.decorator_list)

            # Small classes stay intact; large classes split into header + methods
            if (cls_end - cls_start) <= 120:
                chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        symbol_name=node.name,
                        chunk_type="class",
                        start_line=cls_start,
                        end_line=cls_end,
                        content=_slice_lines(lines, cls_start, cls_end),
                    )
                )
            else:
                methods = [
                    n
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                header_end = (methods[0].lineno - 1) if methods else cls_end
                if methods and methods[0].decorator_list:
                    header_end = min(d.lineno for d in methods[0].decorator_list) - 1
                if header_end >= cls_start:
                    chunks.append(
                        CodeChunk(
                            file_path=rel_path,
                            symbol_name=node.name,
                            chunk_type="class",
                            start_line=cls_start,
                            end_line=header_end,
                            content=_slice_lines(lines, cls_start, header_end),
                        )
                    )
                for m in methods:
                    m_start = m.lineno
                    m_end = m.end_lineno or m.lineno
                    if m.decorator_list:
                        m_start = min(d.lineno for d in m.decorator_list)
                    chunks.append(
                        CodeChunk(
                            file_path=rel_path,
                            symbol_name=f"{node.name}.{m.name}",
                            chunk_type="method",
                            start_line=m_start,
                            end_line=m_end,
                            content=_slice_lines(lines, m_start, m_end),
                        )
                    )
            covered_lines.update(range(cls_start, cls_end + 1))

    # Capture uncovered module-level code (imports, constants, config, routers)
    uncovered_ranges: list[tuple[int, int]] = []
    current_start: Optional[int] = None
    for idx in range(1, len(lines) + 1):
        if idx not in covered_lines and lines[idx - 1].strip():
            if current_start is None:
                current_start = idx
        else:
            if current_start is not None:
                uncovered_ranges.append((current_start, idx - 1))
                current_start = None
    if current_start is not None:
        uncovered_ranges.append((current_start, len(lines)))

    for start, end in uncovered_ranges:
        content = _slice_lines(lines, start, end).strip()
        if content:
            chunks.append(
                CodeChunk(
                    file_path=rel_path,
                    symbol_name=Path(rel_path).stem,
                    chunk_type="module",
                    start_line=start,
                    end_line=end,
                    content=content,
                )
            )

    chunks.sort(key=lambda c: c.start_line)
    return chunks


_BOUNDARY_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|def|func|type|interface|struct|impl|CREATE\s+TABLE|##\s+)\s*([A-Za-z0-9_]+)?",
    re.IGNORECASE,
)


def chunk_by_boundaries(
    rel_path: str, source: str, max_lines: int = 90
) -> list[CodeChunk]:
    """Chunk non-Python files along declaration boundaries with a max line cap."""
    lines = source.splitlines()
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    start = 1
    current_symbol = Path(rel_path).stem

    for idx, line in enumerate(lines, start=1):
        match = _BOUNDARY_RE.match(line)
        if idx > start and (match or (idx - start) >= max_lines):
            content = _slice_lines(lines, start, idx - 1).strip()
            if content:
                chunks.append(
                    CodeChunk(
                        file_path=rel_path,
                        symbol_name=current_symbol,
                        chunk_type="block",
                        start_line=start,
                        end_line=idx - 1,
                        content=content,
                    )
                )
            start = idx
            if match and match.group(1):
                current_symbol = match.group(1)

    tail = _slice_lines(lines, start, len(lines)).strip()
    if tail:
        chunks.append(
            CodeChunk(
                file_path=rel_path,
                symbol_name=current_symbol,
                chunk_type="block",
                start_line=start,
                end_line=len(lines),
                content=tail,
            )
        )
    return chunks


def chunk_file(rel_path: str, source: str) -> list[CodeChunk]:
    """Dispatch file to AST-aware Python chunker or boundary-aware chunker."""
    if rel_path.endswith(".py"):
        return chunk_python_ast(rel_path, source)
    return chunk_by_boundaries(rel_path, source)


def _get_genai_client() -> genai.Client:
    """Create a configured Google GenAI client."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=settings.gemini_api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate 768-dim embeddings in batches using Google Gemini embeddings with 429 retry."""
    if not texts:
        return []
    settings = get_settings()
    client = _get_genai_client()
    embeddings: list[list[float]] = []

    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(4):
            try:
                response = client.models.embed_content(
                    model=settings.embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        output_dimensionality=settings.embedding_dim,
                    ),
                )
                for emb in response.embeddings:
                    embeddings.append(list(emb.values))
                break
            except (genai_errors.ClientError, genai_errors.ServerError) as exc:
                status_code = getattr(exc, "code", None)
                if status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    delay = (15.0 if status_code == 429 else 4.0) * (attempt + 1)
                    logger.warning("Embedding API %s error; sleeping %.1fs...", status_code, delay)
                    time.sleep(delay)
                    continue
                raise
    return embeddings


def ensure_repo_available(repo_path: str, git_url: Optional[str] = None) -> Path:
    """Verify local repo_path exists, or clone git_url into repo_path if provided."""
    path = Path(repo_path).expanduser().resolve()
    if path.exists():
        return path
    if not git_url:
        raise FileNotFoundError(f"Repository path does not exist: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Cloning %s into %s...", git_url, path)
    result = subprocess.run(
        ["git", "clone", "--depth", "50", git_url, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git clone failed: {result.stderr.strip()}")
    return path


def index_repository(
    repo_path: str,
    repo_name: Optional[str] = None,
    git_url: Optional[str] = None,
    clear_existing: bool = True,
) -> dict[str, Any]:
    """Walk a repository, chunk files on AST/symbol boundaries, embed, and store in Postgres."""
    root = ensure_repo_available(repo_path, git_url=git_url)
    resolved_name = repo_name or root.name

    all_chunks: list[CodeChunk] = []
    files_indexed = 0
    skipped_files = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if not _should_index_file(fpath):
                skipped_files += 1
                continue
            try:
                source = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                skipped_files += 1
                continue

            rel_path = str(fpath.relative_to(root))
            file_chunks = chunk_file(rel_path, source)
            if file_chunks:
                all_chunks.extend(file_chunks)
                files_indexed += 1

    if not all_chunks:
        return {
            "repo_name": resolved_name,
            "repo_path": str(root),
            "files_indexed": 0,
            "chunks_created": 0,
            "skipped_files": skipped_files,
        }

    embed_inputs = [
        f"File: {c.file_path}\nSymbol: {c.symbol_name} ({c.chunk_type})\n\n{c.content}"
        for c in all_chunks
    ]
    vectors = embed_texts(embed_inputs)

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            if clear_existing:
                cur.execute("DELETE FROM code_chunks WHERE repo_name = %s", (resolved_name,))

            insert_sql = """
                INSERT INTO code_chunks
                    (repo_name, file_path, symbol_name, chunk_type, start_line, end_line, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """
            rows = [
                (
                    resolved_name,
                    c.file_path,
                    c.symbol_name,
                    c.chunk_type,
                    c.start_line,
                    c.end_line,
                    c.content,
                    vec,
                )
                for c, vec in zip(all_chunks, vectors)
            ]
            cur.executemany(insert_sql, rows)

    logger.info(
        "Indexed repo=%s files=%d chunks=%d skipped=%d",
        resolved_name,
        files_indexed,
        len(all_chunks),
        skipped_files,
    )
    return {
        "repo_name": resolved_name,
        "repo_path": str(root),
        "files_indexed": files_indexed,
        "chunks_created": len(all_chunks),
        "skipped_files": skipped_files,
    }


def _build_or_tsquery(query: str) -> str:
    """Convert a natural/symbol query into a safe OR-joined tsquery string for FTS fallback."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    clean = [t for t in tokens if len(t) >= 2]
    if not clean:
        return ""
    return " | ".join(dict.fromkeys(clean))


def hybrid_search(
    repo_name: str,
    query: str,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """
    Execute Hybrid Code Search combining pgvector cosine similarity and PostgreSQL
    Full-Text Search (tsvector/GIN) via Reciprocal Rank Fusion (RRF).
    """
    settings = get_settings()
    rrf_k = settings.rrf_k
    candidate_limit = max(top_k * 4, 24)
    query_vec = embed_texts([query])[0]
    or_query = _build_or_tsquery(query)

    sql = """
    WITH vector_ranked AS (
        SELECT
            id,
            file_path,
            symbol_name,
            chunk_type,
            start_line,
            end_line,
            content,
            ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS vec_rank
        FROM code_chunks
        WHERE repo_name = %s AND embedding IS NOT NULL
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    ),
    fts_ranked AS (
        SELECT
            id,
            file_path,
            symbol_name,
            chunk_type,
            start_line,
            end_line,
            content,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(
                    content_tsv,
                    COALESCE(
                        NULLIF(websearch_to_tsquery('english', %s), ''::tsquery),
                        to_tsquery('english', %s)
                    )
                ) DESC
            ) AS fts_rank
        FROM code_chunks
        WHERE repo_name = %s
          AND (
              (%s <> '' AND content_tsv @@ websearch_to_tsquery('english', %s))
              OR (%s <> '' AND content_tsv @@ to_tsquery('english', %s))
          )
        LIMIT %s
    )
    SELECT
        COALESCE(v.id, f.id) AS id,
        COALESCE(v.file_path, f.file_path) AS file_path,
        COALESCE(v.symbol_name, f.symbol_name) AS symbol_name,
        COALESCE(v.chunk_type, f.chunk_type) AS chunk_type,
        COALESCE(v.start_line, f.start_line) AS start_line,
        COALESCE(v.end_line, f.end_line) AS end_line,
        COALESCE(v.content, f.content) AS content,
        v.vec_rank,
        f.fts_rank,
        (
            COALESCE(1.0 / (%s + v.vec_rank), 0.0) +
            COALESCE(1.0 / (%s + f.fts_rank), 0.0)
        ) AS rrf_score
    FROM vector_ranked v
    FULL OUTER JOIN fts_ranked f ON v.id = f.id
    ORDER BY rrf_score DESC
    LIMIT %s;
    """

    params = (
        query_vec,
        repo_name,
        query_vec,
        candidate_limit,
        query,
        or_query or "prsentry_noop",
        repo_name,
        query,
        query,
        or_query,
        or_query or "prsentry_noop",
        candidate_limit,
        rrf_k,
        rrf_k,
        top_k,
    )

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "id": row["id"],
            "file_path": row["file_path"],
            "symbol_name": row["symbol_name"],
            "chunk_type": row["chunk_type"],
            "start_line": row["start_line"],
            "end_line": row["end_line"],
            "content": row["content"],
            "vec_rank": row["vec_rank"],
            "fts_rank": row["fts_rank"],
            "rrf_score": float(row["rrf_score"]),
        }
        for row in rows
    ]
