"""Deterministic local repository inspection and AST verification tools."""

import ast
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from app.database import get_db_conn

logger = logging.getLogger(__name__)


def get_git_blame_and_history(
    repo_path: str,
    file_path: str,
    line_start: int = 1,
    line_end: int = 50,
) -> dict[str, Any]:
    """
    Inspect recent git commits and blame authors touching a file and line range.
    Returns structured commit history and line-level blame metadata.
    """
    root = Path(repo_path).resolve()
    target = (root / file_path).resolve()

    if not target.exists():
        return {
            "file_path": file_path,
            "error": f"File not found: {file_path}",
            "commits": [],
            "blame_lines": [],
        }

    # Clamp line range to actual file length
    try:
        total_lines = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError as exc:
        return {"file_path": file_path, "error": str(exc), "commits": [], "blame_lines": []}

    if total_lines == 0:
        return {"file_path": file_path, "commits": [], "blame_lines": []}

    start = max(1, min(line_start, total_lines))
    end = max(start, min(line_end, total_lines))

    # Recent commit log for this file
    log_proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "log",
            "-n",
            "5",
            "--pretty=format:%H|%an|%ad|%s",
            "--date=short",
            "--",
            file_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    commits: list[dict[str, str]] = []
    if log_proc.returncode == 0 and log_proc.stdout.strip():
        for line in log_proc.stdout.strip().splitlines():
            parts = line.split("|", 3)
            if len(parts) == 4:
                commits.append(
                    {
                        "sha": parts[0][:10],
                        "author": parts[1],
                        "date": parts[2],
                        "subject": parts[3],
                    }
                )

    # Line-level git blame
    blame_proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "blame",
            "-L",
            f"{start},{end}",
            "--line-porcelain",
            file_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    blame_lines: list[dict[str, Any]] = []
    if blame_proc.returncode == 0 and blame_proc.stdout:
        current_sha = ""
        current_author = ""
        current_summary = ""
        current_line_no = start
        for raw_line in blame_proc.stdout.splitlines():
            if re.match(r"^[0-9a-f]{40}\s+\d+\s+\d+", raw_line):
                parts = raw_line.split()
                current_sha = parts[0][:10]
                current_line_no = int(parts[2])
            elif raw_line.startswith("author "):
                current_author = raw_line[len("author ") :].strip()
            elif raw_line.startswith("summary "):
                current_summary = raw_line[len("summary ") :].strip()
            elif raw_line.startswith("\t"):
                blame_lines.append(
                    {
                        "line": current_line_no,
                        "sha": current_sha,
                        "author": current_author,
                        "summary": current_summary,
                        "code": raw_line[1:],
                    }
                )

    return {
        "file_path": file_path,
        "line_range": f"{start}-{end}",
        "commits": commits,
        "blame_lines": blame_lines[:30],
        "git_error": blame_proc.stderr.strip() if blame_proc.returncode != 0 else None,
    }


def find_symbol_references(
    repo_name: str,
    symbol_name: str,
    limit: int = 20,
) -> dict[str, Any]:
    """
    Search across indexed code_chunks in PostgreSQL for callers and usages of symbol_name
    to assess blast radius.
    """
    clean_symbol = symbol_name.strip()
    if not clean_symbol:
        return {"symbol_name": symbol_name, "total_references": 0, "references": []}

    # Strip class prefix if passed as ClassName.method_name for broader caller matching
    short_symbol = clean_symbol.split(".")[-1]
    pattern = re.compile(rf"\b{re.escape(short_symbol)}\b")

    sql = """
        SELECT file_path, symbol_name, chunk_type, start_line, end_line, content
        FROM code_chunks
        WHERE repo_name = %s
          AND (content ILIKE %s OR symbol_name ILIKE %s)
        ORDER BY file_path, start_line
        LIMIT %s;
    """
    like_term = f"%{short_symbol}%"
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (repo_name, like_term, like_term, limit * 2))
            rows = cur.fetchall()

    references: list[dict[str, Any]] = []
    for row in rows:
        lines = row["content"].splitlines()
        matching_lines = []
        for idx, line_text in enumerate(lines):
            if pattern.search(line_text):
                matching_lines.append(
                    {
                        "line": row["start_line"] + idx,
                        "text": line_text.strip(),
                    }
                )
        if matching_lines:
            references.append(
                {
                    "file_path": row["file_path"],
                    "enclosing_symbol": row["symbol_name"],
                    "chunk_type": row["chunk_type"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                    "matching_lines": matching_lines[:5],
                }
            )
        if len(references) >= limit:
            break

    return {
        "symbol_name": clean_symbol,
        "total_references": len(references),
        "references": references,
    }


def _apply_unified_diff_in_memory(original_text: str, diff_text: str) -> str:
    """Apply a standard unified diff hunk sequence to original_text in memory."""
    orig_lines = original_text.splitlines()
    diff_lines = diff_text.splitlines()

    result: list[str] = []
    orig_idx = 0
    i = 0

    hunk_header_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

    while i < len(diff_lines):
        line = diff_lines[i]
        match = hunk_header_re.match(line)
        if not match:
            i += 1
            continue

        orig_start = max(1, int(match.group(1))) - 1
        # Copy untouched lines before this hunk
        while orig_idx < orig_start and orig_idx < len(orig_lines):
            result.append(orig_lines[orig_idx])
            orig_idx += 1

        i += 1
        while i < len(diff_lines) and not diff_lines[i].startswith("@@ "):
            hline = diff_lines[i]
            if hline.startswith("+") and not hline.startswith("+++"):
                result.append(hline[1:])
            elif hline.startswith("-") and not hline.startswith("---"):
                orig_idx += 1
            elif hline.startswith(" "):
                result.append(hline[1:])
                orig_idx += 1
            elif hline.startswith("\\ No newline"):
                pass
            else:
                # End of diff block
                break
            i += 1

    while orig_idx < len(orig_lines):
        result.append(orig_lines[orig_idx])
        orig_idx += 1

    return "\n".join(result) + ("\n" if original_text.endswith("\n") else "")


def verify_patch_syntax(
    file_path: str,
    proposed_patch: str,
    repo_path: Optional[str] = None,
) -> dict[str, Any]:
    """
    Verify syntactic validity of a proposed patch.
    - For Python files (.py), runs ast.parse on the patched file (if unified diff + repo_path)
      or directly on proposed_patch if it is full source / code snippet.
    - For JSON files (.json), runs json.loads.
    """
    suffix = Path(file_path).suffix.lower()
    text_to_check = proposed_patch.strip()

    if not text_to_check:
        return {
            "valid": False,
            "file_path": file_path,
            "language": suffix.lstrip(".") or "unknown",
            "error": "Proposed patch is empty.",
            "line": None,
            "offset": None,
        }

    # If unified diff and original file exists, reconstruct full patched file in memory
    is_unified_diff = "@@" in text_to_check and (
        "--- " in text_to_check or "+++ " in text_to_check or text_to_check.startswith("@@")
    )
    if is_unified_diff and repo_path:
        orig_file = Path(repo_path).resolve() / file_path
        if orig_file.exists():
            try:
                original_text = orig_file.read_text(encoding="utf-8", errors="replace")
                text_to_check = _apply_unified_diff_in_memory(original_text, proposed_patch)
            except Exception as exc:
                return {
                    "valid": False,
                    "file_path": file_path,
                    "language": "python" if suffix == ".py" else suffix.lstrip("."),
                    "error": f"Failed to apply unified diff: {exc}",
                    "line": None,
                    "offset": None,
                }

    if suffix == ".py" or not suffix:
        try:
            ast.parse(text_to_check)
            return {
                "valid": True,
                "file_path": file_path,
                "language": "python",
                "error": None,
                "line": None,
                "offset": None,
            }
        except SyntaxError as exc:
            return {
                "valid": False,
                "file_path": file_path,
                "language": "python",
                "error": f"SyntaxError: {exc.msg}",
                "line": exc.lineno,
                "offset": exc.offset,
            }

    if suffix == ".json":
        try:
            json.loads(text_to_check)
            return {
                "valid": True,
                "file_path": file_path,
                "language": "json",
                "error": None,
                "line": None,
                "offset": None,
            }
        except json.JSONDecodeError as exc:
            return {
                "valid": False,
                "file_path": file_path,
                "language": "json",
                "error": f"JSONDecodeError: {exc.msg}",
                "line": exc.lineno,
                "offset": exc.colno,
            }

    return {
        "valid": True,
        "file_path": file_path,
        "language": suffix.lstrip(".") or "text",
        "error": None,
        "line": None,
        "offset": None,
    }
