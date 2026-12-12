"""Unit tests for PR-Sentry core components (offline, no external API or DB required)."""

import hashlib
import hmac
import tempfile
from pathlib import Path

from app.indexer import _build_or_tsquery, _should_index_file, chunk_file
from app.main import _verify_github_signature
from app.tools import get_git_blame_and_history, verify_patch_syntax
from eval import count_hallucinated_files, create_fixture_repo


def test_chunk_python_ast_respects_boundaries():
    source = '''"""Module docstring."""

import os

def helper(x: int) -> int:
    return x + 1

class Service:
    def run(self) -> str:
        return "ok"
'''
    chunks = chunk_file("pkg/mod.py", source)
    symbols = {c.symbol_name: c for c in chunks}
    assert "helper" in symbols
    assert symbols["helper"].chunk_type == "function"
    assert "def helper" in symbols["helper"].content
    assert "Service" in symbols
    assert symbols["Service"].chunk_type == "class"


def test_should_index_file_skips_lockfiles_and_binaries(tmp_path: Path):
    lockfile = tmp_path / "package-lock.json"
    lockfile.write_text("{}", encoding="utf-8")
    assert not _should_index_file(lockfile)

    binary = tmp_path / "image.bin"
    binary.write_bytes(b"\x89PNG\x00\x00\x00")
    assert not _should_index_file(binary)

    pyfile = tmp_path / "service.py"
    pyfile.write_text("def ok():\n    return 1\n", encoding="utf-8")
    assert _should_index_file(pyfile)


def test_build_or_tsquery():
    q = _build_or_tsquery("TokenBucketLimiter.consume failed with ExpiredTokenError!")
    assert q == "TokenBucketLimiter | consume | failed | with | ExpiredTokenError"


def test_verify_github_signature_valid_and_invalid():
    secret = "super-secret"
    body = b'{"action":"opened"}'
    mac = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    assert _verify_github_signature(body, f"sha256={mac}", secret) is True
    assert _verify_github_signature(body, "sha256=deadbeef", secret) is False
    assert _verify_github_signature(body, None, secret) is False


def test_verify_patch_syntax_full_and_unified_diff(tmp_path: Path):
    target = tmp_path / "mod.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    good_diff = """--- a/mod.py
+++ b/mod.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a - b
+    return a + b
"""
    res = verify_patch_syntax("mod.py", good_diff, repo_path=str(tmp_path))
    assert res["valid"] is True

    bad_code = "def broken(:\n    pass\n"
    res_bad = verify_patch_syntax("mod.py", bad_code)
    assert res_bad["valid"] is False
    assert "SyntaxError" in res_bad["error"]


def test_fixture_repo_and_git_blame():
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_dir = create_fixture_repo(Path(tmpdir))
        blame = get_git_blame_and_history(str(repo_dir), "auth/jwt_verifier.py", 1, 25)
        assert len(blame["commits"]) == 1
        assert len(blame["blame_lines"]) > 0


def test_hallucination_counter():
    valid = {"auth/jwt_verifier.py", "api/routes.py"}
    report_clean = {"evidence_citations": ["auth/jwt_verifier.py:18", "api/routes.py:11"]}
    assert count_hallucinated_files(report_clean, valid) == 0

    report_hallucinated = {"evidence_citations": ["auth/nonexistent.py:42"]}
    assert count_hallucinated_files(report_hallucinated, valid) == 1
