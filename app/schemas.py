"""Pydantic schemas for API endpoints, structured LLM outputs, and triage reports."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured LLM Output Schemas (used with Gemini response_schema)
# ---------------------------------------------------------------------------


class ParsedIncident(BaseModel):
    """Structured extraction from a PR diff or CI failure stack trace."""

    affected_files: list[str] = Field(
        default_factory=list,
        description="Relative file paths mentioned in the diff or stack trace.",
    )
    symbols: list[str] = Field(
        default_factory=list,
        description="Function, method, class, or variable names involved in the incident.",
    )
    error_signatures: list[str] = Field(
        default_factory=list,
        description="Exception types, error messages, or failure assertions.",
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="Targeted semantic and keyword queries to retrieve related code.",
    )
    summary: str = Field(
        description="Concise technical summary of what failed or changed.",
    )


class GraderDecision(BaseModel):
    """Decision from grader_node on whether gathered context proves root cause."""

    is_sufficient: bool = Field(
        description="True if retrieved code, git history, and symbol references are sufficient to prove root cause."
    )
    reasoning: str = Field(
        description="Why the current evidence is sufficient or what specific gap remains."
    )
    refined_queries: list[str] = Field(
        default_factory=list,
        description="Refined hybrid search queries if is_sufficient is False.",
    )
    target_symbols: list[str] = Field(
        default_factory=list,
        description="Additional symbol names to inspect via find_symbol_references if needed.",
    )


class TriageReport(BaseModel):
    """Final structured incident triage report surfaced at the HITL approval gate."""

    root_cause: str = Field(
        description="Detailed, evidence-backed explanation of the root cause."
    )
    buggy_file: str = Field(
        description="Relative path to the primary file containing the defect."
    )
    buggy_function: str = Field(
        description="Name of the buggy function, method, or class."
    )
    severity: Literal["critical", "high", "medium", "low"] = Field(
        description="Incident severity level."
    )
    blast_radius: list[str] = Field(
        default_factory=list,
        description="List of callers, endpoints, or downstream modules impacted.",
    )
    verified_diff_patch: str = Field(
        description="Unified diff or complete corrected function/module patch."
    )
    proposed_full_file: str = Field(
        default="",
        description="Full corrected Python file content when patching a Python file, used for AST verification.",
    )
    syntax_valid: bool = Field(
        default=False,
        description="Whether verify_patch_syntax confirmed the proposed fix is syntactically valid.",
    )
    confidence_score: float = Field(
        description="Confidence score between 0.0 and 1.0."
    )
    evidence_citations: list[str] = Field(
        default_factory=list,
        description="Specific file paths, line ranges, commit SHAs, or symbol references supporting the diagnosis.",
    )


# ---------------------------------------------------------------------------
# API Request / Response Schemas
# ---------------------------------------------------------------------------


class IndexRepoRequest(BaseModel):
    """Request to index a local Git repository or clone a remote one."""

    repo_path: str = Field(
        description="Absolute or relative path to the local Git repository."
    )
    git_url: Optional[str] = Field(
        default=None,
        description="Optional Git URL to clone if repo_path does not yet exist.",
    )
    repo_name: Optional[str] = Field(
        default=None,
        description="Logical repository identifier (defaults to directory name).",
    )
    clear_existing: bool = Field(
        default=True,
        description="If True, replaces existing indexed chunks for this repo_name.",
    )


class IndexRepoResponse(BaseModel):
    """Summary of repository indexing."""

    repo_name: str
    repo_path: str
    files_indexed: int
    chunks_created: int
    skipped_files: int


class SimulatedIncidentRequest(BaseModel):
    """Payload for triggering triage directly without GitHub webhook HMAC headers."""

    repo_name: str
    repo_path: str
    title: str = "CI Failure Incident"
    pr_number: Optional[int] = None
    diff_text: str = ""
    ci_logs: str = ""
    commit_sha: Optional[str] = None


class WebhookTriggerResponse(BaseModel):
    """Response returned immediately when a triage run is queued."""

    thread_id: str
    status: str
    event_type: str
    repo_name: str
    message: str


class ApproveRunRequest(BaseModel):
    """Human-in-the-Loop approval or rejection decision."""

    approved: bool = Field(
        description="True to approve and publish the triage review; False to reject."
    )
    reviewer: str = Field(
        default="staff-engineer",
        description="Identifier of the approving/rejecting engineer.",
    )
    feedback: str = Field(
        default="",
        description="Optional review notes or rejection reason.",
    )


class ApproveRunResponse(BaseModel):
    """Result of resolving the HITL interrupt."""

    thread_id: str
    status: str
    published: bool
    github_comment_url: Optional[str] = None
    triage_report: Optional[TriageReport] = None
    feedback: str = ""


class RunStatusResponse(BaseModel):
    """Current persisted state of a triage run."""

    thread_id: str
    status: str
    repo_name: Optional[str] = None
    iteration: int = 0
    triage_report: Optional[TriageReport] = None
    next_nodes: list[str] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
