"""LangGraph state schema and helpers for the Dev Agent."""

from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal, Union
from datetime import datetime


# ── Ticket (mirrors planning-agent but read-only here) ────────────────────────

class TicketSlim(BaseModel):
    """Subset of a planning ticket — only what the dev agent needs."""
    id:                  str
    type:                str
    title:               str
    description:         str
    acceptance_criteria: list[str] = Field(default_factory=list)
    labels:              list[str] = Field(default_factory=list)
    parent_id:           Optional[str] = None
    dependencies:        list[str]     = Field(default_factory=list)
    sprint:              Optional[Union[str, int]] = None
    status:              str           = "To Do"

    @field_validator("sprint", mode="before")
    @classmethod
    def coerce_sprint(cls, v):
        return str(v) if v is not None else v


# ── Repo classification ───────────────────────────────────────────────────────

BACKEND_LABELS = {"backend", "api", "fastapi"}
FRONTEND_LABELS = {"frontend", "ui", "react"}


def classify_repo(labels: list[str]) -> list[str]:
    """Return which repos a ticket touches based on its labels."""
    lower = {l.lower() for l in labels}
    repos = []
    if lower & BACKEND_LABELS:
        repos.append("api")
    if lower & FRONTEND_LABELS:
        repos.append("ui")
    if "fullstack" in lower:
        repos = ["api", "ui"]
    return repos or ["api"]  # default to api if unclear


# ── Commit message prefix from ticket type ────────────────────────────────────

TICKET_TYPE_PREFIX = {
    "Bug":         "fix",
    "Task":        "feat",
    "Story":       "feat",
    "Sub-task":    "feat",
    "Spike":       "chore",
    "Tech Debt":   "refactor",
    "Epic":        "feat",
}


def commit_prefix(ticket_type: str) -> str:
    """Map ticket type to conventional commit prefix."""
    return TICKET_TYPE_PREFIX.get(ticket_type, "feat")


# ── Protected branches ────────────────────────────────────────────────────────

PROTECTED_BRANCHES = {"main", "master", "develop", "release", "production", "staging"}


def is_protected_branch(branch: str) -> bool:
    return branch.lower().strip() in PROTECTED_BRANCHES


# ── File change tracking ──────────────────────────────────────────────────────

class FileChange(BaseModel):
    """One file created or modified by the agent."""
    repo:      Literal["api", "ui"]
    path:      str   = Field(..., description="Relative path from repo root")
    action:    Literal["create", "modify"]
    content:   str   = ""
    committed: bool  = False


# ── Audit log entry ──────────────────────────────────────────────────────────

class LogEntry(BaseModel):
    """One action in the audit trail."""
    timestamp: str   = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    node:      str   = ""
    action:    str   = ""
    detail:    str   = ""
    success:   bool  = True


# ── LangGraph agent state ─────────────────────────────────────────────────────

class DevAgentState(BaseModel):
    """
    Full state carried through every node of the LangGraph.
    LangGraph serialises this between nodes and can checkpoint/resume.
    """

    # ── Ticket context ────────────────────────────────────────────────────
    planning_file:     str              = ""
    ticket:            Optional[TicketSlim] = None
    target_repos:      list[str]        = Field(default_factory=list)

    # ── Codebase exploration ──────────────────────────────────────────────
    explored_files:    list[str]        = Field(default_factory=list)
    rag_context:       str              = ""
    repo_structure:    dict             = Field(default_factory=dict)
    branch_context:    str              = ""   # commits already on this branch (cross-ticket)

    # ── Planning ──────────────────────────────────────────────────────────
    plan:              str              = ""

    # ── Code writing ──────────────────────────────────────────────────────
    file_changes:      list[FileChange] = Field(default_factory=list)
    new_dependencies:  list[dict]       = Field(default_factory=list)  # [{repo, package}]

    # ── Quality — lint + type check ───────────────────────────────────────
    lint_output:       str              = ""
    lint_passed:       bool             = False
    type_check_output: str              = ""
    type_check_passed: bool             = False

    # ── Testing ───────────────────────────────────────────────────────────
    test_output:       str              = ""
    test_passed:       bool             = False

    # ── Review (separate Reviewer agent) ─────────────────────────────────
    review_passed:     bool             = False
    review_feedback:   str              = ""
    review_checklist:  list[str]        = Field(default_factory=list)

    # ── Retry counters (separate per gate) ────────────────────────────────
    lint_retries:      int              = 0
    test_retries:      int              = 0
    review_retries:    int              = 0
    max_retries:       int              = 2    # per gate — so max 6 total

    # ── Git ───────────────────────────────────────────────────────────────
    branch:            str              = ""
    commit_message:    str              = ""
    committed:         bool             = False
    diff_preview:      str              = ""   # git diff shown before commit

    # ── Messages for LLM ─────────────────────────────────────────────────
    messages:          list             = Field(default_factory=list)

    # ── Audit log ─────────────────────────────────────────────────────────
    run_log:           list[LogEntry]   = Field(default_factory=list)

    # ── Human approval flags ──────────────────────────────────────────────
    human_approved_plan: bool           = False
    human_approved_code: bool           = False

    # ── Status ────────────────────────────────────────────────────────────
    error:             str              = ""
    current_node:      str              = ""
    done:              bool             = False
