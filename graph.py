"""
LangGraph state machine for the Dev Agent.

Flow:
    pick_ticket → explore_codebase → make_plan → write_code → run_quality → run_tests → review_code
                                          ↑                                                    │
                                          │                                             approved?
                                          │                                      NO + retries left
                                          └────────────────────────────────────────────────────┘
                                                                                               │
                                                                                  YES or max retries
                                                                                               ↓
                                                                            commit_push → close_ticket → END

Three quality gates (each with its own retry counter, max 2 retries per gate):
  1. run_quality — lint + type check (ruff/eslint + mypy/tsc). Fast, catches syntax + style + types.
  2. run_tests  — pytest / jest. Catches runtime errors and logic bugs.
  3. review_code — Reviewer Agent (separate LLM call). Catches AC violations, security, registration.

Human approval checkpoints (handled in main.py, not in graph):
  - After make_plan: user reviews the plan before code is written
  - After review_code: user sees diff before commit
"""

from typing import Any, Optional, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from nodes import (
    pick_ticket_node,
    explore_codebase_node,
    make_plan_node,
    write_code_node,
    auto_format_node,
    run_quality_node,
    run_tests_node,
    review_code_node,
    commit_push_node,
    close_ticket_node,
)


# ── State type ────────────────────────────────────────────────────────────────
#
# Declared as a TypedDict (not a bare `dict`) so LangGraph gives each key its
# own LastValue channel. With a bare `dict` schema the whole state is a single
# channel and each node's return dict REPLACES the state wholesale — which
# silently drops any key the node didn't re-emit (e.g. `ticket` disappearing
# after explore_codebase, which then crashed make_plan).
# `total=False` means nodes only need to return the keys they actually update.

class DevState(TypedDict, total=False):
    planning_file:       str
    ticket:              Optional[Any]   # TicketSlim (kept as Any to avoid Pydantic/LangGraph validation friction)
    target_repos:        list[str]
    explored_files:      list[str]
    rag_context:         str
    grep_context:        str
    repo_structure:      dict[str, Any]
    branch_context:      str
    plan:                str
    file_changes:        list[Any]
    new_dependencies:    list[Any]
    lint_output:         str
    lint_passed:         bool
    type_check_output:   str
    type_check_passed:   bool
    test_output:         str
    test_passed:         bool
    review_passed:       bool
    review_feedback:     str
    review_checklist:    list[Any]
    lint_retries:        int
    test_retries:        int
    review_retries:      int
    max_retries:         int
    branch:              str
    commit_message:      str
    committed:           bool
    diff_preview:        str
    messages:            list[Any]
    run_log:             list[Any]
    human_approved_plan: bool
    human_approved_code: bool
    error:               str
    current_node:        str
    done:                bool


def _default_state() -> dict:
    """Return the initial empty state for a new run."""
    return {
        "planning_file": "",
        "ticket": None,
        "target_repos": [],
        "explored_files": [],
        "rag_context": "",
        "repo_structure": {},
        "branch_context": "",
        "plan": "",
        "file_changes": [],
        "new_dependencies": [],
        "lint_output": "",
        "lint_passed": False,
        "type_check_output": "",
        "type_check_passed": False,
        "test_output": "",
        "test_passed": False,
        "review_passed": False,
        "review_feedback": "",
        "review_checklist": [],
        "lint_retries": 0,
        "test_retries": 0,
        "review_retries": 0,
        "max_retries": 2,
        "branch": "",
        "commit_message": "",
        "committed": False,
        "diff_preview": "",
        "messages": [],
        "run_log": [],
        "human_approved_plan": False,
        "human_approved_code": False,
        "error": "",
        "current_node": "",
        "done": False,
    }


# ── Conditional edges ─────────────────────────────────────────────────────────

def after_pick_ticket(state: dict) -> str:
    """If no ticket found, end. Otherwise explore."""
    if state.get("done") or state.get("error"):
        return "end"
    return "explore_codebase"


def after_quality(state: dict) -> str:
    """
    If lint + type check passed → run tests.
    If failed + retries left → rewrite.
    If max retries → skip to tests anyway (let them fail if they will).
    """
    lint_ok = state.get("lint_passed", False)
    type_ok = state.get("type_check_passed", False)

    if lint_ok and type_ok:
        return "run_tests"

    if state.get("lint_retries", 0) < state.get("max_retries", 2):
        return "write_code"

    # Max lint retries — move on, tests/review may still catch things
    return "run_tests"


def after_tests(state: dict) -> str:
    """
    If tests passed → review code.
    If failed + retries left → rewrite.
    If max retries → move to review anyway.
    """
    if state.get("test_passed", False):
        return "review_code"

    if state.get("test_retries", 0) < state.get("max_retries", 2):
        return "write_code"

    return "review_code"


def after_review(state: dict) -> str:
    """
    If reviewer approved → commit.
    If rejected + retries left → rewrite with feedback.
    If max retries → commit anyway, let human review on the PR.
    """
    if state.get("review_passed", False):
        return "commit_push"

    if state.get("review_retries", 0) < state.get("max_retries", 2):
        return "write_code"

    return "commit_push"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(DevState)

    # Add nodes
    graph.add_node("pick_ticket",      pick_ticket_node)
    graph.add_node("explore_codebase", explore_codebase_node)
    graph.add_node("make_plan",        make_plan_node)
    graph.add_node("write_code",       write_code_node)
    graph.add_node("auto_format",      auto_format_node)
    graph.add_node("run_quality",      run_quality_node)
    graph.add_node("run_tests",        run_tests_node)
    graph.add_node("review_code",      review_code_node)
    graph.add_node("commit_push",      commit_push_node)
    graph.add_node("close_ticket",     close_ticket_node)

    # Set entry point
    graph.set_entry_point("pick_ticket")

    # Edges
    graph.add_conditional_edges("pick_ticket", after_pick_ticket, {
        "explore_codebase": "explore_codebase",
        "end": END,
    })
    graph.add_edge("explore_codebase", "make_plan")
    graph.add_edge("make_plan",        "write_code")
    # write_code → auto_format → run_quality. Retries from run_quality
    # loop back to write_code, which re-enters auto_format naturally.
    graph.add_edge("write_code",       "auto_format")
    graph.add_edge("auto_format",      "run_quality")

    # Gate 1: Lint + Type Check
    graph.add_conditional_edges("run_quality", after_quality, {
        "run_tests":  "run_tests",
        "write_code": "write_code",
    })

    # Gate 2: Tests
    graph.add_conditional_edges("run_tests", after_tests, {
        "review_code": "review_code",
        "write_code":  "write_code",
    })

    # Gate 3: Reviewer
    graph.add_conditional_edges("review_code", after_review, {
        "commit_push": "commit_push",
        "write_code":  "write_code",
    })

    graph.add_edge("commit_push",   "close_ticket")
    graph.add_edge("close_ticket",  END)

    return graph


def compile_graph():
    """Build and compile the graph with an in-memory checkpointer.

    The checkpointer lets main.py call ``app.update_state()`` to patch
    values (e.g. a revised plan) between streamed steps.
    """
    graph = build_graph()
    return graph.compile(checkpointer=MemorySaver())
