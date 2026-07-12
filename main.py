"""
Dev Agent CLI — works one ticket at a time.

Usage:
    python main.py

The agent will:
1. Ask which planning file to use
2. Ask which branch to work on
3. Pick the next available ticket
4. Explore codebase (RAG + branch context)
5. Make plan → [HUMAN APPROVAL]
6. Write code → Lint + Type check → Tests → Review
7. Show diff → [HUMAN APPROVAL]
8. Commit & push
9. Mark ticket Done + save audit log + re-index
"""

import sys
import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich.syntax import Syntax

from graph import compile_graph
from nodes import revise_plan
from tools import (
    list_task_breakdowns, get_next_ticket, update_ticket_status,
    git_stash_save, MCP_TOOLS, MCP_STATUS_LINES,
)
from schemas import is_protected_branch

console = Console()

PLANNING_OUT_DIR = Path(__file__).parent.parent / "planning-agent" / "output"


def print_banner():
    console.print(Panel(
        Text.assemble(
            ("  Dev Agent", "bold green"), "\n",
            ("  WoW TestOps — SDLC Agent Pipeline\n", "dim"), "\n",
            ("  Ticket → Explore → Plan → Code → Lint → Type Check → Tests → Review → Commit", "yellow"),
        ),
        border_style="green",
        padding=(0, 2),
    ))
    # MCP status (Filesystem + Git)
    mcp_on = len(MCP_TOOLS) > 0
    for line in MCP_STATUS_LINES:
        style = "bold green" if "connected" in line else "dim"
        console.print(f"[{style}]\\[{line}][/{style}]")
    if mcp_on:
        console.print(f"[dim]  → {len(MCP_TOOLS)} MCP tool(s) available to LLM nodes[/dim]")
    console.print()


def select_planning_file() -> str:
    """Let the user pick a task breakdown file."""
    result = json.loads(list_task_breakdowns.invoke({"query": "list"}))
    if isinstance(result, dict) and not result.get("files") and result.get("note"):
        console.print(f"[red]{result['note']}[/red]")
        return ""

    if isinstance(result, list) and len(result) == 0:
        console.print("[red]No task breakdowns found. Run the Planning Agent first.[/red]")
        return ""

    files = result if isinstance(result, list) else result.get("files", [])
    if not files:
        console.print("[red]No task breakdown files found.[/red]")
        return ""

    table = Table(title="Available Task Breakdowns")
    table.add_column("#", style="cyan", width=4)
    table.add_column("Title", style="white")
    table.add_column("Tickets", justify="center")
    table.add_column("To Do", justify="center", style="yellow")
    table.add_column("File", style="dim")

    for i, f in enumerate(files, 1):
        table.add_row(
            str(i),
            f.get("title", "?"),
            str(f.get("total", "?")),
            str(f.get("todo", "?")),
            f.get("filename", "?"),
        )

    console.print(table)
    console.print()

    choice = console.input("[bold green]Select a file (number or filename):[/bold green] ").strip()
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(files):
            return files[idx]["filename"]
    for f in files:
        if choice in f.get("filename", ""):
            return f["filename"]

    console.print("[red]Invalid selection.[/red]")
    return ""


def preview_ticket(planning_file: str) -> dict | None:
    """Show the next ticket that would be picked up."""
    result = json.loads(get_next_ticket.invoke({"filename": planning_file}))
    if "message" in result:
        console.print(f"[yellow]{result['message']}[/yellow]")
        return None

    console.print(Panel(
        Text.assemble(
            (f"  {result['id']}: {result['title']}\n", "bold white"),
            (f"  Type: {result['type']}  |  Labels: {', '.join(result.get('labels', []))}\n\n", "cyan"),
            (f"  {result['description'][:500]}\n\n", "white"),
            ("  Acceptance Criteria:\n", "yellow"),
            *[(f"  - {ac}\n", "dim") for ac in result.get("acceptance_criteria", [])],
        ),
        title="[bold]Next Ticket[/bold]",
        border_style="yellow",
    ))
    return result


def _show_acceptance_score(console: Console, checklist: list):
    """
    Display acceptance score based on PASS/PARTIAL/FAIL from reviewer checklist.
    PASS = 1.0, PARTIAL = 0.5, FAIL = 0.0
    """
    if not checklist:
        return

    n_pass = sum(1 for c in checklist if c.strip().startswith("- PASS:"))
    n_partial = sum(1 for c in checklist if c.strip().startswith("- PARTIAL:"))
    n_fail = sum(1 for c in checklist if c.strip().startswith("- FAIL:"))
    total = n_pass + n_partial + n_fail
    if total == 0:
        return

    score = (n_pass * 1.0 + n_partial * 0.5) / total * 100
    color = "green" if score >= 90 else ("yellow" if score >= 70 else "red")

    console.print()
    console.print(Panel(
        f"[bold]Acceptance Criteria Score: [{color}]{score:.0f}%[/{color}][/bold]\n\n"
        f"  [green]PASS[/green]:    {n_pass}/{total}\n"
        f"  [yellow]PARTIAL[/yellow]: {n_partial}/{total}\n"
        f"  [red]FAIL[/red]:    {n_fail}/{total}\n\n"
        f"[dim]The dev-agent completed [bold]{score:.0f}%[/bold] of the acceptance criteria.[/dim]",
        title="[bold]Reviewer Acceptance Score[/bold]",
        border_style=color,
    ))


def rollback_ticket(planning_file: str, ticket_id: str):
    """
    Reset ticket status to To Do AND stash any uncommitted changes in both
    repos so the working tree is clean for the next run. Without the stash,
    half-written files from a rejected plan would leak into the next ticket.
    """
    try:
        update_ticket_status.invoke({
            "filename": planning_file,
            "ticket_id": ticket_id,
            "status": "To Do",
        })
        console.print(f"[dim]Ticket {ticket_id} reset to 'To Do'.[/dim]")
    except Exception:
        pass

    # Stash uncommitted edits in each configured repo (safe no-op if clean).
    for repo in ("api", "ui"):
        try:
            result = json.loads(git_stash_save.invoke({
                "repo": repo,
                "message": f"dev-agent-rollback-{ticket_id}",
            }))
            if result.get("stashed"):
                console.print(f"[dim]Stashed uncommitted {repo} changes (pop with `git stash pop`).[/dim]")
        except Exception:
            # Repo not configured or not a git repo — ignore silently.
            pass


def main():
    print_banner()

    # Step 1 — select planning file
    planning_file = select_planning_file()
    if not planning_file:
        sys.exit(1)
    console.print(f"[green]Using:[/green] {planning_file}\n")

    # Step 2 — preview the next ticket
    ticket = preview_ticket(planning_file)
    if not ticket:
        console.print("[dim]Nothing to work on. Goodbye![/dim]")
        sys.exit(0)

    # Step 3 — ask for branch (with validation)
    branch = console.input("\n[bold green]Branch to commit to:[/bold green] ").strip()
    if not branch:
        console.print("[red]No branch specified. Exiting.[/red]")
        sys.exit(1)

    if is_protected_branch(branch):
        console.print(f"[bold red]BLOCKED: '{branch}' is a protected branch (main, master, develop, etc.).[/bold red]")
        console.print("[yellow]Use a feature branch like: feature/{ticket_id}-description[/yellow]")
        sys.exit(1)

    # Step 4 — confirm
    proceed = console.input(
        f"\n[bold]Work on [yellow]{ticket['id']}[/yellow] "
        f"on branch [cyan]{branch}[/cyan]? (y/n):[/bold] "
    ).strip().lower()
    if proceed not in ("y", "yes"):
        console.print("[dim]Cancelled.[/dim]")
        sys.exit(0)

    # Step 5 — run the LangGraph pipeline
    console.print("\n[bold green]Starting Dev Agent pipeline...[/bold green]\n")

    app = compile_graph()

    initial_state = {
        "planning_file": planning_file,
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
        "branch": branch,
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

    # Track state for human checkpoints and final summary
    ticket_id = ticket["id"]
    pipeline_cancelled = False

    # Accumulated quality results for final summary table
    final_lint_passed: bool | None = None
    final_type_check_passed: bool | None = None
    final_test_passed: bool | None = None
    final_review_passed: bool | None = None
    final_lint_retries: int = 0
    final_test_retries: int = 0
    final_review_retries: int = 0

    # Hard safety cap on graph iterations. Each gate allows max_retries=2
    # so the theoretical maximum is ~18 node visits per ticket; 50 is a
    # generous ceiling that catches runaway loops without ever stopping a
    # healthy run.
    MAX_STEPS = 50
    step_count = 0

    stream_config = {"configurable": {"thread_id": f"run-{ticket_id}"}}

    for step in app.stream(initial_state, config=stream_config):
        step_count += 1
        if step_count > MAX_STEPS:
            console.print(f"[bold red]ABORT:[/bold red] Exceeded {MAX_STEPS} graph steps — possible infinite loop.")
            rollback_ticket(planning_file, ticket_id)
            pipeline_cancelled = True
            break

        node_name = list(step.keys())[0]
        node_output = step[node_name]

        # ── pick_ticket ───────────────────────────────────────────────
        if node_name == "pick_ticket":
            t = node_output.get("ticket")
            if t:
                tid = t.id if hasattr(t, "id") else t.get("id", "?")
                console.print(f"  [cyan][pick_ticket][/cyan] Working on: {tid}")
            elif node_output.get("error"):
                console.print(f"  [red][pick_ticket][/red] {node_output['error']}")

        # ── explore_codebase ──────────────────────────────────────────
        elif node_name == "explore_codebase":
            ctx_len = len(node_output.get("rag_context", ""))
            branch_ctx = node_output.get("branch_context", "")
            console.print(f"  [cyan][explore][/cyan] RAG context: {ctx_len} chars")
            if branch_ctx:
                console.print(f"  [cyan][explore][/cyan] Branch context: {len(branch_ctx)} chars (prior work on branch)")

        # ── make_plan + HUMAN APPROVAL ────────────────────────────────
        elif node_name == "make_plan":
            plan = node_output.get("plan", "")
            console.print(f"\n  [cyan][make_plan][/cyan] Plan generated ({len(plan)} chars)")
            console.print(Panel(plan[:2000], title="[bold]Implementation Plan[/bold]", border_style="blue"))

            # ── HUMAN APPROVAL GATE 1: Plan ───────────────────────────
            console.print()
            approval = console.input(
                "[bold yellow]Approve this plan? (y = proceed / n = cancel / r = revise):[/bold yellow] "
            ).strip().lower()

            if approval in ("n", "no"):
                console.print("[red]Plan rejected. Cancelling pipeline.[/red]")
                rollback_ticket(planning_file, ticket_id)
                pipeline_cancelled = True
                break
            elif approval in ("r", "revise"):
                # Revision loop — collect feedback, re-generate plan, re-ask.
                # We patch the revised plan into graph state via update_state()
                # so write_code_node sees the revised version.
                MAX_REVISIONS = 5
                for rev_round in range(MAX_REVISIONS):
                    feedback = console.input(
                        "[bold cyan]What should change?[/bold cyan] "
                    ).strip()
                    if not feedback:
                        console.print("[yellow]No feedback given — keeping current plan.[/yellow]")
                        break
                    console.print("[dim]Revising plan...[/dim]")
                    # Build a minimal state dict with what revise_plan needs.
                    # ticket comes from pick_ticket_node output — walk through
                    # accumulated node_outputs if the current step doesn't have it.
                    ticket_obj = node_output.get("ticket")
                    if ticket_obj is None:
                        # Search through the snapshot of graph state
                        try:
                            snap = app.get_state(stream_config)
                            ticket_obj = snap.values.get("ticket")
                        except Exception:
                            pass
                    rev_state = {
                        "ticket": ticket_obj,
                        "target_repos": initial_state.get("target_repos", []),
                        "plan": node_output.get("plan", ""),
                    }
                    try:
                        new_plan = revise_plan(rev_state, feedback)
                    except Exception as e:
                        console.print(f"[red]Revision failed: {e}[/red]")
                        break
                    node_output["plan"] = new_plan
                    # Patch the revised plan into graph state
                    app.update_state(stream_config, {"plan": new_plan})
                    console.print(Panel(new_plan[:2000], title="[bold]Revised Plan[/bold]", border_style="blue"))
                    again = console.input(
                        "[bold yellow]Approve revised plan? (y = proceed / n = cancel / r = revise again):[/bold yellow] "
                    ).strip().lower()
                    if again in ("n", "no"):
                        console.print("[red]Plan rejected. Cancelling pipeline.[/red]")
                        rollback_ticket(planning_file, ticket_id)
                        pipeline_cancelled = True
                        break
                    elif again in ("r", "revise"):
                        continue  # next revision round
                    else:
                        # approved
                        break
                else:
                    console.print("[yellow]Max revisions reached — proceeding with current plan.[/yellow]")
                if pipeline_cancelled:
                    break
                console.print("[green]Plan approved. Writing code...[/green]\n")
            else:
                console.print("[green]Plan approved. Writing code...[/green]\n")

        # ── write_code ────────────────────────────────────────────────
        elif node_name == "write_code":
            changes = node_output.get("file_changes", [])
            deps = node_output.get("new_dependencies", [])
            console.print(f"  [cyan][write_code][/cyan] {len(changes)} file(s) written")
            for c in changes:
                action_icon = "+" if c.get("action") == "create" else "~"
                console.print(f"    {action_icon} {c.get('repo', '?')}/{c.get('path', '?')}")
            # Surface write_code failures (failed edits, unparsed blocks, preserved-prior)
            # so silent drops aren't invisible. Look only at log entries from THIS
            # write_code invocation (last few entries tagged node="write_code").
            recent_log = node_output.get("run_log", [])[-25:]
            failures = [e for e in recent_log
                        if isinstance(e, dict) and e.get("node") == "write_code" and e.get("success") is False]
            for f in failures:
                console.print(f"    [yellow]![/yellow] {f.get('action', '?')}: {f.get('detail', '')}")
            if deps:
                console.print(f"  [cyan][write_code][/cyan] {len(deps)} dependencies installed:")
                for d in deps:
                    console.print(f"    pkg: {d.get('repo', '?')}/{d.get('package', '?')}")

        # ── auto_format (prettier/ruff --write on changed files only) ─
        elif node_name == "auto_format":
            recent_log = node_output.get("run_log", [])[-10:]
            fmt_entries = [e for e in recent_log
                           if isinstance(e, dict) and e.get("node") == "auto_format"]
            if fmt_entries:
                console.print(f"  [cyan][auto_format][/cyan] Formatted changed files (prettier/ruff --write)")
                for e in fmt_entries:
                    if e.get("success") is False:
                        console.print(f"    [yellow]![/yellow] {e.get('action', '?')}: {e.get('detail', '')}")

        # ── run_quality (lint + type check) ───────────────────────────
        elif node_name == "run_quality":
            lint_ok = node_output.get("lint_passed", False)
            type_ok = node_output.get("type_check_passed", False)
            lint_retries = node_output.get("lint_retries", 0)
            # Capture for final summary
            final_lint_passed = lint_ok
            final_type_check_passed = type_ok
            final_lint_retries = lint_retries

            if lint_ok:
                console.print(f"  [green][quality][/green] Lint PASSED")
            else:
                lint_detail = node_output.get("lint_output", "")
                console.print(f"  [yellow][quality][/yellow] Lint FAILED (retry {lint_retries}/2)")
                if lint_detail:
                    console.print(Panel(
                        lint_detail[:2000],
                        title="[bold yellow]Lint Errors[/bold yellow]",
                        border_style="yellow",
                    ))

            if type_ok:
                console.print(f"  [green][quality][/green] Type check PASSED")
            else:
                type_output = node_output.get("type_check_output", "")
                console.print(f"  [yellow][quality][/yellow] Type check FAILED")
                if type_output:
                    console.print(Panel(
                        type_output[:1000],
                        title="[bold yellow]Type Errors[/bold yellow]",
                        border_style="yellow",
                    ))

        # ── run_tests ─────────────────────────────────────────────────
        elif node_name == "run_tests":
            test_ok = node_output.get("test_passed", False)
            test_retries = node_output.get("test_retries", 0)
            # Capture for final summary
            final_test_passed = test_ok
            final_test_retries = test_retries

            if test_ok:
                console.print(f"  [green][tests][/green] Tests PASSED")
            else:
                test_output = node_output.get("test_output", "")
                console.print(f"  [red][tests][/red] Tests FAILED (retry {test_retries}/2)")
                if test_output:
                    console.print(Panel(
                        test_output[:1500],
                        title="[bold red]Test Output[/bold red]",
                        border_style="red",
                    ))

        # ── review_code + HUMAN APPROVAL ──────────────────────────────
        elif node_name == "review_code":
            passed = node_output.get("review_passed", False)
            review_retries = node_output.get("review_retries", 0)
            checklist = node_output.get("review_checklist", [])
            # Capture for final summary
            final_review_passed = passed
            final_review_retries = review_retries

            if passed:
                console.print(f"\n  [green][review][/green] Reviewer APPROVED")
                for item in checklist:
                    console.print(f"    {item}")

                # ── Acceptance score ──────────────────────────────────
                _show_acceptance_score(console, checklist)

                # ── HUMAN APPROVAL GATE 2: Code ──────────────────────
                console.print()
                approval = console.input(
                    "[bold yellow]What would you like to do? (y = commit & push / n = cancel / c = check manually):[/bold yellow] "
                ).strip().lower()

                if approval in ("c", "check"):
                    console.print("[cyan]Changes left on disk for manual review. Ticket stays In Progress.[/cyan]")
                    console.print("[cyan]Review the files, make any edits, then commit manually.[/cyan]")
                    pipeline_cancelled = True
                    break
                elif approval not in ("y", "yes"):
                    console.print("[red]Code rejected by user. Cancelling pipeline.[/red]")
                    rollback_ticket(planning_file, ticket_id)
                    pipeline_cancelled = True
                    break
                else:
                    console.print("[green]Code approved. Committing...[/green]\n")
            else:
                console.print(f"\n  [red][review][/red] Reviewer REJECTED (retry {review_retries}/2)")
                feedback = node_output.get("review_feedback", "")
                console.print(Panel(
                    feedback[:1500],
                    title="[bold red]Reviewer Feedback[/bold red]",
                    border_style="red",
                ))

                # ── SAFETY: never commit without explicit human approval ──
                # When review_retries hits max_retries, graph.py's after_review
                # falls through to commit_push regardless of rejection. Without
                # this gate, rejected code would be pushed with zero confirmation.
                max_retries_allowed = node_output.get("max_retries", 2)
                if review_retries >= max_retries_allowed:
                    console.print()
                    console.print(
                        "[bold red]⚠  Reviewer retries exhausted. The graph will proceed to "
                        "commit_push despite rejection unless you cancel here.[/bold red]"
                    )

                    # ── Acceptance score ──────────────────────────────
                    _show_acceptance_score(console, checklist)

                    approval = console.input(
                        "[bold yellow]What would you like to do? "
                        "(y = commit & push / n = cancel / c = check manually):[/bold yellow] "
                    ).strip().lower()
                    if approval in ("c", "check"):
                        console.print("[cyan]Changes left on disk for manual review. Ticket stays In Progress.[/cyan]")
                        console.print("[cyan]Review the files, make any edits, then commit manually.[/cyan]")
                        pipeline_cancelled = True
                        break
                    elif approval not in ("y", "yes"):
                        console.print("[red]Commit cancelled. Rolling back ticket.[/red]")
                        rollback_ticket(planning_file, ticket_id)
                        pipeline_cancelled = True
                        break
                    else:
                        console.print(
                            "[yellow]Proceeding with commit despite reviewer rejection "
                            "(human override)...[/yellow]\n"
                        )

        # ── commit_push ───────────────────────────────────────────────
        elif node_name == "commit_push":
            # Show diff preview
            diff_preview = node_output.get("diff_preview", "")
            if diff_preview:
                console.print(Panel(
                    diff_preview[:3000],
                    title="[bold]Diff Preview[/bold]",
                    border_style="dim",
                ))

            if node_output.get("committed"):
                msg = node_output.get("commit_message", "")
                console.print(f"  [green][commit][/green] Committed & pushed: {msg}")
            elif node_output.get("error"):
                console.print(f"  [red][commit][/red] {node_output['error']}")

            # Surface any silent drops / unchanged files from git_commit.
            # These are logged with success=False inside commit_push_node;
            # pull the latest commit_push entries and print them.
            recent = node_output.get("run_log", [])[-20:]
            drops = [e for e in recent
                     if isinstance(e, dict)
                     and e.get("node") == "commit_push"
                     and e.get("action") in ("not_staged", "dropped_from_commit")]
            for d in drops:
                console.print(f"    [yellow]![/yellow] {d.get('action', '?')}: {d.get('detail', '')}")

        # ── close_ticket ──────────────────────────────────────────────
        elif node_name == "close_ticket":
            console.print(f"  [green][close][/green] Ticket marked Done")

    # ── Final summary ─────────────────────────────────────────────────────
    if not pipeline_cancelled:
        console.print()

        # Audit log summary
        summary_table = Table(title="Run Summary", border_style="green")
        summary_table.add_column("Check", style="white")
        summary_table.add_column("Result", style="white")
        summary_table.add_column("Retries", justify="center")

        # Collect final state from tracked step outputs
        def _status(val: bool | None) -> str:
            if val is True:
                return "[green]PASS[/green]"
            if val is False:
                return "[red]FAIL[/red]"
            return "[dim]SKIP[/dim]"

        summary_table.add_row(
            "Lint", _status(final_lint_passed),
            str(final_lint_retries) if final_lint_passed is not None else "-",
        )
        summary_table.add_row(
            "Type Check", _status(final_type_check_passed),
            "-",
        )
        summary_table.add_row(
            "Tests", _status(final_test_passed),
            str(final_test_retries) if final_test_passed is not None else "-",
        )
        summary_table.add_row(
            "Review", _status(final_review_passed),
            str(final_review_retries) if final_review_passed is not None else "-",
        )
        console.print(summary_table)

        console.print(Panel(
            f"[bold green]Ticket complete![/bold green]\n"
            f"Branch: {branch}\n"
            f"Audit log saved to: dev-agent/output/\n\n"
            f"Run `python main.py` again for the next ticket.",
            border_style="green",
        ))
    else:
        console.print(Panel(
            "[bold yellow]Pipeline cancelled.[/bold yellow]\n"
            f"Ticket {ticket_id} has been reset to 'To Do'.\n"
            "Run `python main.py` again to retry.",
            border_style="yellow",
        ))


if __name__ == "__main__":
    main()
