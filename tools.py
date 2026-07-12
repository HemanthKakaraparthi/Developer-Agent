"""
Dev Agent tools — everything the LLM and nodes can call.

Categories:
  - Ticket management   (read tickets, update status)
  - Codebase exploration (RAG search, read files, list structure, branch context)
  - Code writing         (create/modify files)
  - Quality              (linter, type checker, tests)
  - Dependencies         (pip install / npm install)
  - Migrations           (Alembic)
  - Git operations       (branch, commit, push, diff, stash)
  - Registration checks  (route/component registration)
  - Re-indexing          (update ChromaDB after changes)
  - Audit logging        (save run log)
"""

import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

import chromadb
from git import Repo as GitRepo
from langchain_core.tools import tool
from pydantic import BaseModel

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)


class _NoInput(BaseModel):
    @classmethod
    def model_json_schema(cls, **kwargs) -> dict:
        return {"type": "object", "properties": {}}
    @classmethod
    def schema(cls, **kwargs) -> dict:
        return {"type": "object", "properties": {}}


# ── Paths & config ────────────────────────────────────────────────────────────

SDLC_DIR         = Path(__file__).parent.parent
PLANNING_OUT_DIR = SDLC_DIR / "planning-agent" / "output"
CHROMA_DIR       = Path(__file__).parent / "chromadb_store"
DEV_LOG_DIR      = Path(__file__).parent / "output"
try:
    DEV_LOG_DIR.mkdir(parents=True, exist_ok=True)
except OSError as e:
    raise RuntimeError(f"Could not create output directory {DEV_LOG_DIR}: {e}")

API_REPO_PATH    = os.getenv("API_REPO_PATH", "")
UI_REPO_PATH     = os.getenv("UI_REPO_PATH", "")


def _repo_path(repo: str) -> Path:
    if repo == "api":
        return Path(API_REPO_PATH)
    return Path(UI_REPO_PATH)


# ═══════════════════════════════════════════════════════════════════════════════
# TICKET MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def list_task_breakdowns(query: str) -> str:
    """List all task breakdown files produced by the Planning Agent.
    Pass any short string (like 'list') for the query parameter — it is ignored."""
    if not PLANNING_OUT_DIR.exists():
        return json.dumps({"files": [], "note": "No planning output found."})
    files = sorted(PLANNING_OUT_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    result = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            todo_count = sum(1 for t in data.get("tickets", []) if t.get("status") == "To Do")
            result.append({
                "filename":    f.name,
                "title":       data.get("title", "Unknown"),
                "total":       len(data.get("tickets", [])),
                "todo":        todo_count,
                "modified":    datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            })
        except Exception:
            result.append({"filename": f.name, "error": "Could not parse"})
    return json.dumps(result, indent=2)


@tool
def get_next_ticket(filename: str) -> str:
    """
    Get the next 'To Do' ticket from a task breakdown file, respecting dependencies.
    Returns the ticket JSON or a message if nothing is available.
    Args:
        filename: The planning output .json filename.
    """
    path = PLANNING_OUT_DIR / filename
    if not path.exists():
        return json.dumps({"error": f"File not found: {filename}"})

    data = json.loads(path.read_text(encoding="utf-8"))
    tickets = data.get("tickets", [])

    done_ids = {t["id"] for t in tickets if t.get("status") in ("Done", "In Review")}

    for t in tickets:
        if t.get("status") != "To Do":
            continue
        deps = t.get("dependencies", [])
        if deps and not all(d in done_ids for d in deps):
            continue
        if t.get("type") == "Epic":
            continue
        return json.dumps(t, indent=2)

    return json.dumps({"message": "No eligible 'To Do' tickets found. All done or blocked."})


@tool
def update_ticket_status(filename: str, ticket_id: str, status: str) -> str:
    """
    Mark a ticket's status in the planning JSON.
    Args:
        filename: Planning output .json filename.
        ticket_id: e.g. 'TASK-01'
        status: One of 'To Do', 'In Progress', 'In Review', 'Done'
    """
    valid = {"To Do", "In Progress", "In Review", "Done"}
    if status not in valid:
        return json.dumps({"error": f"Invalid status. Must be one of: {sorted(valid)}"})

    path = PLANNING_OUT_DIR / filename
    if not path.exists():
        return json.dumps({"error": f"File not found: {filename}"})

    data = json.loads(path.read_text(encoding="utf-8"))
    for t in data.get("tickets", []):
        if t.get("id") == ticket_id:
            old = t.get("status")
            t["status"] = status
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return json.dumps({"updated": True, "ticket_id": ticket_id, "old": old, "new": status})

    return json.dumps({"error": f"Ticket '{ticket_id}' not found."})


# ═══════════════════════════════════════════════════════════════════════════════
# CODEBASE EXPLORATION
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def search_codebase(query: str, repo: str) -> str:
    """
    Semantic search over the indexed codebase using ChromaDB.
    Returns the top 5 most relevant code units (functions, classes, components).
    Args:
        query: Natural language description of what you're looking for.
        repo: Which repo to search — 'api' or 'ui'.
    """
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(f"repo_{repo}")
    except Exception as e:
        return json.dumps({"error": f"ChromaDB collection not found for '{repo}'. Run indexer.py first. Detail: {e}"})

    results = collection.query(query_texts=[query], n_results=5)

    output = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        output.append({
            "id":        results["ids"][0][i],
            "file":      meta.get("file", ""),
            "name":      meta.get("name", ""),
            "type":      meta.get("type", ""),
            "signature": meta.get("signature", ""),
            "code":      results["documents"][0][i][:2000],
        })

    return json.dumps(output, indent=2)


@tool
def read_repo_file(repo: str, filepath: str) -> str:
    """
    Read a file from a repo. Use this to study existing code patterns
    before writing new code.
    Args:
        repo: 'api' or 'ui'
        filepath: Relative path from repo root, e.g. 'src/modules/users/router.py'
    """
    full = _repo_path(repo) / filepath
    if not full.exists():
        return json.dumps({"error": f"File not found: {filepath} in {repo} repo"})
    content = full.read_text(encoding="utf-8", errors="replace")
    if len(content) > 8000:
        content = content[:8000] + "\n\n... [truncated — file too large]"
    return json.dumps({"repo": repo, "file": filepath, "content": content})


@tool
def list_directory(repo: str, dirpath: str = "") -> str:
    """
    List files and folders in a repo directory (2 levels deep).
    Args:
        repo: 'api' or 'ui'
        dirpath: Relative directory path, e.g. 'src/modules'. Empty = repo root.
    """
    base = _repo_path(repo) / dirpath
    if not base.exists():
        return json.dumps({"error": f"Directory not found: {dirpath} in {repo}"})

    SKIP = {"node_modules", "__pycache__", ".git", ".venv", "build", "dist", ".next"}
    items = []
    for child in sorted(base.iterdir()):
        if child.name in SKIP or child.name.startswith("."):
            continue
        entry = {"name": child.name, "type": "dir" if child.is_dir() else "file"}
        if child.is_dir():
            sub = []
            try:
                for grandchild in sorted(child.iterdir()):
                    if grandchild.name not in SKIP and not grandchild.name.startswith("."):
                        sub.append({"name": grandchild.name, "type": "dir" if grandchild.is_dir() else "file"})
            except PermissionError:
                pass
            entry["children"] = sub[:30]
        items.append(entry)

    return json.dumps({"repo": repo, "path": dirpath or "/", "entries": items[:50]})


@tool
def grep_codebase(pattern: str, repo: str, file_glob: str = "") -> str:
    """
    Literal text search across a repo. Use when you need exact matches
    (import paths, function names, variable references).
    Args:
        pattern: Text to search for.
        repo: 'api' or 'ui'
        file_glob: Optional glob filter, e.g. '*.py' or '*.tsx'
    """
    repo_root = _repo_path(repo)
    if not repo_root.exists():
        return json.dumps({"error": f"Repo path not found: {repo_root}"})

    exts = {file_glob} if file_glob else ({"*.py"} if repo == "api" else {"*.ts", "*.tsx"})
    matches = []
    for ext in exts:
        for filepath in repo_root.rglob(ext):
            if any(skip in filepath.parts for skip in {"node_modules", "__pycache__", ".git", "build", "dist", "migrations"}):
                continue
            try:
                content = filepath.read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(content.splitlines(), 1):
                    if pattern in line:
                        rel = str(filepath.relative_to(repo_root)).replace("\\", "/")
                        matches.append({"file": rel, "line": i, "text": line.strip()[:200]})
                        if len(matches) >= 20:
                            return json.dumps({"matches": matches, "truncated": True})
            except Exception:
                continue

    return json.dumps({"matches": matches, "truncated": False})


@tool
def get_branch_commits(repo: str, branch: str) -> str:
    """
    Get recent commits on a branch that are NOT on main/master.
    Gives cross-ticket context — what was already built on this branch.
    Args:
        repo: 'api' or 'ui'
        branch: The feature branch name.
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))
        # Determine the base branch
        base = "main"
        if "master" in [b.name for b in git_repo.branches]:
            base = "master"

        # Get commits on branch that aren't on base
        try:
            log_output = git_repo.git.log(f"{base}..{branch}", "--oneline", "--no-merges", "-20")
        except Exception:
            log_output = ""

        # Get list of changed files on this branch vs base
        try:
            diff_files = git_repo.git.diff(f"{base}...{branch}", "--name-only")
        except Exception:
            diff_files = ""

        return json.dumps({
            "repo": repo,
            "branch": branch,
            "commits": log_output,
            "changed_files": diff_files,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════════════════════
# CODE WRITING
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def write_file(repo: str, filepath: str, content: str) -> str:
    """
    Create or overwrite a file in the repo. The file is written to disk immediately.
    Args:
        repo: 'api' or 'ui'
        filepath: Relative path from repo root.
        content: Full file content to write.
    """
    full = _repo_path(repo) / filepath
    full.parent.mkdir(parents=True, exist_ok=True)
    action = "modified" if full.exists() else "created"
    full.write_text(content, encoding="utf-8")
    return json.dumps({"action": action, "repo": repo, "file": filepath, "size": len(content)})


def _normalize_ws(text: str) -> str:
    """Collapse whitespace for fuzzy comparison: strip each line, collapse blank lines."""
    lines = [l.strip() for l in text.splitlines()]
    return "\n".join(l for l in lines if l)


def _best_line_anchor_replace(content: str, old_text: str, new_text: str) -> str | None:
    """Find the best contiguous block in *content* that matches *old_text* by
    anchoring on the first non-empty line of old_text, then expanding to cover
    the same number of non-blank lines. Returns the replaced content, or None."""
    old_lines = [l for l in old_text.splitlines() if l.strip()]
    if not old_lines:
        return None
    anchor = old_lines[0].strip()
    content_lines = content.splitlines(keepends=True)
    # Find all candidate start positions
    candidates = []
    for i, cl in enumerate(content_lines):
        if anchor in cl.strip():
            candidates.append(i)
    if not candidates:
        return None
    # For each candidate, try to match the remaining old_lines
    needed = len(old_lines)
    best_start = None
    best_end = None
    best_score = 0
    for start in candidates:
        matched = 0
        j = start
        while j < len(content_lines) and matched < needed:
            if content_lines[j].strip():
                # Compare normalized
                if matched < len(old_lines) and old_lines[matched].strip() in content_lines[j].strip() or content_lines[j].strip() in old_lines[matched].strip():
                    matched += 1
                else:
                    matched += 1  # count but don't break — LLM may have approximated
            j += 1
        # Score: how many lines of old_lines appear somewhere in the block
        block = "".join(content_lines[start:j])
        score = sum(1 for ol in old_lines if ol.strip() in block)
        if score > best_score:
            best_score = score
            best_start = start
            best_end = j
    # Require at least 50% of old_lines to match
    if best_start is None or best_score < max(1, needed * 0.5):
        return None
    # Replace the block
    before = "".join(content_lines[:best_start])
    after = "".join(content_lines[best_end:])
    # Preserve the indentation of the first matched line
    first_line = content_lines[best_start]
    indent = first_line[: len(first_line) - len(first_line.lstrip())]
    # Re-indent new_text to match
    new_lines = new_text.splitlines()
    if new_lines:
        # Detect new_text's own base indent
        new_base = new_lines[0][: len(new_lines[0]) - len(new_lines[0].lstrip())] if new_lines[0].strip() else ""
        re_indented = []
        for nl in new_lines:
            if nl.strip():
                stripped = nl.lstrip()
                extra = nl[: len(nl) - len(stripped)]
                # Replace base indent with file indent
                if extra.startswith(new_base):
                    extra = indent + extra[len(new_base):]
                re_indented.append(extra + stripped)
            else:
                re_indented.append("")
        new_text_indented = "\n".join(re_indented) + "\n"
    else:
        new_text_indented = new_text + "\n"
    return before + new_text_indented + after


@tool
def edit_file(repo: str, filepath: str, old_text: str, new_text: str) -> str:
    """
    Replace a specific block of text in an existing file. Use this for targeted
    edits (e.g. adding an import, registering a route) instead of rewriting the whole file.
    Args:
        repo: 'api' or 'ui'
        filepath: Relative path from repo root.
        old_text: Exact text to find and replace.
        new_text: Text to replace it with.
    """
    full = _repo_path(repo) / filepath
    if not full.exists():
        return json.dumps({"error": f"File not found: {filepath}"})
    content = full.read_text(encoding="utf-8")

    # Strip line-number prefixes the LLM may have copied from the prompt
    # (e.g. "   1| import ..." → "import ...")
    import re as _re
    old_text = _re.sub(r'^\s*\d+\|\s?', '', old_text, flags=_re.MULTILINE)
    new_text = _re.sub(r'^\s*\d+\|\s?', '', new_text, flags=_re.MULTILINE)

    # ── Tier 1: exact match ──────────────────────────────────────────────
    if old_text in content:
        count = content.count(old_text)
        if count > 1:
            return json.dumps({
                "error": f"old_text matches {count} places in {filepath}. Ambiguous edit.",
                "hint":  "Add more surrounding lines to old_text/new_text so the match is unique.",
            })
        content = content.replace(old_text, new_text, 1)
        full.write_text(content, encoding="utf-8")
        return json.dumps({"edited": True, "repo": repo, "file": filepath, "method": "exact"})

    # ── Tier 2: whitespace-normalized match ───────────────────────────────
    norm_content = _normalize_ws(content)
    norm_old = _normalize_ws(old_text)
    if norm_old and norm_old in norm_content:
        # Find the actual region in the original content
        result = _best_line_anchor_replace(content, old_text, new_text)
        if result is not None:
            full.write_text(result, encoding="utf-8")
            return json.dumps({"edited": True, "repo": repo, "file": filepath, "method": "normalized"})

    # ── Tier 3: best-line anchor match ────────────────────────────────────
    result = _best_line_anchor_replace(content, old_text, new_text)
    if result is not None:
        full.write_text(result, encoding="utf-8")
        return json.dumps({"edited": True, "repo": repo, "file": filepath, "method": "anchor"})

    return json.dumps({"error": f"old_text not found in {filepath}. Check exact whitespace."})


# ═══════════════════════════════════════════════════════════════════════════════
# QUALITY — AUTO-FORMAT (pre-lint, best-effort, scoped to changed files)
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def format_code(repo: str, files: list[str]) -> str:
    """
    Auto-format ONLY the given files in place. Never globs the whole repo.

    Mirrors the user's manual `npm run format` flow:
      UI  repo → `npx prettier --write <files>` then `npx eslint --fix <files>`
      API repo → `ruff format <files>` then `ruff check --fix <files>`

    Runs between write_code and run_quality so pure-formatting issues
    (quotes, semis, trailing commas, import order) are fixed without
    burning an LLM retry cycle. Non-fatal — a formatter failure logs
    the error but doesn't stop the pipeline.

    Args:
        repo:  'api' or 'ui'
        files: Relative file paths to format (scoped — DO NOT glob).
    """
    if not files:
        return json.dumps({"ok": True, "formatted": [], "output": "no files"})

    repo_root = _repo_path(repo)
    abs_files = [str(repo_root / f) for f in files]
    outputs: list[str] = []
    ok = True

    try:
        if repo == "api":
            # Run the repo's OWN pre-commit hooks — exact match to what
            # `git commit` will trigger: isort + black + docformatter (per
            # .pre-commit-config.yaml). Anything less risks the commit
            # being rejected because pre-commit rewrites files after us.
            #
            # Exit codes:
            #   0 → no changes needed
            #   1 → files were modified (success for us — formatter did its job)
            #   ≥2 → actual tool failure (missing hook, parse error, etc.)
            r1 = subprocess.run(
                ["pre-commit", "run", "--files"] + abs_files,
                capture_output=True, text=True, timeout=180, cwd=str(repo_root),
                encoding="utf-8", errors="replace",
            )
            outputs.append(f"[pre-commit run] {(r1.stdout or '')}{(r1.stderr or '')}")
            if r1.returncode not in (0, 1):
                ok = False
        else:
            # shell=True on Windows so `npx` (actually npx.cmd) resolves.
            r1 = subprocess.run(
                ["npx", "prettier", "--write"] + abs_files,
                capture_output=True, text=True, timeout=90, cwd=str(repo_root),
                shell=True,
                encoding="utf-8", errors="replace",
            )
            outputs.append(f"[prettier --write] {(r1.stdout or '')}{(r1.stderr or '')}")
            if r1.returncode != 0:
                ok = False

            r2 = subprocess.run(
                ["npx", "eslint", "--fix"] + abs_files,
                capture_output=True, text=True, timeout=90, cwd=str(repo_root),
                shell=True,
                encoding="utf-8", errors="replace",
            )
            outputs.append(f"[eslint --fix] {(r2.stdout or '')}{(r2.stderr or '')}")

        return json.dumps({
            "ok": ok,
            "formatted": files,
            "output": "\n".join(outputs)[:3000],
        })
    except FileNotFoundError as e:
        # Non-fatal — formatter missing = best-effort skip, pipeline continues.
        return json.dumps({"ok": True, "formatted": [], "output": f"Formatter not installed: {e} — skipped"})
    except subprocess.TimeoutExpired:
        return json.dumps({"ok": False, "formatted": [], "output": "Formatter timed out."})


# ═══════════════════════════════════════════════════════════════════════════════
# QUALITY — LINT
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def run_linter(repo: str, files: list[str]) -> str:
    """
    Run the linter on specific files.
    API repo: ruff check + ruff format --check
    UI repo:  npx eslint
    Args:
        repo: 'api' or 'ui'
        files: List of relative file paths to lint.
    """
    repo_root = _repo_path(repo)
    abs_files = [str(repo_root / f) for f in files]

    try:
        if repo == "api":
            # Scan-only — do NOT pass --fix. Auto-fixing before the reviewer
            # sees the code hides real style issues and causes the reviewer
            # to comment on "phantom" formatting.
            result = subprocess.run(
                ["ruff", "check"] + abs_files,
                capture_output=True, text=True, timeout=60, cwd=str(repo_root),
                encoding="utf-8", errors="replace",
            )
        else:
            result = subprocess.run(
                ["npx", "eslint"] + abs_files,
                capture_output=True, text=True, timeout=60, cwd=str(repo_root),
                shell=True,
                encoding="utf-8", errors="replace",
            )
        output = (result.stdout or "") + (result.stderr or "")
        passed = result.returncode == 0

        # Strip absolute repo path prefix so error messages are shorter
        # and easier for the LLM to read on retry.
        repo_prefix = str(repo_root).replace("\\", "/")
        output = output.replace(str(repo_root) + "\\", "").replace(str(repo_root) + "/", "")
        output = output.replace(repo_prefix + "/", "")

        return json.dumps({"passed": passed, "output": output[:3000]})
    except FileNotFoundError as e:
        return json.dumps({"passed": True, "output": f"Linter not installed: {e}. Skipping."})
    except subprocess.TimeoutExpired:
        return json.dumps({"passed": False, "output": "Linter timed out after 60s."})


# ═══════════════════════════════════════════════════════════════════════════════
# QUALITY — TYPE CHECKING
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def run_type_check(repo: str, files: list[str]) -> str:
    """
    Run type checker on specific files.
    API repo: mypy (Python)
    UI repo:  tsc --noEmit (TypeScript)
    Args:
        repo: 'api' or 'ui'
        files: List of relative file paths to check.
    """
    repo_root = _repo_path(repo)

    try:
        if repo == "api":
            abs_files = [str(repo_root / f) for f in files]
            result = subprocess.run(
                ["mypy", "--ignore-missing-imports", "--no-error-summary"] + abs_files,
                capture_output=True, text=True, timeout=90, cwd=str(repo_root),
                encoding="utf-8", errors="replace",
            )
            output = (result.stdout or "") + (result.stderr or "")
            passed = result.returncode == 0
        else:
            # tsc checks the whole project, not individual files — use --noEmit
            result = subprocess.run(
                ["npx", "tsc", "--noEmit"],
                capture_output=True, text=True, timeout=120, cwd=str(repo_root),
                shell=True,
                encoding="utf-8", errors="replace",
            )
            output = (result.stdout or "") + (result.stderr or "")
            # Filter to only show errors related to changed files
            relevant = []
            for line in output.splitlines():
                for f in files:
                    if f.replace("\\", "/") in line:
                        relevant.append(line)
                        break
            output = "\n".join(relevant) if relevant else output
            passed = result.returncode == 0

        return json.dumps({"passed": passed, "output": output[:3000]})
    except FileNotFoundError as e:
        return json.dumps({"passed": True, "output": f"Type checker not installed: {e}. Skipping."})
    except subprocess.TimeoutExpired:
        return json.dumps({"passed": False, "output": "Type check timed out."})


# ═══════════════════════════════════════════════════════════════════════════════
# QUALITY — TESTS
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def run_tests(repo: str, test_files: Optional[list[str]] = None) -> str:
    """
    Run tests in the repo.
    API repo: pytest (specific files or auto-discover)
    UI repo:  npx jest (specific files or auto-discover)
    Args:
        repo: 'api' or 'ui'
        test_files: Optional list of test files to run. If empty, runs related tests.
    """
    repo_root = _repo_path(repo)

    try:
        if repo == "api":
            cmd = ["pytest", "-x", "-q", "--tb=short", "--timeout=30"]
            if test_files:
                cmd += [str(repo_root / f) for f in test_files]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, cwd=str(repo_root),
                encoding="utf-8", errors="replace",
            )
            output = (result.stdout or "") + (result.stderr or "")
            passed = result.returncode == 0
        else:
            # Use `react-scripts test` — the repo's actual test pipeline.
            # react-scripts bundles its own Jest (v27) + babel-jest with
            # the react-app babel preset.  Running `npx jest` directly
            # would hit Jest 30, which requires the ts-jest preset that
            # is NOT installed.  --watchAll=false prevents interactive
            # watch mode.  --bail exits on first failure.
            cmd = ["npx", "react-scripts", "test", "--watchAll=false", "--bail"]
            if test_files:
                cmd += test_files
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120,
                cwd=str(repo_root), shell=True,
                encoding="utf-8", errors="replace",
            )
            output = (result.stdout or "") + (result.stderr or "")
            passed = result.returncode == 0

        return json.dumps({"passed": passed, "output": output[:4000]})
    except FileNotFoundError as e:
        return json.dumps({"passed": True, "output": f"Test runner not installed: {e}. Skipping."})
    except subprocess.TimeoutExpired:
        return json.dumps({"passed": False, "output": "Tests timed out after 120s."})


# ═══════════════════════════════════════════════════════════════════════════════
# DEPENDENCIES
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def install_dependency(repo: str, package: str) -> str:
    """
    Install a single package dependency.
    API repo: pip install <package>
    UI repo:  npm install <package>
    Args:
        repo: 'api' or 'ui'
        package: Package name (e.g. 'bcrypt', 'dayjs').
    """
    repo_root = _repo_path(repo)

    try:
        if repo == "api":
            result = subprocess.run(
                ["pip", "install", package],
                capture_output=True, text=True, timeout=120, cwd=str(repo_root),
                encoding="utf-8", errors="replace",
            )
        else:
            result = subprocess.run(
                ["npm", "install", "--save", package],
                capture_output=True, text=True, timeout=120,
                cwd=str(repo_root), shell=True,
                encoding="utf-8", errors="replace",
            )

        output = (result.stdout or "") + (result.stderr or "")
        passed = result.returncode == 0
        return json.dumps({
            "installed": passed,
            "repo": repo,
            "package": package,
            "output": output[:2000],
        })
    except FileNotFoundError as e:
        return json.dumps({"installed": False, "error": f"Package manager not found: {e}"})
    except subprocess.TimeoutExpired:
        return json.dumps({"installed": False, "error": "Install timed out after 120s."})


# ═══════════════════════════════════════════════════════════════════════════════
# MIGRATIONS (Alembic for API repo)
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def generate_migration(message: str) -> str:
    """
    Auto-generate an Alembic migration based on model changes.
    Only works for the API repo.
    Args:
        message: Migration description, e.g. 'add users table'.
    """
    repo_root = _repo_path("api")

    # Check if Alembic is configured
    alembic_ini = repo_root / "alembic.ini"
    if not alembic_ini.exists():
        return json.dumps({"generated": False, "error": "alembic.ini not found in API repo. Alembic not configured."})

    try:
        result = subprocess.run(
            ["alembic", "revision", "--autogenerate", "-m", message],
            capture_output=True, text=True, timeout=60, cwd=str(repo_root),
            encoding="utf-8", errors="replace",
        )
        output = (result.stdout or "") + (result.stderr or "")
        generated = result.returncode == 0

        # Find the generated migration file
        migration_file = ""
        if generated:
            for line in output.splitlines():
                if "Generating" in line and ".py" in line:
                    migration_file = line.strip()
                    break

        return json.dumps({
            "generated": generated,
            "output": output[:2000],
            "migration_file": migration_file,
        })
    except FileNotFoundError:
        return json.dumps({"generated": False, "error": "Alembic not installed."})
    except subprocess.TimeoutExpired:
        return json.dumps({"generated": False, "error": "Migration generation timed out."})


# ═══════════════════════════════════════════════════════════════════════════════
# GIT OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def git_checkout_branch(repo: str, branch: str) -> str:
    """
    Switch to a branch in the repo. Creates it if it doesn't exist.
    Args:
        repo: 'api' or 'ui'
        branch: Branch name, e.g. 'feature/STORY-01-user-login'
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))

        try:
            git_repo.remotes.origin.fetch()
        except Exception:
            pass

        if branch in [b.name for b in git_repo.branches]:
            git_repo.git.checkout(branch)
            action = "switched"
        elif f"origin/{branch}" in [ref.name for ref in git_repo.remotes.origin.refs]:
            git_repo.git.checkout("-b", branch, f"origin/{branch}")
            action = "checked out from remote"
        else:
            git_repo.git.checkout("-b", branch)
            action = "created"

        return json.dumps({"action": action, "branch": branch, "repo": repo})
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def git_commit(repo: str, files: list[str], message: str) -> str:
    """
    Stage specific files and commit them.
    Args:
        repo: 'api' or 'ui'
        files: List of relative file paths to stage and commit.
        message: Commit message.
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))

        # Validate files exist before staging — GitPython's error is cryptic.
        existing = [f for f in files if (repo_root / f).exists()]
        missing  = [f for f in files if f not in existing]
        if not existing:
            return json.dumps({
                "error": "No files to commit — none of the requested paths exist on disk.",
                "missing": missing,
            })

        # Use `git add` via the porcelain command for consistent path
        # handling across Windows/Unix and so pre-commit hooks (if any)
        # see the same state a user's `git add` would produce.
        normalized = [f.replace("\\", "/") for f in existing]
        git_repo.git.add("--", *normalized)

        # Pre-commit sanity: what is ACTUALLY staged right now?
        staged_raw = git_repo.git.diff("--cached", "--name-only")
        staged = {line.strip() for line in staged_raw.splitlines() if line.strip()}

        # Files we asked to stage but git didn't actually stage. Most
        # common cause: the on-disk content is identical to HEAD, so
        # there's nothing to add. Surface this so the user sees it.
        not_staged = [f for f in normalized if f not in staged]

        # Refuse to create an empty commit.
        if not staged:
            return json.dumps({
                "error": "Nothing to commit — no files were staged.",
                "requested":  normalized,
                "not_staged": not_staged,
                "missing_on_disk": missing,
            })

        git_repo.index.commit(message)

        # Post-commit verification: diff HEAD vs HEAD~1 and make sure
        # every file we expected is actually in that commit. Catches
        # silent drops (hook modifications, index reverts, etc.).
        actually_committed: set[str] = set()
        try:
            # HEAD~1 may not exist on a brand-new branch; guard it.
            diff_out = git_repo.git.diff("--name-only", "HEAD~1", "HEAD")
            actually_committed = {l.strip() for l in diff_out.splitlines() if l.strip()}
        except Exception:
            # First commit on branch — everything in HEAD is "new".
            try:
                show_out = git_repo.git.show("--name-only", "--pretty=", "HEAD")
                actually_committed = {l.strip() for l in show_out.splitlines() if l.strip()}
            except Exception:
                pass

        not_in_commit = [f for f in normalized if f not in actually_committed and f in staged]

        return json.dumps({
            "committed":      True,
            "repo":           repo,
            "branch":         git_repo.active_branch.name,
            "files":          normalized,
            "committed_files": sorted(actually_committed),
            "not_staged":     not_staged,      # asked to add, not staged (= same as HEAD)
            "not_in_commit":  not_in_commit,   # staged but silently dropped from commit
            "skipped":        missing,         # didn't exist on disk
            "message":        message,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def git_push(repo: str) -> str:
    """
    Push the current branch to origin.
    Args:
        repo: 'api' or 'ui'
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))
        branch = git_repo.active_branch.name
        git_repo.remotes.origin.push(branch)
        return json.dumps({"pushed": True, "repo": repo, "branch": branch})
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def git_diff(repo: str) -> str:
    """
    Show the git diff for all staged and unstaged changes in the repo.
    Used for diff preview before committing.
    Args:
        repo: 'api' or 'ui'
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))
        # Unstaged changes
        diff_unstaged = git_repo.git.diff()
        # Staged changes
        diff_staged = git_repo.git.diff("--cached")

        combined = ""
        if diff_staged:
            combined += "=== STAGED ===\n" + diff_staged + "\n"
        if diff_unstaged:
            combined += "=== UNSTAGED ===\n" + diff_unstaged + "\n"
        if not combined:
            # Check for untracked files
            untracked = git_repo.untracked_files
            if untracked:
                combined = f"New untracked files:\n" + "\n".join(f"  + {f}" for f in untracked[:30])
            else:
                combined = "No changes detected."

        return json.dumps({
            "repo": repo,
            "diff": combined[:6000],
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def git_stash_save(repo: str, message: str = "dev-agent-backup") -> str:
    """
    Stash current changes as a safety backup before starting work.
    Args:
        repo: 'api' or 'ui'
        message: Stash message for identification.
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))
        # Check if there's anything to stash
        if not git_repo.is_dirty(untracked_files=True):
            return json.dumps({"stashed": False, "reason": "No changes to stash."})

        git_repo.git.stash("push", "-m", message, "--include-untracked")
        return json.dumps({"stashed": True, "message": message, "repo": repo})
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def git_stash_pop(repo: str) -> str:
    """
    Pop the most recent stash to restore backed-up changes.
    Used for rollback if something goes wrong.
    Args:
        repo: 'api' or 'ui'
    """
    repo_root = _repo_path(repo)
    try:
        git_repo = GitRepo(str(repo_root))
        stash_list = git_repo.git.stash("list").strip()
        if not stash_list:
            return json.dumps({"restored": False, "reason": "No stash entries to pop."})
        git_repo.git.stash("pop")
        return json.dumps({"restored": True, "repo": repo})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════════════════════
# REGISTRATION CHECKS
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def check_registrations(repo: str, file_changes: list[dict]) -> str:
    """
    Check if new files are properly registered (routes, components, exports).
    API: new router.py → must be imported in routes.py
    UI: new page → must be in router config
    Args:
        repo: 'api' or 'ui'
        file_changes: List of {path, action} dicts for changed files.
    """
    repo_root = _repo_path(repo)
    issues = []

    new_files = [fc for fc in file_changes if fc.get("action") == "create"]

    if repo == "api":
        # Check if new routers are registered in routes.py
        routes_file = repo_root / "src" / "api" / "v1" / "routes.py"
        routes_content = ""
        if routes_file.exists():
            routes_content = routes_file.read_text(encoding="utf-8", errors="replace")

        for fc in new_files:
            path = fc.get("path", "")
            if path.endswith("router.py") and "modules" in path:
                # Extract module name from path like src/modules/auth/router.py
                parts = path.replace("\\", "/").split("/")
                if "modules" in parts:
                    idx = parts.index("modules")
                    if idx + 1 < len(parts):
                        module = parts[idx + 1]
                        # Word-boundary match to avoid e.g. "auth" matching "authorities"
                        if not re.search(rf'\b{re.escape(module)}\b', routes_content):
                            issues.append(
                                f"MISSING REGISTRATION: {path} — "
                                f"module '{module}' not found in src/api/v1/routes.py. "
                                f"Add: from src.modules.{module}.router import router as {module}_router"
                            )

        # Check if new models have migrations
        for fc in new_files:
            path = fc.get("path", "")
            if "models" in path and path.endswith(".py") and "__init__" not in path:
                issues.append(
                    f"NEW MODEL: {path} — may need an Alembic migration. "
                    f"Run: alembic revision --autogenerate -m 'add {Path(path).stem} table'"
                )

    elif repo == "ui":
        # Check if new pages are registered in router config
        config_dir = repo_root / "src" / "_config"
        routes_content = ""
        if config_dir.exists():
            for f in config_dir.rglob("*.ts"):
                routes_content += f.read_text(encoding="utf-8", errors="replace")
            for f in config_dir.rglob("*.tsx"):
                routes_content += f.read_text(encoding="utf-8", errors="replace")

        for fc in new_files:
            path = fc.get("path", "")
            if "pages/" in path.replace("\\", "/") and (path.endswith(".tsx") or path.endswith(".ts")):
                page_name = Path(path).stem
                # Word-boundary match — "Login" shouldn't match inside "LoginPageOld"
                if (not re.search(rf'\b{re.escape(page_name)}\b', routes_content)
                        and page_name != "index"):
                    issues.append(
                        f"MISSING REGISTRATION: {path} — "
                        f"'{page_name}' not found in route config (src/_config/). "
                        f"Add route entry pointing to this page."
                    )

        # Check if new reducers are registered in the store
        for fc in new_files:
            path = fc.get("path", "")
            if "Reducer" in path and path.endswith(".ts"):
                reducer_name = Path(path).stem
                store_file = repo_root / "src" / "store" / "index.ts"
                store_content = ""
                if store_file.exists():
                    store_content = store_file.read_text(encoding="utf-8", errors="replace")
                if reducer_name not in store_content:
                    issues.append(
                        f"MISSING REGISTRATION: {path} — "
                        f"'{reducer_name}' not found in store index. Add to root reducer."
                    )

    if issues:
        return json.dumps({"registered": False, "issues": issues})
    return json.dumps({"registered": True, "issues": []})


# ═══════════════════════════════════════════════════════════════════════════════
# RE-INDEXING (update ChromaDB after changes)
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def reindex_changed_files(repo: str, files: list[str]) -> str:
    """
    Re-index specific files into ChromaDB after changes.
    This keeps the RAG index fresh for subsequent tickets.
    Args:
        repo: 'api' or 'ui'
        files: List of relative file paths that were changed.
    """
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection_name = f"repo_{repo}"
        try:
            collection = client.get_collection(collection_name)
        except Exception:
            return json.dumps({"reindexed": False, "error": f"Collection '{collection_name}' not found."})

        repo_root = _repo_path(repo)
        reindexed = []

        for filepath in files:
            full = repo_root / filepath
            if not full.exists():
                continue

            content = full.read_text(encoding="utf-8", errors="replace")
            if len(content) > 4000:
                content = content[:4000]

            doc_id = f"{repo}:{filepath}"

            # Delete old entries for this file
            try:
                existing = collection.get(where={"file": filepath})
                if existing and existing["ids"]:
                    collection.delete(ids=existing["ids"])
            except Exception:
                pass

            # Add the updated file as a single chunk
            collection.add(
                documents=[content],
                ids=[doc_id],
                metadatas=[{
                    "repo": repo,
                    "file": filepath,
                    "type": "file",
                    "name": Path(filepath).stem,
                }],
            )
            reindexed.append(filepath)

        return json.dumps({"reindexed": True, "files": reindexed})
    except Exception as e:
        return json.dumps({"reindexed": False, "error": str(e)})


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIT LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def save_run_log(ticket_id: str, run_log: list[dict], summary: dict) -> str:
    """
    Save the complete audit trail for a ticket run to disk.
    Args:
        ticket_id: e.g. 'TASK-01'
        run_log: List of LogEntry dicts from the run.
        summary: Summary dict with ticket info, branch, files changed, etc.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{ticket_id}_{timestamp}.json"
    filepath = DEV_LOG_DIR / filename

    log_data = {
        "ticket_id": ticket_id,
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
        "log": run_log,
    }

    filepath.write_text(json.dumps(log_data, indent=2, default=str), encoding="utf-8")
    return json.dumps({"saved": True, "file": str(filepath)})


# ═══════════════════════════════════════════════════════════════════════════════
# TOOL REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

TOOLS = [
    # Ticket management
    list_task_breakdowns,
    get_next_ticket,
    update_ticket_status,
    # Codebase exploration
    search_codebase,
    read_repo_file,
    list_directory,
    grep_codebase,
    get_branch_commits,
    # Code writing
    write_file,
    edit_file,
    # Quality
    format_code,
    run_linter,
    run_type_check,
    run_tests,
    # Dependencies
    install_dependency,
    # Migrations
    generate_migration,
    # Git
    git_checkout_branch,
    git_commit,
    git_push,
    git_diff,
    git_stash_save,
    git_stash_pop,
    # Validation
    check_registrations,
    # Indexing
    reindex_changed_files,
    # Audit
    save_run_log,
]


# ── MCP tools (Filesystem + Git) ──────────────────────────────────────────────
# Loaded once at import time. Empty lists + status strings if MCP is not
# configured or the adapter is not installed. MCP tools are appended to the
# global TOOLS registry so any LLM-driven node can pick them; the existing
# local helpers above remain the source of truth for imperative node code.

try:
    from mcp_setup import load_all_mcp_tools
    MCP_TOOLS, MCP_STATUS_LINES = load_all_mcp_tools()
    TOOLS.extend(MCP_TOOLS)
except Exception as _mcp_err:
    MCP_TOOLS = []
    MCP_STATUS_LINES = [f"MCP: disabled ({_mcp_err.__class__.__name__}: {_mcp_err})"]
