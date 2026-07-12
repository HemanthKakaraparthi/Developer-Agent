# Dev Agent

**SDLC Pipeline — Agent 3**

Takes Jira-style tickets from the Planning Agent and implements them — writes code
in the correct repo, runs linters, commits to a branch, and pushes.

---

## Pipeline Position

```
  Planning Agent output/*.json
    │
    │  tickets with descriptions, ACs, labels
    ▼
┌────────────────────────────────────────────┐
│               Dev Agent                    │  ← YOU ARE HERE
│                                            │
│  LangGraph state machine:                  │
│  pick_ticket → explore → plan → write      │
│       → lint → (retry?) → commit → push    │
└────────────────────────────────────────────┘
    │
    │  code committed to user-specified branch
    ▼
  API repo (test-and-learn-v2-API)
  UI repo  (test-and-learn-v2-UI)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r ../requirements.txt

# 2. Index both codebases (one-time, re-run when code changes)
python indexer.py --repo api --path C:/path/to/test-and-learn-v2-API
python indexer.py --repo ui  --path C:/path/to/test-and-learn-v2-UI

# 3. Run the agent
python main.py
```

---

## Environment Variables

In `SDLC/.env`:

```env
# LLM (same as other agents)
ASIMOV_BASE_URL=https://your-api-gateway/openai/v1
ASIMOV_API_KEY=your-api-key-here
ASIMOV_MODEL=openai/gpt-5-chat

# Repo paths (local clones)
API_REPO_PATH=C:/Users/heman/testops-2026/test-and-learn-v2-API
UI_REPO_PATH=C:/Users/heman/testops-2026/test-and-learn-v2-UI
```

---

## How It Works — One Ticket at a Time

```
$ python main.py

┌──────────────────────────────────────────┐
│  Available Task Breakdowns               │
│  # │ Title                  │ To Do │    │
│  1 │ Experiment Dashboard   │ 12    │    │
└──────────────────────────────────────────┘

Select a file: 1

┌──────────────────────────────────────────┐
│  Next Ticket                             │
│  TASK-01: Create POST /auth/login        │
│  Type: Task  |  Labels: backend, api     │
│                                          │
│  Create async function `login` in        │
│  src/modules/auth/router.py...           │
│                                          │
│  Acceptance Criteria:                    │
│  - Returns 200 + JWT on valid creds      │
│  - Returns 401 on invalid password       │
└──────────────────────────────────────────┘

Branch to commit to: feature/STORY-01-user-login

Work on TASK-01 on branch feature/STORY-01-user-login? (y/n): y

  [pick_ticket]      Working on: TASK-01
  [explore_codebase] RAG context: 4200 chars
  [make_plan]        Plan generated (850 chars)
  ┌─ Plan ─────────────────────────────────┐
  │ 1. Create src/modules/auth/router.py   │
  │ 2. Create src/modules/auth/controller  │
  │ 3. Edit src/api/v1/routes.py (add)     │
  └────────────────────────────────────────┘
  [write_code]       3 file(s) written
    create: api/src/modules/auth/router.py
    create: api/src/modules/auth/controller.py
    modify: api/src/api/v1/routes.py
  [run_quality]      Lint passed
  [commit_push]      Committed & pushed: feat(TASK-01): Create POST /auth/login
  [close_ticket]     Ticket marked Done

┌──────────────────────────────────────────┐
│  Ticket complete!                        │
│  Branch: feature/STORY-01-user-login     │
│  Run `python main.py` again for next.    │
└──────────────────────────────────────────┘
```

---

## LangGraph Pipeline

```
pick_ticket → explore_codebase → make_plan → write_code → run_quality
                                                  ↑              │
                                                  │     lint fail + retries left
                                                  └──────────────┘
                                                                 │
                                                        lint pass or max retries
                                                                 ↓
                                                          commit_push → close_ticket → END
```

| Node | What it does |
|------|-------------|
| `pick_ticket` | Reads the planning JSON, finds next "To Do" ticket (respecting dependencies), marks it "In Progress" |
| `explore_codebase` | RAG search in ChromaDB for similar code + lists directory structure of target repo |
| `make_plan` | LLM reads ticket + RAG context, outputs a plan (which files to create/modify, not actual code) |
| `write_code` | LLM writes actual code following repo conventions, creates/edits files on disk |
| `run_quality` | Runs `ruff` (API) or `eslint` (UI) on changed files |
| `commit_push` | Checks out branch, stages files, commits with `feat(TASK-01): title`, pushes to remote |
| `close_ticket` | Updates ticket status to "Done" in the planning JSON |

**Retry logic:** If lint fails, the agent loops back to `write_code` with the lint errors included in the prompt. Max 3 retries, then commits what it has for human review.

---

## Files in This Folder

### `schemas.py`

| Model | Purpose |
|-------|---------|
| `DevAgentState` | Full LangGraph state — carried through every node |
| `TicketSlim` | Subset of a planning ticket (read-only in dev agent) |
| `FileChange` | Tracks one file created or modified |
| `classify_repo()` | Maps ticket labels → repo names ("api" / "ui") |

**DevAgentState fields:**

| Field | Type | Description |
|-------|------|-------------|
| `planning_file` | str | Which planning JSON to read tickets from |
| `ticket` | TicketSlim | The current ticket being worked on |
| `target_repos` | list[str] | ["api"], ["ui"], or ["api", "ui"] |
| `rag_context` | str | Code snippets retrieved from ChromaDB |
| `repo_structure` | dict | Directory tree of relevant repo folders |
| `plan` | str | LLM's plan — which files to create/modify |
| `file_changes` | list[FileChange] | All files written in this run |
| `lint_output` | str | Linter output (fed back to LLM on retry) |
| `lint_passed` | bool | Whether lint succeeded |
| `retry_count` | int | How many lint-retry loops so far |
| `branch` | str | Git branch to commit to |
| `committed` | bool | Whether commit+push succeeded |
| `done` | bool | Whether the ticket is finished |

---

### `indexer.py`

One-time codebase indexer. Parses repos with **Tree-sitter**, extracts every function/class/component, stores in **ChromaDB**.

**How it works:**
1. Walks the repo, skips `node_modules`, `__pycache__`, `migrations`, etc.
2. Parses each file with Tree-sitter (Python grammar for API, TypeScript/TSX for UI)
3. Extracts top-level functions, classes, decorated definitions, exported components
4. Each unit stored with metadata: repo, file path, name, type, signature, line numbers
5. Batch-inserts into ChromaDB with cosine similarity

**Run:**
```bash
python indexer.py --repo api --path C:/path/to/test-and-learn-v2-API
python indexer.py --repo ui  --path C:/path/to/test-and-learn-v2-UI
```

**What gets indexed:**

| Repo | File types | Extracts |
|------|-----------|----------|
| API | `.py` | functions, classes, decorated endpoints (`@router.post`) |
| UI | `.ts`, `.tsx`, `.js`, `.jsx` | functions, classes, React components, exports |

**Storage:** `dev-agent/chromadb_store/` (local, persistent)

---

### `tools.py`

13 tools across 5 categories:

**Ticket management:**

| Tool | What it does |
|------|-------------|
| `list_task_breakdowns` | Lists all planning JSON files with title, total tickets, To Do count |
| `get_next_ticket` | Returns the next "To Do" ticket that has all dependencies met |
| `update_ticket_status` | Marks a ticket "In Progress", "In Review", or "Done" |

**Codebase exploration:**

| Tool | What it does |
|------|-------------|
| `search_codebase` | Semantic search via ChromaDB — finds similar code patterns |
| `read_repo_file` | Reads a specific file from either repo |
| `list_directory` | Lists files/folders 2 levels deep in a repo directory |
| `grep_codebase` | Literal text search across a repo (exact matches) |

**Code writing:**

| Tool | What it does |
|------|-------------|
| `write_file` | Creates or overwrites a file in a repo |
| `edit_file` | Find-and-replace a block of text in an existing file |

**Quality:**

| Tool | What it does |
|------|-------------|
| `run_linter` | Runs `ruff --fix` (API) or `npx eslint --fix` (UI) on specific files |

**Git operations:**

| Tool | What it does |
|------|-------------|
| `git_checkout_branch` | Switches to or creates a branch |
| `git_commit` | Stages files and commits with a message |
| `git_push` | Pushes current branch to origin |

---

### `nodes.py`

Each node is a function that receives the full state dict and returns a partial update.

**Key design — two system prompts:**
- `API_SYSTEM_PROMPT` — embeds FastAPI conventions from your actual codebase (module structure, BaseRepository, ResponseModel, auth patterns)
- `UI_SYSTEM_PROMPT` — embeds React/TypeScript conventions (Redux, Saga, Ant Design, callApi pattern, hooks)

These are injected based on the ticket's `target_repos`. A fullstack ticket gets both.

**Code output format:**
The `write_code` node instructs the LLM to output code in a parseable format:
```
===FILE: api:src/modules/auth/router.py===
<full file content>
===END_FILE===

===EDIT: api:src/api/v1/routes.py===
OLD>>>
<text to find>
<<<OLD
NEW>>>
<replacement text>
<<<NEW
===END_EDIT===
```

The node parses these blocks and calls `write_file` or `edit_file` accordingly.

---

### `graph.py`

Builds the LangGraph `StateGraph` and compiles it into a runnable.

**Two conditional edges:**
1. `after_pick_ticket` — if no ticket found, go to END; otherwise explore
2. `after_quality` — if lint passed, commit; if failed and retries left, loop back to write_code; if max retries hit, commit anyway for human review

---

### `main.py`

Interactive CLI using Rich.

| Step | What happens |
|------|-------------|
| 1 | Lists available planning files, user picks one |
| 2 | Shows the next eligible ticket with full details |
| 3 | Asks which branch to commit to |
| 4 | Confirms before starting |
| 5 | Streams through LangGraph nodes with live progress |
| 6 | Shows completion panel with branch name |

---

## Repo Routing Logic

Ticket labels determine which repo(s) the agent touches:

| Ticket labels | Target repo |
|--------------|-------------|
| `["backend"]`, `["api"]`, `["fastapi"]` | API repo only |
| `["frontend"]`, `["ui"]`, `["react"]` | UI repo only |
| `["backend", "frontend"]` or `["fullstack"]` | Both repos |
| No recognized label | Defaults to API repo |

---

## Code Generation Strategy

The agent does NOT hallucinate code patterns. Before writing any file:

1. **RAG search** — finds the 5 most similar existing code units in your repo
2. **Directory listing** — understands where modules/components live
3. **Plan first** — LLM writes a plan before writing code (you see it in the terminal)
4. **Follow conventions** — system prompt embeds your exact patterns (BaseRepository, ResponseModel, callApi, Redux-Saga)
5. **Lint gate** — code must pass ruff/eslint before being committed (with auto-fix)

---

## Full Folder Structure After Setup

```
SDLC/
├── .env
├── requirements.txt
├── requirement-agent/      ← Agent 1
├── planning-agent/         ← Agent 2
└── dev-agent/              ← Agent 3 (this)
    ├── schemas.py          ← State models
    ├── indexer.py           ← One-time codebase indexer
    ├── tools.py             ← 13 tools (tickets, code, git)
    ├── nodes.py             ← LangGraph node functions
    ├── graph.py             ← LangGraph state machine
    ├── main.py              ← CLI entrypoint
    ├── chromadb_store/      ← auto-created by indexer
    └── output/              ← dev logs
```
