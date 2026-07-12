"""
Diagnostic: bisect what content in make_plan's payload trips the Incapsula WAF.

Runs a series of POSTs to Asimov /chat/completions with increasing payload
variants, prints status for each. Does NOT use the OpenAI SDK — raw httpx
only, so we isolate content from transport.
"""
from __future__ import annotations
import os, json, httpx
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env", override=True)

URL   = os.getenv("ASIMOV_BASE_URL").rstrip("/") + "/chat/completions"
MODEL = os.getenv("ASIMOV_MODEL", "openai/gpt-5-chat")
KEY   = os.getenv("ASIMOV_API_KEY")

HEAD = {
    "Authorization": f"Bearer {KEY}",
    "Content-Type":  "application/json",
    "User-Agent":    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
}

UI_SYSTEM_PROMPT = """You are a senior React/TypeScript developer working on the test-and-learn-v2-UI codebase.

## Codebase conventions
- React 19 + TypeScript + Redux Toolkit + Redux-Saga
- Tailwind + DaisyUI for styling
- Pages live under src/pages/, components under src/components/
- Router is react-router-dom; central route config in src/App.tsx or src/router.tsx
- Redux store in src/store/, slices under src/store/slices/
- Auth/account slice exposes { user: { name, email, role } }

## Rules
- Follow EXACT patterns from existing code — imports, styling classes, structure.
- Match existing tab styling (Tailwind + DaisyUI).
- Read user data from the existing auth/account slice, don't add API calls.
"""

TICKET_BLOCK = """I need to implement this ticket:

**T-001: Add User Info tab to the UI**
Create a new top-level navigation tab labelled 'User Info' in the UI repo. Clicking the tab should route to /user-info and render a page showing the logged-in user's basic details (name, email, role) with a short welcome paragraph. Match the existing tab styling (Tailwind + DaisyUI). Add the route to the router config. No API changes required — read user data from the existing auth/account slice in the store.

**Acceptance Criteria:**
- A new tab 'User Info' appears in the main navigation alongside existing tabs
- Clicking the tab routes to /user-info without a full page reload
- The page displays the current user's name and email
- The page includes a short welcome paragraph (e.g. 'Welcome to your profile, {name}')
- Existing tabs and routes continue to work unchanged
- Lint + type-check pass

**Labels:** frontend, ui, manual-test
**Target repos:** ui
"""

def post(label: str, messages: list[dict], max_tokens: int = 4096):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.1}
    size = len(json.dumps(body))
    try:
        r = httpx.post(URL, headers=HEAD, json=body, verify=False, timeout=60)
        ok = r.status_code == 200
        print(f"[{'OK ' if ok else 'FAIL'}] {label:<45}  size={size:>6}B  status={r.status_code}")
        if not ok:
            print(f"         snippet: {r.text[:150]!r}")
    except Exception as e:
        print(f"[ERR ] {label:<45}  size={size:>6}B  {e}")

# Try pulling real RAG + branch context from Chroma if possible
rag_ctx = ""
branch_ctx = ""
try:
    import chromadb
    chroma = chromadb.PersistentClient(path=str(Path(__file__).parent / "chromadb_store"))
    col = chroma.get_collection("repo_ui")
    res = col.query(query_texts=["User Info tab navigation route page"], n_results=5)
    docs = res.get("documents", [[]])[0]
    rag_ctx = "\n\n".join(docs)[:2000]
except Exception as e:
    print(f"(couldn't pull RAG: {e})")

try:
    import subprocess
    ui_path = os.getenv("UI_REPO_PATH")
    if ui_path:
        out = subprocess.run(
            ["git", "-C", ui_path, "log", "feature/SDLC", "--oneline", "-20"],
            capture_output=True, text=True, timeout=10,
        )
        branch_ctx = out.stdout[:800]
except Exception as e:
    print(f"(couldn't pull branch context: {e})")

print(f"\nRAG length: {len(rag_ctx)}  Branch length: {len(branch_ctx)}\n")

# ── Bisect ───────────────────────────────────────────────────────────────────
post("A. ticket only, no system",
     [{"role": "user", "content": TICKET_BLOCK}])

post("B. system + ticket only",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK}])

post("C. system + ticket + RAG",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK + "\n\n## RAG:\n" + rag_ctx}])

post("D. system + ticket + RAG + branch",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK + "\n\n## RAG:\n" + rag_ctx + "\n\n## Branch:\n" + branch_ctx}])

post("E. everything + max_tokens 4096",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK + "\n\n## RAG:\n" + rag_ctx + "\n\n## Branch:\n" + branch_ctx}],
     max_tokens=4096)

post("F. everything + max_tokens 256",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK + "\n\n## RAG:\n" + rag_ctx + "\n\n## Branch:\n" + branch_ctx}],
     max_tokens=256)

# ── Additional tests matching real make_plan payload ────────────────────────
FAKE_REPO_STRUCT = json.dumps({"ui": {"src/pages": ["Home/", "Experiments/", "Dashboard/"], "src/components": ["Navbar.tsx", "Sidebar.tsx"]}}, indent=2)[:1200]

JSX_RAG = """--- src/components/Navbar.tsx :: Navbar (component) ---
import React from 'react';
import { NavLink, Route, Routes } from 'react-router-dom';
export const Navbar = () => (
  <nav className="flex gap-4">
    <NavLink to="/experiments">Experiments</NavLink>
    <NavLink to="/dashboard">Dashboard</NavLink>
  </nav>
);

--- src/App.tsx :: App (component) ---
<Routes>
  <Route path="/experiments" element={<Experiments />} />
  <Route path="/dashboard" element={<Dashboard />} />
</Routes>
"""

post("G. with repo_structure (no JSX)",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK + "\n\n## RAG:\n" + rag_ctx + "\n\n## Repo structure:\n" + FAKE_REPO_STRUCT + "\n\n## Branch:\n" + branch_ctx}])

post("H. with JSX in RAG content",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": TICKET_BLOCK + "\n\n## RAG:\n" + JSX_RAG + "\n\n## Repo structure:\n" + FAKE_REPO_STRUCT + "\n\n## Branch:\n" + branch_ctx}])

# Sanitized version — same as H but with WAF-safe angle brackets
import re
def sanitize(text):
    text = re.sub(r'<(/?)(\w[\w\-]*)', r'‹\1\2', text)
    text = re.sub(r'(\w)>', r'\1›', text)
    return text

post("I. sanitized JSX in RAG content",
     [{"role": "system", "content": UI_SYSTEM_PROMPT},
      {"role": "user",   "content": sanitize(TICKET_BLOCK + "\n\n## RAG:\n" + JSX_RAG + "\n\n## Repo structure:\n" + FAKE_REPO_STRUCT + "\n\n## Branch:\n" + branch_ctx)}])
