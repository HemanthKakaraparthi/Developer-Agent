"""
Filesystem + Git MCP integration for the Dev Agent.

Servers loaded (both optional — gracefully degrade if unavailable):

  Filesystem MCP   → @modelcontextprotocol/server-filesystem (Node/npx)
                     Scoped to API_REPO_PATH and UI_REPO_PATH so the agent
                     cannot read/write outside the project repos.

  Git MCP          → mcp-server-git (Python, run via uvx)
                     One instance per repo (api/ui) so the agent can diff,
                     log, blame, and branch via structured tool calls
                     instead of shelling out to `git`.

Environment variables consumed (all optional):
  API_REPO_PATH           — path to backend repo
  UI_REPO_PATH            — path to frontend repo
  DEV_AGENT_MCP_DISABLED  — set to "1" to skip MCP loading entirely

Each loader returns `(tools, status_message)`. `tools` is a list of
LangChain Tool objects (empty on failure). `status_message` is a short
human-readable string for the startup banner.

The Dev Agent currently uses imperative LangGraph nodes that call local
helpers directly, so MCP tools are appended to the `TOOLS` registry for
use by any LLM-driven node (write_code, review_code) and for ad-hoc
debugging via the REPL. They do not replace the existing subprocess-based
git / filesystem helpers — those remain the source of truth.
"""

from __future__ import annotations

import os
import asyncio
from pathlib import Path
from typing import List, Tuple


def _mcp_disabled() -> bool:
    return os.getenv("DEV_AGENT_MCP_DISABLED", "").strip() == "1"


def _valid_repo_paths() -> List[str]:
    paths = []
    for env_var in ("API_REPO_PATH", "UI_REPO_PATH"):
        p = os.getenv(env_var, "").strip()
        if p and Path(p).is_dir():
            paths.append(str(Path(p).resolve()))
    return paths


# ── Filesystem MCP ────────────────────────────────────────────────────────────

def load_filesystem_tools() -> Tuple[list, str]:
    """
    Load the filesystem MCP server scoped to API + UI repo paths.

    The official server accepts one or more allowed directories as positional
    args. Any read/write attempt outside those dirs is rejected by the server.
    """
    if _mcp_disabled():
        return [], "FS MCP: disabled via DEV_AGENT_MCP_DISABLED=1"

    roots = _valid_repo_paths()
    if not roots:
        return [], (
            "FS MCP: not configured — set API_REPO_PATH and/or UI_REPO_PATH "
            "in .env to valid directories to enable"
        )

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError:
        return [], (
            "FS MCP: langchain-mcp-adapters not installed — "
            "run `pip install langchain-mcp-adapters` to enable"
        )

    server_cfg = {
        "filesystem": {
            "command":   "npx",
            "args":      ["-y", "@modelcontextprotocol/server-filesystem", *roots],
            "transport": "stdio",
        }
    }

    async def _load():
        client = MultiServerMCPClient(server_cfg)
        return await client.get_tools()

    try:
        tools = asyncio.run(_load())
    except Exception as e:
        return [], f"FS MCP: failed to start ({e.__class__.__name__}: {e})"

    # Namespace tool names so they don't collide with local write_file / read_repo_file
    for t in tools:
        if not t.name.startswith("fs_"):
            t.name = f"fs_{t.name}"

    return tools, f"FS MCP connected: {len(tools)} tools, roots={len(roots)}"


# ── Git MCP ───────────────────────────────────────────────────────────────────

def load_git_tools() -> Tuple[list, str]:
    """
    Load the git MCP server — one instance per configured repo so the agent
    can operate on either backend or frontend with the right working tree.
    """
    if _mcp_disabled():
        return [], "Git MCP: disabled via DEV_AGENT_MCP_DISABLED=1"

    repos: list[tuple[str, str]] = []
    api = os.getenv("API_REPO_PATH", "").strip()
    ui  = os.getenv("UI_REPO_PATH",  "").strip()
    if api and Path(api).is_dir():
        repos.append(("git_api", str(Path(api).resolve())))
    if ui and Path(ui).is_dir():
        repos.append(("git_ui",  str(Path(ui).resolve())))

    if not repos:
        return [], (
            "Git MCP: not configured — set API_REPO_PATH and/or UI_REPO_PATH "
            "in .env to enable"
        )

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError:
        return [], (
            "Git MCP: langchain-mcp-adapters not installed — "
            "run `pip install langchain-mcp-adapters` to enable"
        )

    # `uvx mcp-server-git` is the official Python server. It takes one
    # --repository argument per instance.
    server_cfg = {
        name: {
            "command":   "uvx",
            "args":      ["mcp-server-git", "--repository", path],
            "transport": "stdio",
        }
        for name, path in repos
    }

    async def _load():
        client = MultiServerMCPClient(server_cfg)
        return await client.get_tools()

    try:
        tools = asyncio.run(_load())
    except Exception as e:
        return [], f"Git MCP: failed to start ({e.__class__.__name__}: {e})"

    # Namespace to avoid colliding with local git_commit / git_diff / etc.
    for t in tools:
        if not t.name.startswith("mcp_git_"):
            t.name = f"mcp_git_{t.name}"

    return tools, f"Git MCP connected: {len(tools)} tools across {len(repos)} repo(s)"


# ── Aggregate ─────────────────────────────────────────────────────────────────

def load_all_mcp_tools() -> Tuple[list, list[str]]:
    """
    Load filesystem + git MCP tools together.

    Returns:
        (tools, status_lines)
        tools         — combined list (possibly empty)
        status_lines  — one status string per server for the banner
    """
    fs_tools,  fs_status  = load_filesystem_tools()
    git_tools, git_status = load_git_tools()
    return fs_tools + git_tools, [fs_status, git_status]
