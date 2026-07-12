"""
Codebase Indexer — parses Python/TypeScript repos with Tree-sitter,
extracts functions/classes/components, and stores embeddings in ChromaDB.

Run once per repo:
    python indexer.py --repo api --path C:/path/to/api-repo
    python indexer.py --repo ui  --path C:/path/to/ui-repo

Re-run to refresh the index after code changes.
"""

import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress

import chromadb
from chromadb.config import Settings as ChromaSettings

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

console = Console()

# ChromaDB persistent store — lives inside dev-agent/
CHROMA_DIR = Path(__file__).parent / "chromadb_store"
try:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
except OSError as e:
    raise RuntimeError(f"Could not create ChromaDB directory {CHROMA_DIR}: {e}")


# ── Tree-sitter setup ─────────────────────────────────────────────────────────

def _get_python_parser():
    import tree_sitter_python as tspython
    from tree_sitter import Language, Parser
    PY_LANG = Language(tspython.language())
    parser = Parser(PY_LANG)
    return parser, PY_LANG


def _get_ts_parser():
    import tree_sitter_typescript as tstypescript
    from tree_sitter import Language, Parser
    TS_LANG = Language(tstypescript.language_typescript())
    parser = Parser(TS_LANG)
    return parser, TS_LANG


def _get_tsx_parser():
    import tree_sitter_typescript as tstypescript
    from tree_sitter import Language, Parser
    TSX_LANG = Language(tstypescript.language_tsx())
    parser = Parser(TSX_LANG)
    return parser, TSX_LANG


# ── Extractors ─────────────────────────────────────────────────────────────────

def extract_python_units(filepath: Path, parser) -> list[dict]:
    """Extract functions and classes from a Python file using Tree-sitter."""
    source = filepath.read_bytes()
    tree = parser.parse(source)
    units = []

    for node in tree.root_node.children:
        if node.type in ("function_definition", "class_definition"):
            name_node = node.child_by_field_name("name")
            name = name_node.text.decode() if name_node else "unknown"
            code = node.text.decode()
            unit_type = "function" if node.type == "function_definition" else "class"

            # Extract signature (first line for functions, class line for classes)
            first_line = code.split("\n")[0].strip()

            units.append({
                "name":      name,
                "type":      unit_type,
                "code":      code,
                "signature": first_line,
                "start_line": node.start_point[0] + 1,
                "end_line":   node.end_point[0] + 1,
            })

        # Also extract decorated functions/classes (e.g. @router.post)
        if node.type == "decorated_definition":
            inner = None
            for child in node.children:
                if child.type in ("function_definition", "class_definition"):
                    inner = child
                    break
            if inner:
                name_node = inner.child_by_field_name("name")
                name = name_node.text.decode() if name_node else "unknown"
                code = node.text.decode()  # include decorator
                unit_type = "function" if inner.type == "function_definition" else "class"
                first_line = code.split("\n")[0].strip()

                units.append({
                    "name":      name,
                    "type":      unit_type,
                    "code":      code,
                    "signature": first_line,
                    "start_line": node.start_point[0] + 1,
                    "end_line":   node.end_point[0] + 1,
                })

    return units


def extract_ts_units(filepath: Path, parser) -> list[dict]:
    """Extract functions, classes, and exported components from a TS/TSX file."""
    source = filepath.read_bytes()
    tree = parser.parse(source)
    units = []

    EXTRACT_TYPES = {
        "function_declaration", "class_declaration",
        "export_statement", "lexical_declaration",
    }

    for node in tree.root_node.children:
        if node.type not in EXTRACT_TYPES:
            continue

        code = node.text.decode()
        first_line = code.split("\n")[0].strip()

        # Try to extract a name
        name = "default_export"
        name_node = node.child_by_field_name("name")
        if name_node:
            name = name_node.text.decode()
        else:
            # For export statements, dig into the declaration
            for child in node.children:
                cn = child.child_by_field_name("name")
                if cn:
                    name = cn.text.decode()
                    break

        if node.type == "class_declaration":
            unit_type = "class"
        elif "function" in node.type:
            unit_type = "function"
        else:
            # Heuristic: if it contains JSX or returns JSX, it's a component
            if "tsx" in str(filepath).lower() or "<" in code[:500]:
                unit_type = "component"
            else:
                unit_type = "function"

        units.append({
            "name":       name,
            "type":       unit_type,
            "code":       code,
            "signature":  first_line,
            "start_line": node.start_point[0] + 1,
            "end_line":   node.end_point[0] + 1,
        })

    return units


# ── Indexing ───────────────────────────────────────────────────────────────────

SKIP_DIRS = {
    "node_modules", "__pycache__", ".git", ".venv", "venv", "env",
    "build", "dist", ".next", "migrations", "devops", ".github",
    "docs", "custom-docs", "public",
}

SKIP_FILES = {"package-lock.json", "yarn.lock", "alembic.ini"}


def collect_files(repo_path: Path, extensions: set[str]) -> list[Path]:
    """Walk repo and collect source files, skipping non-essential dirs."""
    files = []
    for p in repo_path.rglob("*"):
        if any(skip in p.parts for skip in SKIP_DIRS):
            continue
        if p.name in SKIP_FILES:
            continue
        if p.suffix in extensions and p.is_file():
            files.append(p)
    return files


def index_repo(repo_name: str, repo_path: str):
    """Parse a repo, extract code units, store in ChromaDB."""
    repo_path = Path(repo_path)
    if not repo_path.exists():
        console.print(f"[red]Path does not exist:[/red] {repo_path}")
        return

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection for this repo (fresh index)
    collection_name = f"repo_{repo_name}"
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if repo_name == "api":
        parser, _ = _get_python_parser()
        files = collect_files(repo_path, {".py"})
        extractor = lambda f: extract_python_units(f, parser)
    else:
        ts_parser, _ = _get_ts_parser()
        tsx_parser, _ = _get_tsx_parser()
        files = collect_files(repo_path, {".ts", ".tsx", ".js", ".jsx"})
        def extractor(f):
            if f.suffix in (".tsx", ".jsx"):
                return extract_ts_units(f, tsx_parser)
            return extract_ts_units(f, ts_parser)

    console.print(f"[cyan]Indexing {repo_name}:[/cyan] {len(files)} files in {repo_path}")

    total_units = 0
    ids, documents, metadatas = [], [], []

    with Progress() as progress:
        task = progress.add_task(f"Parsing {repo_name}...", total=len(files))
        for filepath in files:
            rel_path = str(filepath.relative_to(repo_path)).replace("\\", "/")
            try:
                units = extractor(filepath)
            except Exception:
                progress.advance(task)
                continue

            for unit in units:
                uid = f"{repo_name}:{rel_path}::{unit['name']}:{unit['start_line']}"

                # Truncate very large units to 4000 chars for embedding
                code = unit["code"][:4000]

                ids.append(uid)
                documents.append(code)
                metadatas.append({
                    "repo":       repo_name,
                    "file":       rel_path,
                    "type":       unit["type"],
                    "name":       unit["name"],
                    "signature":  unit["signature"][:200],
                    "start_line": unit["start_line"],
                    "end_line":   unit["end_line"],
                })
                total_units += 1

            progress.advance(task)

    # Batch insert (ChromaDB handles embedding internally with its default model)
    if ids:
        BATCH = 500
        for i in range(0, len(ids), BATCH):
            collection.add(
                ids=ids[i:i+BATCH],
                documents=documents[i:i+BATCH],
                metadatas=metadatas[i:i+BATCH],
            )

    console.print(f"[green]Done![/green] Indexed {total_units} code units from {len(files)} files.")
    console.print(f"  Collection: {collection_name} ({collection.count()} entries)")
    console.print(f"  Stored at:  {CHROMA_DIR}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index a codebase for the Dev Agent RAG pipeline.")
    parser.add_argument("--repo", required=True, choices=["api", "ui"], help="Which repo to index.")
    parser.add_argument(
        "--path",
        required=False,
        help="Absolute path to the repo root. Falls back to API_REPO_PATH / UI_REPO_PATH from .env.",
    )
    args = parser.parse_args()

    # Fall back to env if --path wasn't passed. The paths already live in .env
    # (API_REPO_PATH, UI_REPO_PATH) for the rest of the agent, so re-typing
    # them on every index run is just friction.
    path = args.path or os.environ.get(f"{args.repo.upper()}_REPO_PATH")
    if not path:
        parser.error(
            f"--path not given and {args.repo.upper()}_REPO_PATH is not set in .env"
        )
    index_repo(args.repo, path)
