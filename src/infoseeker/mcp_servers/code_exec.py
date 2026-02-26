"""code_exec.py – FastMCP server for code execution with unified workspace

Standard workflow:
1. `write_workspace_file` to create scripts
2. `execute_terminal_command` to run them
3. `read_workspace_file` / `list_workspace_files` to inspect results

All files live in: `agent_cache/task_<id>/workspace/`
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import shutil
import uuid
import datetime
import tempfile
import subprocess
import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

from fastmcp import FastMCP

# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #

DEFAULT_TIMEOUT = int(os.getenv("CODE_EXEC_TIMEOUT", "120"))  # seconds, configurable via env

DEFAULT_IMPORT_WHITELIST = [
    # Standard library
    'os', 'sys', 'json', 'csv', 'datetime', 'time', 'math', 'random', 're',
    'urllib', 'pathlib', 'collections', 'itertools', 'functools', 'operator',
    'typing', 'copy', 'pickle', 'hashlib', 'base64', 'uuid', 'tempfile',
    'shutil', 'glob', 'fnmatch', 'zipfile', 'tarfile', 'gzip', 'bz2',
    'io', 'sqlite3', 'configparser', 'argparse', 'logging', 'warnings',
    # Data science
    'numpy', 'np', 'pandas', 'pd', 'matplotlib', 'plt', 'seaborn', 'sns',
    'scipy', 'sklearn', 'plotly', 'dash', 'streamlit',
    # ML
    'torch', 'torchvision', 'torchaudio', 'transformers', 'tensorflow', 'tf',
    'keras', 'jax', 'flax', 'optax',
    # Image
    'PIL', 'Image', 'cv2', 'skimage', 'imageio',
    # Network
    'requests', 'urllib3', 'beautifulsoup4', 'bs4', 'scrapy', 'selenium',
    # File processing
    'openpyxl', 'xlrd', 'xlwt', 'xlsxwriter', 'h5py', 'netCDF4', 'pyarrow',
    # Utilities
    'tqdm', 'joblib', 'multiprocessing', 'concurrent', 'threading',
    'psutil', 'memory_profiler', 'line_profiler',
]

# --------------------------------------------------------------------------- #
#  Logger (stderr only to avoid interfering with JSONRPC on stdout)
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stderr)],
    force=True,
)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  FastMCP server
# --------------------------------------------------------------------------- #

mcp = FastMCP("code_exec")

# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #


def _extract_imports_from_code(code: str) -> Set[str]:
    """Extract all top-level imported module names from Python code."""
    imports: Set[str] = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split('.')[0])
    except SyntaxError:
        pass
    # Regex fallback for non-parseable fragments
    for pattern in [
        r'^\s*import\s+([a-zA-Z_]\w*)',
        r'^\s*from\s+([a-zA-Z_]\w*)\s+import',
    ]:
        for m in re.findall(pattern, code, re.MULTILINE):
            imports.add(m.split('.')[0])
    return imports


def _validate_imports(
    code: str, whitelist: Optional[List[str]] = None
) -> tuple[bool, List[str], List[str]]:
    """Check all imports against the whitelist. Returns (ok, allowed, forbidden)."""
    wl = set(whitelist or DEFAULT_IMPORT_WHITELIST)
    imports = _extract_imports_from_code(code)
    allowed = sorted(i for i in imports if i in wl)
    forbidden = sorted(i for i in imports if i not in wl)
    return len(forbidden) == 0, allowed, forbidden


def _truncate_text(text: str, max_tokens: int = 1000, filename: str = "") -> str:
    """Truncate non-code text for display, keeping head and tail."""
    code_exts = {
        '.py', '.js', '.ts', '.java', '.cpp', '.c', '.h', '.cs', '.go',
        '.rs', '.rb', '.sh', '.bash', '.sql', '.r', '.m', '.ipynb',
    }
    if filename and Path(filename).suffix.lower() in code_exts:
        return text  # never truncate code
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n\n... [Truncated {omitted:,} characters] ...\n\n{text[-half:]}"


# Session workspace from env var: set by CodeAgent.start() so every subprocess
# spawned per tool call shares the same workspace directory.
_SESSION_CACHE_DIR: Optional[str] = os.getenv("CODE_EXEC_SESSION_DIR")


def _get_workspace_dir(task_cache_dir: Optional[str] = None) -> str:
    """Return (and create) the workspace directory for a task."""
    if not task_cache_dir:
        task_cache_dir = _SESSION_CACHE_DIR
    if not task_cache_dir:
        task_cache_dir = tempfile.mkdtemp(prefix="code_exec_")
        logger.warning(
            "No task_cache_dir and no CODE_EXEC_SESSION_DIR — using temp dir %s. "
            "Cross-tool calls may land in different directories.",
            task_cache_dir,
        )
    workspace = Path(task_cache_dir).resolve() / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return str(workspace)


def _log_execution(operation: str, details: dict, workspace_dir: str) -> None:
    """Append a JSON line to the execution log."""
    try:
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "operation": operation,
            "workspace": workspace_dir,
            "details": details,
        }
        log_file = Path(workspace_dir).parent / "execution.log"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.error("Failed to log execution: %s", e)


def _normalize_filename(filename: str) -> str:
    """Sanitize filename — prevent directory traversal."""
    if not isinstance(filename, str):
        filename = str(filename)
    filename = filename.strip().strip('\'"').replace('\\', '/')
    filename = os.path.basename(filename)
    return filename or f"file_{uuid.uuid4().hex[:8]}.txt"


# --------------------------------------------------------------------------- #
#  Sandbox
# --------------------------------------------------------------------------- #


class _Sandbox:
    """Lightweight subprocess sandbox scoped to a workspace directory.

    All commands are executed via ``subprocess.run`` with an explicit ``cwd``
    parameter — the global working directory is never mutated, so concurrent
    sandbox instances are safe.
    """

    def __init__(
        self,
        workspace_dir: str,
        *,
        timeout: int = DEFAULT_TIMEOUT,
        verbose: bool = False,
        unsafe_mode: bool = False,
        import_whitelist: Optional[List[str]] = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.timeout = timeout
        self.verbose = verbose
        self.unsafe_mode = unsafe_mode
        self.import_whitelist = import_whitelist or DEFAULT_IMPORT_WHITELIST.copy()

    # ── Python code execution (with import validation) ─────────

    def execute_code(self, code: str, filename: str) -> str:
        """Write *code* to *filename* inside the workspace and execute it."""
        ws = Path(self.workspace_dir)
        ws.mkdir(parents=True, exist_ok=True)

        # Import validation
        validation_header = ""
        if not self.unsafe_mode:
            ok, allowed, forbidden = _validate_imports(code, self.import_whitelist)
            if not ok:
                return (
                    f"❌ IMPORT VALIDATION FAILED\n"
                    f"Forbidden imports: {', '.join(forbidden)}\n"
                )
            if allowed:
                validation_header = (
                    f"✅ IMPORTS VALIDATED: {', '.join(sorted(allowed))}\n"
                    + "=" * 50 + "\n"
                )

        code_file = ws / filename
        code_file.write_text(code, encoding="utf-8")

        result = subprocess.run(
            [sys.executable, filename],
            cwd=self.workspace_dir,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"
        if result.returncode != 0:
            output = f"Exit code: {result.returncode}\n{output}"
        return validation_header + output

    # ── Generic shell command ──────────────────────────────────

    def execute_terminal_command(self, command: str) -> str:
        """Run *command* inside the workspace via ``/bin/sh``."""
        if self.verbose:
            logger.info("Executing: %s (cwd=%s)", command, self.workspace_dir)
        _log_execution("execute_terminal_command", {"command": command}, self.workspace_dir)

        Path(self.workspace_dir).mkdir(parents=True, exist_ok=True)
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.workspace_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            output = result.stdout
            if result.stderr:
                output += f"\nSTDERR:\n{result.stderr}"
            status = (
                "✅ Command executed successfully."
                if result.returncode == 0
                else f"⚠️ Exit code: {result.returncode}."
            )
            return f"{status}\n\nOutput:\n{output}"
        except subprocess.TimeoutExpired:
            return f"❌ Command timed out after {self.timeout}s. Use a longer timeout or simplify the task."
        except Exception as e:
            return f"❌ Error executing terminal command: {e}"


# Per-workspace sandbox cache
_sandboxes: Dict[str, _Sandbox] = {}


def _get_sandbox(
    workspace_dir: str,
    timeout: int = DEFAULT_TIMEOUT,
    verbose: bool = False,
    unsafe_mode: bool = False,
) -> _Sandbox:
    """Return the sandbox for *workspace_dir*, creating one if needed."""
    if workspace_dir not in _sandboxes:
        _sandboxes[workspace_dir] = _Sandbox(
            workspace_dir=workspace_dir,
            timeout=timeout,
            verbose=verbose,
            unsafe_mode=unsafe_mode,
        )
    return _sandboxes[workspace_dir]


# --------------------------------------------------------------------------- #
#  MCP Tools
# --------------------------------------------------------------------------- #


@mcp.tool()
async def execute_terminal_command(
    command: str,
    task_cache_dir: str | None = None,
    timeout: int | None = None,
    verbose: bool = False,
) -> str:
    """Execute a shell command in the workspace directory.

    Args:
        command: The shell command to run.
        task_cache_dir: Task workspace root (optional).
        timeout: Max seconds to wait (default: CODE_EXEC_TIMEOUT env or 120).
        verbose: Enable verbose logging.
    """
    if not command:
        return "❌ Error: Command cannot be empty."
    workspace_dir = _get_workspace_dir(task_cache_dir)
    sandbox = _get_sandbox(workspace_dir, timeout=timeout or DEFAULT_TIMEOUT, verbose=verbose)
    return sandbox.execute_terminal_command(command)


@mcp.tool()
async def write_workspace_file(
    filename: str,
    content: str,
    task_cache_dir: str | None = None,
) -> str:
    """Write content to a file in the workspace directory (no execution)."""
    workspace_dir = _get_workspace_dir(task_cache_dir)
    normalized = _normalize_filename(filename)
    file_path = Path(workspace_dir) / normalized
    existed = file_path.exists()
    try:
        file_path.write_text(content, encoding="utf-8")
        _log_execution("write_workspace_file", {
            "filename": normalized, "existed": existed, "length": len(content),
        }, workspace_dir)
        action = "OVERWRITTEN" if existed else "CREATED"
        return (
            f"✅ File {action}: {normalized}\n"
            f"📁 Workspace: {workspace_dir}\n"
            f"📊 Size: {len(content)} characters"
        )
    except Exception as e:
        return f"❌ Failed to write {normalized}: {e}"


@mcp.tool()
async def read_workspace_file(
    filename: str,
    task_cache_dir: str | None = None,
) -> str:
    """Read content of a file from the workspace directory."""
    workspace_dir = _get_workspace_dir(task_cache_dir)
    file_path = Path(workspace_dir) / filename
    if not file_path.exists():
        available = [f.name for f in Path(workspace_dir).iterdir() if f.is_file()]
        return f"❌ File not found: {filename}\nAvailable files: {available}"
    if not file_path.is_file():
        return f"❌ Path is not a file: {filename}"
    try:
        content = file_path.read_text(encoding="utf-8")
        display = _truncate_text(content, max_tokens=1000, filename=filename)
        lines = [
            f"📄 File: {filename}",
            f"📊 Size: {len(content)} characters",
        ]
        if display != content:
            lines.append("⚠️ Content truncated for display (non-code file)")
        lines += ["=" * 50, display]
        return "\n".join(lines)
    except UnicodeDecodeError:
        size = file_path.stat().st_size
        return f"📄 Binary file: {filename} ({size} bytes)\n❌ Cannot display binary content"


@mcp.tool()
async def list_workspace_files(task_cache_dir: str | None = None) -> str:
    """List all files in the workspace directory."""
    workspace_dir = _get_workspace_dir(task_cache_dir)
    ws = Path(workspace_dir)
    if not ws.exists():
        return f"📂 Workspace does not exist: {workspace_dir}"
    files = []
    for item in sorted(ws.iterdir()):
        if item.is_file():
            try:
                size = item.stat().st_size
                mtime = datetime.datetime.fromtimestamp(item.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                files.append(f"📄 {item.name} ({size} bytes, {mtime})")
            except (OSError, ValueError):
                files.append(f"📄 {item.name}")
    return ("📁 workspace\n" + "\n".join(f"  {f}" for f in files)) if files else "📭 Workspace is empty"


@mcp.tool()
async def get_workspace_info(task_cache_dir: str | None = None) -> str:
    """Get summary information about the workspace."""
    workspace_dir = _get_workspace_dir(task_cache_dir)
    ws = Path(workspace_dir)
    file_types: Dict[str, Dict[str, int]] = {}
    total_size = 0
    file_count = 0
    for fp in ws.iterdir():
        if fp.is_file():
            file_count += 1
            size = fp.stat().st_size
            total_size += size
            ext = fp.suffix.lower() or "(no ext)"
            entry = file_types.setdefault(ext, {"count": 0, "size": 0})
            entry["count"] += 1
            entry["size"] += size

    lines = [
        "📊 WORKSPACE INFO",
        "=" * 40,
        f"📁 {workspace_dir}",
        f"📄 Files: {file_count}",
        f"💾 Size: {total_size:,} bytes",
        f"🔧 Sandbox: {'active' if workspace_dir in _sandboxes else 'idle'}",
    ]
    if file_types:
        lines.append("\nBy type:")
        for ext, info in sorted(file_types.items()):
            lines.append(f"  {ext:<12} {info['count']:>3} files  {info['size']:>8,} bytes")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Entrypoint
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    mcp.run(transport="stdio")