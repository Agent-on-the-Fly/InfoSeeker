"""MCP Server modules for worker pools.

NOTE: Do not eagerly import worker pool modules here.
They are run as standalone MCP servers via `python -m`, and importing them
in __init__.py causes RuntimeWarning about sys.modules state.
Import them directly where needed instead.
"""

__all__ = [
    "search_worker_pool",
    "browser_worker_pool",
    # "code_worker_pool",  # Removed - not used (CodeAgent directly connects to code_exec MCP)
    "code_exec",  # Code execution MCP server (used by CodeAgent)
    "filesystem_tools",
    "manager_hub_parallel",
]
