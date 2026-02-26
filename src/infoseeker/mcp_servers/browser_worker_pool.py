"""Browser worker pool using BrowserAgent (LangChain + playwright-mcp).

This version uses only BrowserAgent for browser automation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List

from fastmcp import FastMCP
from langchain_core.language_models import BaseChatModel

from ..agents.browser_agent import BrowserAgent
from ..config.pools import get_pool_size
from ..infoseeker_config import ModelClientConfigs

logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# Constants and shared state
# -------------------------------------------------------------

MAX_POOL_SIZE = get_pool_size("browser")
MCP_SERVER_NAME = "BrowserWorkerPool"
EXECUTE_SUBTASKS_DESCRIPTION = f"""
Execute browsing subtasks in parallel across BrowserAgent pool.

Args:
    subtasks: List of browsing task strings. Must contain at least 1 task, and at most {MAX_POOL_SIZE} tasks.

Returns:
    {{"results": [...], "failed": [...], "subtasks_count": N, "agents_used": N}}
"""

# ─────────────────────────────────────────────────────────────
# Consent dialog auto-dismiss preamble
# ─────────────────────────────────────────────────────────────
# Each subtask gets this prefix injected automatically.
# Workers get a fresh Playwright session per subtask dispatch,
# so Google consent dialogs reappear every time. This preamble
# ensures workers handle it BEFORE attempting any search.
# ─────────────────────────────────────────────────────────────

CONSENT_DISMISS_PREAMBLE = """\
PRE-STEP (do before your actual task):
1. Use `browser_navigate` to go to `https://www.google.com`
2. Use `browser_snapshot` to see the page
3. If a consent/cookie dialog is visible, use `browser_click` on the "Accept all" or "I agree" or "同意" button
4. Then proceed with the task below

TASK: """

_mcp = FastMCP(MCP_SERVER_NAME)

_worker_pool: List["_BrowserAgentWrapper"] = []
_pool_lock = asyncio.Lock()
_initialized = False
_cached_init: "_InitSnapshot | None" = None


# -------------------------------------------------------------
# Data holders
# -------------------------------------------------------------

@dataclass
class _InitSnapshot:
    """Captured inputs so we can lazily reinitialize the pool if needed."""

    config: Any
    langchain_model: BaseChatModel
    max_workers: int = 1
    agent_options: Dict[str, Any] | None = None


# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------


def _normalize_agent_config(raw: Any) -> Dict[str, Any]:
    """Return a plain dict regardless of whether config came from dict or model."""
    if isinstance(raw, dict):
        return dict(raw)
    for attr in ("browser_agent_config", "agent_config"):
        if hasattr(raw, attr):
            value = getattr(raw, attr)
            if isinstance(value, dict):
                return dict(value)
    return {}


def _extract_agent_options(config: Any) -> tuple[int, Dict[str, Any]]:
    """Split config into (max_workers, remaining agent kwargs)."""
    options = _normalize_agent_config(config)
    max_workers = int(options.pop("max_pool_size", MAX_POOL_SIZE)) or MAX_POOL_SIZE
    return max_workers, options


def _capture_init_snapshot(
    config: Any,
    langchain_model: BaseChatModel,
) -> _InitSnapshot:
    """Freeze init inputs so lazy re-init can reuse identical settings."""
    max_workers, options = _extract_agent_options(config)
    return _InitSnapshot(
        config=config,
        langchain_model=langchain_model,
        max_workers=max_workers,
        agent_options=options,
    )


def _inject_consent_preamble(subtask: str) -> str:
    """Prepend consent-dismiss instructions to a subtask.

    This ensures every worker handles Google consent dialogs
    before attempting their actual browsing task, regardless
    of whether the Playwright session is fresh or reused.
    """
    return CONSENT_DISMISS_PREAMBLE + subtask


class _BrowserAgentWrapper:
    """Wrapper for BrowserAgent to manage pool lifecycle."""

    def __init__(self, agent: BrowserAgent, agent_id: str):
        self.agent = agent
        self.agent_id = agent_id
        self.is_busy = False

    async def execute(self, query: str) -> Dict[str, Any]:
        """Execute BrowserAgent task."""
        result = await self.agent.run(query)
        # Extract content from LangChain result
        if isinstance(result, dict) and 'messages' in result:
            messages = result['messages']
            if messages:
                last_message = messages[-1]
                content = getattr(last_message, 'content', None)
                if not content and isinstance(last_message, dict):
                    content = last_message.get('content')
                return {"content": content or str(result)}
        return {"content": str(result)}


def _create_worker(
    index: int,
    langchain_model: BaseChatModel,
) -> _BrowserAgentWrapper:
    """Create a BrowserAgent worker."""
    agent = BrowserAgent(
        name=f"browser_agent_{index}",
        model=langchain_model,
    )
    return _BrowserAgentWrapper(agent, f"browser_agent_{index}")


# -------------------------------------------------------------
# Initialization
# -------------------------------------------------------------


async def initialize_pool(
    config: Any,
    langchain_model: BaseChatModel,
) -> None:
    """Create BrowserAgent workers."""
    global _initialized, _worker_pool, _cached_init

    if _initialized:
        return

    snapshot = _capture_init_snapshot(config, langchain_model)

    _worker_pool = [
        _create_worker(i, snapshot.langchain_model)
        for i in range(snapshot.max_workers)
    ]

    # Start BrowserAgent instances in parallel for faster initialization
    start_tasks = [wrapper.agent.start() for wrapper in _worker_pool]
    await asyncio.gather(*start_tasks)

    _cached_init = snapshot
    _initialized = True


async def _ensure_initialized() -> None:
    """Ensure the pool is initialized with a default LangChain model."""
    global _cached_init

    if _initialized:
        return

    if _cached_init is None:
        # Try to create LangChain model from environment variable
        langchain_model = None
        try:
            import json
            model_config_str = os.getenv('BROWSER_MODEL_CONFIG')
            if model_config_str:
                from ..backend.host_agent_factory import create_langchain_model
                model_config = json.loads(model_config_str)
                langchain_model = create_langchain_model(model_config)
                print(f"[BrowserWorkerPool] Using BrowserAgent with LangChain model from env", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"[BrowserWorkerPool] Could not create LangChain model from env: {e}", file=sys.stderr, flush=True)

        # If still no LangChain model, try default config
        if langchain_model is None:
            try:
                from ..backend.host_agent_factory import create_langchain_model
                model_config = ModelClientConfigs.get_default_client_config()
                langchain_model = create_langchain_model(model_config)
                print(f"[BrowserWorkerPool] Using BrowserAgent with default LangChain model", file=sys.stderr, flush=True)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to create LangChain model for BrowserAgent. "
                    f"Ensure OPENAI_API_KEY or ANTHROPIC_API_KEY is set. Error: {e}"
                )

        _cached_init = _capture_init_snapshot({}, langchain_model)

    await initialize_pool(
        config=_cached_init.config,
        langchain_model=_cached_init.langchain_model,
    )


# -------------------------------------------------------------
# Tool implementation
# -------------------------------------------------------------


@_mcp.tool(description=EXECUTE_SUBTASKS_DESCRIPTION)
async def execute_subtasks(subtasks: List[str]) -> Dict[str, Any]:
    """Execute browsing subtasks across the BrowserAgent pool."""
    if not subtasks:
        raise ValueError("Must provide at least 1 subtask")

    await _ensure_initialized()

    max_pool_size = min(len(_worker_pool), MAX_POOL_SIZE)
    if len(subtasks) > max_pool_size:
        raise ValueError(
            f"Too many subtasks ({len(subtasks)}) for pool size ({max_pool_size})"
        )

    # ── Auto-inject consent dismiss preamble ──
    # Each worker gets a fresh Playwright session, so Google consent
    # dialogs reappear. Prepend dismiss instructions to every subtask.
    subtasks_with_preamble = [_inject_consent_preamble(st) for st in subtasks]

    # Print to stderr for visibility (similar to search_worker_pool)
    print(f"\n{'=' * 80}", file=sys.stderr)
    print(f"[BrowserWorkerPool] execute_subtasks called with {len(subtasks)} subtask(s)", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)
    for i in range(len(subtasks)):
        print(f"  Subtask {i+1}: {subtasks[i]}", file=sys.stderr)
        logger.info(f"Subtask {i}: {subtasks[i]}")
    print(file=sys.stderr)

    async with _pool_lock:
        available = [w for w in _worker_pool if not w.is_busy][: len(subtasks)]
        if len(available) < len(subtasks):
            raise RuntimeError(
                f"Not enough agents. Requested: {len(subtasks)}, Available: {len(available)}"
            )
        for wrapper in available:
            wrapper.is_busy = True

    try:
        async def run_worker(wrapper: _BrowserAgentWrapper, subtask: str, original_subtask: str, idx: int) -> Dict[str, Any]:
            start_time = time.time()
            st_preview = original_subtask[:80] + "..." if len(original_subtask) > 80 else original_subtask
            logger.info(f"[BrowserWorkerPool] {wrapper.agent_id} starting: {st_preview}")
            try:
                result = await wrapper.execute(subtask)
                content = result.get("content", str(result))
                elapsed = time.time() - start_time
                result_preview = content[:150] + "..." if len(content) > 150 else content
                logger.info(f"[BrowserWorkerPool] {wrapper.agent_id} completed in {elapsed:.1f}s: {result_preview}")
                return {
                    "subtask_index": idx,
                    "subtask": original_subtask,  # Return original (without preamble) for cleaner output
                    "result": content,
                    "agent_id": wrapper.agent_id,
                    "time_taken_seconds": round(elapsed, 2),
                }
            except Exception as e:
                elapsed = time.time() - start_time
                logger.warning(f"[BrowserWorkerPool] {wrapper.agent_id} failed in {elapsed:.1f}s: {e}")
                return {
                    "subtask_index": idx,
                    "subtask": original_subtask,
                    "error": str(e),
                    "agent_id": wrapper.agent_id,
                    "time_taken_seconds": round(elapsed, 2),
                }

        tasks = [
            run_worker(w, injected, original, idx)
            for idx, (w, injected, original) in enumerate(zip(available, subtasks_with_preamble, subtasks))
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successful: List[Dict[str, Any]] = []
        failed: List[Dict[str, Any]] = []
        for result in results:
            if isinstance(result, Exception):
                failed.append({"error": str(result)})
            elif isinstance(result, dict) and "error" in result:
                failed.append(result)
            else:
                successful.append(result)

        # Print results summary to stderr
        print(f"\n{'=' * 80}", file=sys.stderr)
        print(f"[BrowserWorkerPool] All subtasks completed", file=sys.stderr)
        print(f"{'=' * 80}", file=sys.stderr)
        print(f"  Successful: {len(successful)}/{len(subtasks)}", file=sys.stderr)
        print(f"  Failed: {len(failed)}/{len(subtasks)}", file=sys.stderr)
        print(f"  Agents used: {len(available)}", file=sys.stderr)

        # Print each successful result
        for result in successful:
            idx = result.get('subtask_index', '?')
            agent_id = result.get('agent_id', 'unknown')
            time_taken = result.get('time_taken_seconds', 0)
            result_text = result.get('result', '')
            result_preview = result_text[:200] + "..." if len(result_text) > 200 else result_text

            print(f"\n  Result {idx+1} (Agent {agent_id}, {time_taken}s):", file=sys.stderr)
            print(f"    {result_preview}", file=sys.stderr)

        # Print failed results
        for i, fail in enumerate(failed):
            print(f"\n  Failed {i+1}:", file=sys.stderr)
            print(f"    Error: {fail.get('error', 'Unknown error')}", file=sys.stderr)

        print(f"\n{'=' * 80}\n", file=sys.stderr)

        logger.info(f"[BrowserWorkerPool] Completed: {len(successful)} successful, {len(failed)} failed")

        return {
            "results": successful,
            "failed": failed,
            "subtasks_count": len(subtasks),
            "agents_used": len(available),
            "pool_size": max_pool_size,
        }
    finally:
        async with _pool_lock:
            for wrapper in available:
                wrapper.is_busy = False


# -------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------

if __name__ == "__main__":
    _mcp.run()