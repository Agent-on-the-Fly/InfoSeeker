"""ManagerHub Parallel - FastMCP server with unified parallel execution interface"""

import asyncio
import logging
import os
import traceback
from datetime import datetime
from typing import Dict, Any, List
from fastmcp import FastMCP

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import Manager LLM Agents (all now use LangChain)
from ..managers.search_manager_agent import SearchManagerAgent
from ..managers.browser_manager_agent import BrowserManagerAgent
from ..agents.code_agent import CodeAgent
from ..agents.filesystem_agent import FilesystemAgent

# Import agent classes to access DEFAULT_DESCRIPTION
from ..agents.search_agent import SearchAgent
from ..agents.browser_agent import BrowserAgent

# Create FastMCP instance
mcp = FastMCP("ManagerHubParallel")


def _serialize_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Serialize LangChain messages for JSON storage."""
    result = {}
    for node_name, node_data in chunk.items():
        messages = []
        for msg in node_data.get('messages', []):
            msg_dict = {
                "type": type(msg).__name__,
                "content": getattr(msg, 'content', None),
            }
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                msg_dict["tool_calls"] = msg.tool_calls
            if hasattr(msg, 'name'):
                msg_dict["name"] = msg.name
            messages.append(msg_dict)
        result[node_name] = {"messages": messages}
    return result


# ──────────────────────────────────────────────────────────────
# Tool description for execute_parallel
# ──────────────────────────────────────────────────────────────
# 设计原则（方案 A — 按可达性分工）：
#   1. search_manager 是默认首选 — 能用 API 解决的不开浏览器
#   2. browser_manager 仅在明确需要浏览器时使用
#   3. 路由规则用决策树而非能力列表，让 HostAgent 快速判断
#   4. 并行/串行规则前置，避免依赖冲突
# ──────────────────────────────────────────────────────────────

EXECUTE_PARALLEL_DESCRIPTION = f"""Delegate sub-tasks to specialist manager agents.

## Parallel vs Sequential

- **Parallel**: Only when tasks are fully independent (e.g., "search X" AND "calculate Y").
- **Sequential**: If browser_manager needs URLs from search_manager, call search_manager ALONE first, wait for results, then call browser_manager in the NEXT turn.
- **Candidate verification**: If 2+ candidates found, verify ALL in parallel in the same turn.

## Manager Routing — search vs browser

**DEFAULT to search_manager.** It handles ~80% of information tasks via API (fast, parallel, cheap).
Use browser_manager ONLY when one of these is true:
1. **JS rendering required** — SPA, React/Vue apps, dynamically loaded content
2. **Authentication required** — login forms, OAuth, session-gated pages
3. **UI interaction required** — fill forms, click buttons, multi-step workflows, dashboards
4. **Visual inspection required** — need to "see" images, charts, colors, layout (search can find URLs but cannot see images)
5. **search_manager failed** — returned 403, empty content, or "JS required"

If unsure → try search_manager first. Escalate to browser_manager only if search fails or task clearly needs browser.

## Manager Reference

- **search_manager**: {SearchAgent.DEFAULT_DESCRIPTION}
  Use for: broad research, finding URLs, text extraction, crawling/scraping pages.
  Cannot: see images, interact with pages, handle JS-rendered content.
  Instructions: describe what information to find. If a direct query fails, search for clues/context first, then refine.
  If search finds the right entity but lacks a specific attribute → return the entity details for follow-up, not "Not Found".

- **browser_manager**: {BrowserAgent.DEFAULT_DESCRIPTION}
  Use for: JS-rendered pages, login/auth flows, form filling, visual tasks, search_manager failures.
  Cannot: play video (use filesystem_manager), play audio.
  Instructions format:
  "## Goal
  [Specific question or action]
  ## Resources
  1) [URL] - [why useful]
  2) [URL] - [why useful]"

- **code_manager**: {CodeAgent.DEFAULT_DESCRIPTION}
  Use for: calculations, data processing, simulations, code execution. Must execute code and return computed results.
  Do NOT use for: text formatting, markdown tables, reports. Host handles all formatting.

- **filesystem_manager**: {FilesystemAgent.DEFAULT_DESCRIPTION}
  Use for: image/video analysis (ask_question_about_image, process_video), local file I/O, PDF/Excel reading.
  File handoff: if search_manager fails to read a file URL (.pdf, .xls, .csv) → call filesystem_manager to download and extract.

Provide a clear, self-contained natural language instruction for each manager.
"""


# Global Manager LLM Agent instances (all LangChain-based)
manager_agents: Dict[str, Any] = {}
_initialized = False
_initialization_lock = asyncio.Lock()


async def initialize_all_managers():
    """Lazy initialization of all managers when running as subprocess."""
    global _initialized

    # Use lock to prevent concurrent initialization
    async with _initialization_lock:
        if _initialized:
            return

        # Skip lazy initialization if managers were already registered by initialize_managers()
        # This prevents duplicate manager creation when running in embedded mode
        if manager_agents:
            logger.info("[ManagerHub] Using pre-registered managers from main process")
            _initialized = True
            return

        logger.info("[ManagerHub] Pre-initializing managers for faster response...")

        # Create LangChain model from environment
        from langchain_openai import ChatOpenAI

        # Support base_url from environment (for custom API endpoints)
        model_kwargs = {
            "model": os.getenv('OPENAI_MODEL', 'gpt-5-mini'),
            "api_key": os.getenv('OPENAI_API_KEY'),
        }
        base_url = os.getenv('OPENAI_BASE_URL')
        if base_url:
            model_kwargs["base_url"] = base_url

        model = ChatOpenAI(**model_kwargs)

        # Initialize managers in parallel for faster startup
        async def init_search():
            try:
                search_mgr = SearchManagerAgent(name="search_manager", model=model)
                await search_mgr.start()
                manager_agents['search'] = search_mgr
                logger.info("[ManagerHub] SearchManagerAgent initialized")
            except Exception as e:
                logger.warning(f"[ManagerHub] Failed to initialize SearchManagerAgent: {e}")

        async def init_browser():
            try:
                browser_mgr = BrowserManagerAgent(name="browser_manager", model=model)
                await browser_mgr.start()
                manager_agents['browser'] = browser_mgr
                logger.info("[ManagerHub] BrowserManagerAgent initialized")
            except Exception as e:
                logger.warning(f"[ManagerHub] Failed to initialize BrowserManagerAgent: {e}")

        async def init_code():
            try:
                code_agt = CodeAgent(name="code_agent", model=model)
                await code_agt.start()
                manager_agents['code'] = code_agt
                logger.info("[ManagerHub] CodeAgent initialized")
            except Exception as e:
                logger.warning(f"[ManagerHub] Failed to initialize CodeAgent: {e}")

        async def init_filesystem():
            try:
                filesystem_agt = FilesystemAgent(name="filesystem_agent", model=model)
                await filesystem_agt.start()
                manager_agents['filesystem'] = filesystem_agt
                logger.info("[ManagerHub] FilesystemAgent initialized")
            except Exception as e:
                logger.warning(f"[ManagerHub] Failed to initialize FilesystemAgent: {e}")

        await asyncio.gather(
            init_search(), init_browser(), init_code(), init_filesystem(),
            return_exceptions=True,
        )

        _initialized = True
        logger.info("[ManagerHub] Manager initialization complete")


async def initialize_managers(
    search_agent: SearchManagerAgent | None = None,
    browser_agent: BrowserManagerAgent | None = None,
    code_agent: CodeAgent | None = None,
    filesystem_agent: FilesystemAgent | None = None,
):
    """
    Initialize Manager LLM Agent references.

    All parameters are optional to support configurations where certain agents
    are disabled (e.g., code and filesystem agents when run_without_docker=True).
    """
    global manager_agents
    if search_agent:
        manager_agents['search'] = search_agent
    if browser_agent:
        manager_agents['browser'] = browser_agent
    if code_agent:
        manager_agents['code'] = code_agent
    if filesystem_agent:
        manager_agents['filesystem'] = filesystem_agent


@mcp.tool(description=EXECUTE_PARALLEL_DESCRIPTION)
async def execute_parallel(
    search_manager: str | None = None,
    browser_manager: str | None = None,
    code_manager: str | None = None,
    filesystem_manager: str | None = None,
    sequentialthinking: str | None = None,  # Ignored parameter (agent may pass this)
) -> dict:
    """Internal implementation."""
    # Lazy initialization on first use (for subprocess mode)
    _ensure_initialization_started()

    # Wait for initialization to complete if it's still running
    if not _initialized and _initialization_task:
        await _initialization_task
    elif not _initialized:
        await initialize_all_managers()

    # Log which managers are being called
    active_managers = []
    if search_manager:
        active_managers.append("search")
    if browser_manager:
        active_managers.append("browser")
    if code_manager:
        active_managers.append("code")
    if filesystem_manager:
        active_managers.append("filesystem")
    logger.info(f"[ManagerHub] execute_parallel called with managers: {active_managers}")

    # Log instructions sent to each manager
    for label, instruction in [
        ("SearchManager", search_manager),
        ("BrowserManager", browser_manager),
        ("CodeManager", code_manager),
        ("FilesystemManager", filesystem_manager),
    ]:
        if instruction:
            preview = instruction[:200] + "..." if len(instruction) > 200 else instruction
            logger.info(f"[ManagerHub] → {label}: {preview}")

    async def call_agent(agent_key: str, query: str) -> Dict[str, Any]:
        """Helper to call Manager LLM Agent with streaming to capture trajectory."""
        if agent_key not in manager_agents:
            raise RuntimeError(f"{agent_key} agent not initialized")

        agent = manager_agents[agent_key]

        # Collect streaming events for trajectory
        events: List[Dict[str, Any]] = []
        final_output = None

        async for chunk in agent.stream(query):
            events.append({
                "timestamp": datetime.now().isoformat(),
                "chunk": _serialize_chunk(chunk)
            })
            # Extract final output from last agent message
            if 'agent' in chunk:
                for msg in chunk['agent'].get('messages', []):
                    if hasattr(msg, 'content') and msg.content:
                        # Only set final_output if this message doesn't have tool calls
                        if not (hasattr(msg, 'tool_calls') and msg.tool_calls):
                            final_output = msg.content

        return {
            "output": final_output or "",
            "trajectory": events
        }

    # Build task dictionary
    tasks = {}
    if search_manager:
        tasks['search_manager'] = call_agent('search', search_manager)
    if browser_manager:
        tasks['browser_manager'] = call_agent('browser', browser_manager)
    if code_manager:
        tasks['code_manager'] = call_agent('code', code_manager)
    if filesystem_manager:
        tasks['filesystem_manager'] = call_agent('filesystem', filesystem_manager)

    if not tasks:
        return {}

    # Execute all tasks in parallel
    task_names = list(tasks.keys())
    task_coroutines = list(tasks.values())
    task_results = await asyncio.gather(*task_coroutines, return_exceptions=True)

    # Map results back to manager names
    results = {}
    for name, result in zip(task_names, task_results):
        if isinstance(result, Exception):
            results[name] = {
                "output": "",
                "trajectory": [],
                "error": str(result),
                "success": False,
                "exception_type": type(result).__name__
            }
            tb_str = ''.join(traceback.format_exception(type(result), result, result.__traceback__))
            logger.warning(f"[ManagerHub] ← {name} ERROR: {result}\n{tb_str}")
        else:
            output_str = result.get('output', '')
            result_preview = output_str[:300] + "..." if len(output_str) > 300 else output_str
            logger.info(f"[ManagerHub] ← {name} result: {result_preview}")
            results[name] = result

    return results


# ==================== Server Lifecycle ====================

_initialization_task = None


def _ensure_initialization_started():
    """Start initialization in background if not already started."""
    global _initialization_task
    if _initialization_task is None and not _initialized:
        _initialization_task = asyncio.create_task(initialize_all_managers())


if __name__ == "__main__":
    mcp.run()