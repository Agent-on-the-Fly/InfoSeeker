"""BrowserManagerAgent - Pure LangChain manager for coordinating BrowserAgent worker pool."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from typing import Any, AsyncGenerator, Mapping, Sequence

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient

from ..config.pools import get_pool_size

logger = logging.getLogger(__name__)


class BrowserManagerAgent:
    """
    Pure LangChain manager agent that coordinates BrowserAgent workers via browser worker pool.

    This agent decomposes complex browsing tasks into focused subtasks and executes
    them in parallel across a pool of BrowserAgent workers via the FastMCP worker pool.

    Architecture:
    - Uses LangChain BaseChatModel for LLM interactions
    - Connects to browser_worker_pool MCP server for parallel task execution
    - Uses create_agent() to build the agent graph
    - Supports both streaming and non-streaming execution
    - Stateless - each run is independent
    - Workers use BrowserAgent (LangChain + playwright-mcp)

    Usage:
        manager = BrowserManagerAgent(model=ChatOpenAI(model="gpt-4"))
        await manager.start()
        result = await manager.run("Check iPhone prices on Amazon and eBay")
        await manager.close()
    """

    DEFAULT_COMMAND = sys.executable
    DEFAULT_ARGS: Sequence[str] = ("-m", "infoseeker.mcp_servers.browser_worker_pool")

    def __init__(
        self,
        *,
        name: str = "browser_manager",
        model: BaseChatModel,
        description: str | None = None,
        command: str | None = None,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        system_message: str | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._pool_size = get_pool_size("browser")
        self._description = description or (
            "Coordinates BrowserAgent workers via the browser worker MCP pool, "
            "decomposing browsing tasks into parallel subtasks."
        )
        self._command = command or self.DEFAULT_COMMAND
        self._args = list(args) if args is not None else list(self.DEFAULT_ARGS)
        self._env = dict(os.environ if env is None else env)
        self._system_message = system_message or self._build_default_system_message()
        self._mcp_client: MultiServerMCPClient | None = None
        self._agent_graph: Any = None

    def _build_default_system_message(self) -> str:
        return f"""\
You coordinate up to {self._pool_size} autonomous browser workers (Playwright).
Tasks reach you because they need a real browser — JS rendering, login, form interaction, dynamic content, or visual inspection.

## 1. Decompose

**Split (parallel)** when multiple independent sites/pages need browser access.
**Keep single** when steps are sequential or share session state (login → navigate → extract).

## 2. Write Subtasks

Each subtask = one self-contained GOAL. Workers are autonomous; tell them WHAT, not HOW.
- Include: target URL (if known), what to extract or do, any credentials/input data needed.
- ✓ "Extract all pricing tiers from notion.so/pricing"
- ✗ "Go to notion.so, click Pricing in nav, scroll down, find the table..."

If the original task provides URLs, pass them as hints. Workers will search if URLs fail.

Limits: 1–{self._pool_size} subtasks per call.

## 3. Synthesize

Combine worker results into a unified answer. Attribute sources. Flag conflicts. Acknowledge failed subtasks.

## Error Handling

Retry failed subtasks once automatically (same or modified query). After 2 rounds, return partial results. Never ask the user whether to retry.
"""

    async def start(self) -> None:
        env = dict(self._env)
        if 'PYTHONPATH' not in env:
            from pathlib import Path
            src_path = Path(__file__).parent.parent.parent.absolute()
            env['PYTHONPATH'] = str(src_path)

        mcp_servers = {
            "browser_worker_pool": {
                "command": self._command,
                "args": self._args,
                "env": env,
                "transport": "stdio",
            }
        }
        self._mcp_client = MultiServerMCPClient(mcp_servers)
        tools = await self._mcp_client.get_tools()
        self._agent_graph = create_agent(
            model=self.model,
            tools=tools,
            system_prompt=self._system_message,
        )

    async def run(self, query: str | list[dict]) -> dict[str, Any]:
        self._ensure_started()
        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[BrowserManager] Query: {query_preview}")
            messages = [{"role": "user", "content": query}]
        else:
            messages = query
            for msg in messages:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[BrowserManager] Query: {query_preview}")
                    break
        try:
            result = await self._agent_graph.ainvoke({"messages": messages})
            output = self._extract_output(result)
            output_preview = output[:300] + "..." if len(output) > 300 else output
            logger.info(f"[BrowserManager] Result: {output_preview}")
            return {"output": output, "raw": result}
        except Exception as e:
            logger.error(f"[BrowserManager] Error: {e}\n{traceback.format_exc()}")
            raise

    async def stream(
        self, query: str | list[dict]
    ) -> AsyncGenerator[dict[str, Any], None]:
        self._ensure_started()
        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[BrowserManager] Query: {query_preview}")
            messages = [{"role": "user", "content": query}]
        else:
            messages = query
            for msg in messages:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[BrowserManager] Query: {query_preview}")
                    break
        async for chunk in self._agent_graph.astream(
            {"messages": messages},
            stream_mode="updates",
            config={"recursion_limit": 50},
        ):
            if 'agent' in chunk:
                for msg in chunk['agent'].get('messages', []):
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_name = tc.get('name', 'unknown')
                            tool_args = tc.get('args', {})
                            subtasks = tool_args.get('subtasks', [])
                            if subtasks:
                                logger.info(f"[BrowserManager] Tool: {tool_name} with {len(subtasks)} subtasks")
                                for i, st in enumerate(subtasks[:3]):
                                    st_preview = st[:100] + "..." if len(st) > 100 else st
                                    logger.info(f"[BrowserManager]   Subtask {i+1}: {st_preview}")
                                if len(subtasks) > 3:
                                    logger.info(f"[BrowserManager]   ... and {len(subtasks) - 3} more subtasks")
                            else:
                                args_str = str(tool_args)
                                if len(args_str) > 200:
                                    args_str = args_str[:200] + "..."
                                logger.info(f"[BrowserManager] Tool: {tool_name} args={args_str}")
            yield chunk

    async def close(self) -> None:
        self._mcp_client = None
        self._agent_graph = None

    @property
    def description(self) -> str:
        return self._description

    @property
    def system_message(self) -> str:
        return self._system_message

    @property
    def pool_size(self) -> int:
        return self._pool_size

    def _ensure_started(self) -> None:
        if self._agent_graph is None:
            raise RuntimeError("BrowserManagerAgent not started. Call start() first.")

    @staticmethod
    def _extract_output(result: Any) -> str:
        if hasattr(result, "return_values"):
            return BrowserManagerAgent._extract_output(result.return_values)
        if isinstance(result, dict):
            messages = result.get("messages")
            if isinstance(messages, Sequence) and messages:
                last = messages[-1]
                content = getattr(last, "content", None)
                if content:
                    return BrowserManagerAgent._stringify(content)
            if "output" in result and result["output"]:
                return BrowserManagerAgent._stringify(result["output"])
            return_values = result.get("return_values")
            if isinstance(return_values, dict):
                for value in return_values.values():
                    if value:
                        return BrowserManagerAgent._stringify(value)
        return BrowserManagerAgent._stringify(result)

    @staticmethod
    def _stringify(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return "\n".join(BrowserManagerAgent._stringify(v) for v in value if v is not None)
        return str(value)