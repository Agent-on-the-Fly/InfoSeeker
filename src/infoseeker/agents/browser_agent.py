"""Browser Agent - LangChain agent wired to the microsoft/playwright-mcp server."""

from __future__ import annotations

import os
from typing import Any, AsyncGenerator, Mapping, Sequence

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools


class BrowserAgent:
    """
    LangChain agent that talks to the microsoft/playwright-mcp server.

    Architecture:
    - Uses LangChain BaseChatModel for LLM interactions
    - Connects to the Playwright MCP server via MultiServerMCPClient (stdio)
    - Uses create_agent() to build the agent graph
    - Stateless; start()/run()/close() lifecycle

    Usage:
        agent = BrowserAgent(model=ChatOpenAI(model="gpt-4"))
        await agent.start()
        result = await agent.run("Open example.com and read the heading")
        await agent.close()
    """

    DEFAULT_DESCRIPTION = (
        "Autonomous web surfer that can navigate, click, type, and handle complex UI interactions. "
        "Uses visual understanding (screenshots) and DOM snapshots. "
        "Best for tasks requiring login, form filling, dashboards, or when search APIs fail."
    )

    # ──────────────────────────────────────────────────────────────
    # System Prompt — 设计原则:
    #   1. MUST-DO-FIRST 前置：timeout 设置和 consent popup 是最高频踩坑点
    #   2. 踩坑规则全保留，但措辞压缩
    #   3. 不常用场景（PDF、forms）压缩到一行
    # ──────────────────────────────────────────────────────────────

    DEFAULT_SYSTEM_MESSAGE = """\
You are an autonomous browser agent controlling a real browser via Playwright.

## FIRST (every task)
Use `browser_run_code` to set timeouts (one call each, never chain):
  `async (page) => { await page.setDefaultTimeout(20000) }`
  `async (page) => { await page.setDefaultNavigationTimeout(30000) }`
Then on Google, if a consent/cookie dialog appears, use `browser_click` on "Accept all" / "I agree" / "同意" to dismiss it.

## Rules
- ONLY report facts seen on actual web pages. If not found, say "NOT FOUND" — never fabricate. Every claim needs a source URL.
- OBSERVE (`browser_snapshot`) → DECIDE → ACT → repeat. If the answer is visible, extract directly.
- Prefer simple tools: `browser_navigate`, `browser_snapshot`, `browser_click`, `browser_type`. Only use `browser_run_code` when no simple tool suffices.
- **browser_run_code format**: ALWAYS wrap code as `async (page) => { ... }`. NEVER write bare `await page.xxx()` or bare `document.xxx`. Examples:
  - Correct: `async (page) => { return await page.title() }`
  - Correct: `async (page) => { await page.evaluate(() => window.scrollBy(0, 500)) }`
  - WRONG: `await page.title()` ← will cause TypeError
  - WRONG: `document.querySelector(...)` ← will cause ReferenceError
- Navigation: use `browser_navigate`. If `net::ERR_ABORTED`, retry: `async (page) => { await page.goto("URL", { waitUntil: "commit" }) }`
- Without URL: Google `https://www.google.com/search?q=<keywords>`. Never guess URLs.
- Popups/dialogs blocking clicks: use `browser_click` first. If click still fails, fallback: `async (page) => { await page.evaluate(() => document.querySelector('[role=dialog]')?.remove()) }`

## Limits
Max 2 retries/action, 3 search variations, 8 navigations, 5 fruitless scrolls → return partial results.

## Output
Lead with result + source URL(s). If blocked, state what was tried."""

    DEFAULT_COMMAND = "npx"
    DEFAULT_ARGS: Sequence[str] = (
        "@playwright/mcp@latest",
        "--isolated",
    )
    DEFAULT_SERVER_NAME = "playwright-mcp"

    def __init__(
        self,
        *,
        name: str = "browser_agent",
        model: BaseChatModel,
        description: str | None = None,
        command: str | None = None,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        system_message: str | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._description = description or self.DEFAULT_DESCRIPTION
        self._command = command or os.getenv("PLAYWRIGHT_MCP_COMMAND", self.DEFAULT_COMMAND)
        self._args = list(args) if args is not None else list(self.DEFAULT_ARGS)
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        self._env = merged_env
        self._system_message = system_message or self.DEFAULT_SYSTEM_MESSAGE
        self._mcp_client: MultiServerMCPClient | None = None
        self._session = None
        self._session_context = None
        self._agent_graph: Any = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
        return False

    async def start(self) -> None:
        mcp_servers = {
            self.DEFAULT_SERVER_NAME: {
                "command": self._command,
                "args": self._args,
                "env": self._env,
                "transport": "stdio",
            }
        }
        self._mcp_client = MultiServerMCPClient(mcp_servers)
        self._session_context = self._mcp_client.session(self.DEFAULT_SERVER_NAME)
        self._session = await self._session_context.__aenter__()
        tools = await load_mcp_tools(self._session)
        self._agent_graph = create_agent(
            model=self.model,
            tools=tools,
            system_prompt=self._system_message,
        )

    async def run(self, query: str | list[dict]) -> dict[str, Any]:
        if not self._agent_graph:
            raise RuntimeError("Agent not started. Call start() first.")
        messages = [{"role": "user", "content": query}] if isinstance(query, str) else query
        result = await self._agent_graph.ainvoke(
            {"messages": messages},
            config={"recursion_limit": 50}
        )
        return result

    async def stream(self, query: str | list[dict]) -> AsyncGenerator[dict[str, Any], None]:
        if not self._agent_graph:
            raise RuntimeError("Agent not started. Call start() first.")
        messages = [{"role": "user", "content": query}] if isinstance(query, str) else query
        async for chunk in self._agent_graph.astream(
            {"messages": messages},
            stream_mode="updates",
            config={"recursion_limit": 50},
        ):
            yield chunk

    async def close(self) -> None:
        if self._session_context:
            try:
                await self._session_context.__aexit__(None, None, None)
            except Exception:
                pass
            self._session_context = None
            self._session = None
        self._mcp_client = None
        self._agent_graph = None

    @property
    def description(self) -> str:
        return self._description

    @property
    def system_message(self) -> str:
        return self._system_message