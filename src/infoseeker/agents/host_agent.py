"""Host Agent - Top-level LangChain-based orchestrator connecting to MCP servers"""

import os
import logging
from typing import AsyncGenerator, Any
from collections.abc import Sequence
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient
from autogen_core import CancellationToken

logger = logging.getLogger(__name__)


class HostAgent:
    """
    Host agent using LangChain's create_agent for orchestration.

    The Host Agent connects to MCP servers and exposes their tools to an LLM:
    - ManagerHub MCP Server: For executing tasks via specialized manager agents
    - Sequential Thinking MCP Server: For planning complex tasks (optional)

    Key advantages:
    - No max_turns limit - LangChain agent loops until task complete
    - Simple implementation using create_agent + langchain_mcp_adapters
    - Built-in streaming support
    - Automatic tool calling and result synthesis
    """

    def __init__(
        self,
        name: str,
        model: BaseChatModel,
        manager_hub_command: str = "python",
        manager_hub_args: list[str] | None = None,
        manager_hub_env: dict[str, str] | None = None,
        sequential_thinking_command: str = "npx",
        sequential_thinking_args: list[str] | None = None,
        enable_sequential_thinking: bool = False,
    ):
        """
        Initialize HostAgent.

        Args:
            name: Agent name
            model: LangChain chat model (ChatOpenAI, ChatAnthropic, etc.)
            manager_hub_command: Command to start ManagerHub MCP server
            manager_hub_args: Arguments for ManagerHub command
            manager_hub_env: Environment variables for ManagerHub subprocess
            sequential_thinking_command: Command for Sequential Thinking MCP
            sequential_thinking_args: Arguments for Sequential Thinking
            enable_sequential_thinking: Whether to enable Sequential Thinking MCP
        """
        self.name = name
        self.model = model

        # Default args
        self._manager_hub_command = manager_hub_command
        self._manager_hub_args = manager_hub_args or [
            "-m", "infoseeker.mcp_servers.manager_hub_parallel"
        ]
        self._manager_hub_env = manager_hub_env
        self._sequential_thinking_command = sequential_thinking_command
        self._sequential_thinking_args = sequential_thinking_args or [
            "@modelcontextprotocol/server-sequential-thinking"
        ]
        self._enable_sequential_thinking = enable_sequential_thinking

        # MCP client and agent (initialized in start())
        self._mcp_client: MultiServerMCPClient | None = None
        self._agent_graph: Any = None

        # System prompt for the agent
        self._system_prompt = self._build_system_prompt()

    # ──────────────────────────────────────────────────────────────
    # System Prompt
    # ──────────────────────────────────────────────────────────────
    # 设计原则：
    #   1. 职责边界清晰：HostAgent 只做编排决策，不重复工具描述里的路由细节
    #   2. 配套方案 A：search 优先，browser 仅在需要时升级
    #   3. 规则按优先级排序，不超过 5 条
    #   4. 用 raw string 避免缩进浪费 token
    # ──────────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        return """\
You are the Orchestrator. Answer user requests by coordinating managers via `execute_parallel`. Read the tool description for manager selection guidance.

## Workflow
1. **Plan** — Decide which manager(s) to call and with what instructions.
2. **Execute** — Call `execute_parallel`. Each manager instruction must be self-contained.
3. **Evaluate** — Results sufficient? → answer. Gaps remain? → plan the next hop.
4. **Answer** — Provide the final answer in the user's requested format. Use "N/A" for missing fields rather than refusing.

## Rules
- If hop N finds an entity but lacks a requested attribute → create hop N+1 to search for it by name.
- Multiple candidates? Verify ALL against user constraints in parallel before selecting.
- Partial/best-effort answers beat refusals. Note gaps but still deliver.
- Combine clues from tool outputs to infer answers, but never invent facts that contradict them.
- Output directly. No meta-commentary about the process. Markdown must be CommonMark compliant."""

    async def start(self):
        """Initialize MCP connections and build the agent."""
        # Setup environment for ManagerHub subprocess
        manager_hub_env = dict(self._manager_hub_env) if self._manager_hub_env else dict(os.environ)

        # Ensure PYTHONPATH includes the src directory
        if 'PYTHONPATH' not in manager_hub_env:
            src_path = Path(__file__).parent.parent.parent.absolute()
            manager_hub_env['PYTHONPATH'] = str(src_path)

        # Build MCP server configuration
        mcp_servers = {
            "manager_hub": {
                "command": self._manager_hub_command,
                "args": self._manager_hub_args,
                "env": manager_hub_env,
                "transport": "stdio",
            }
        }

        # Add Sequential Thinking if enabled
        if self._enable_sequential_thinking:
            mcp_servers["sequential_thinking"] = {
                "command": self._sequential_thinking_command,
                "args": self._sequential_thinking_args,
                "transport": "stdio",
            }

        # Create MultiServerMCPClient
        self._mcp_client = MultiServerMCPClient(mcp_servers)

        # Get tools from all connected MCP servers
        tools = await self._mcp_client.get_tools()

        # Create the agent using LangChain's create_agent helper
        self._agent_graph = create_agent(
            model=self.model,
            tools=tools,
            system_prompt=self._system_prompt,
        )

    async def run(
        self,
        messages: list[dict] | str,
    ) -> dict[str, Any]:
        """
        Execute the agent workflow (non-streaming).

        Args:
            messages: Input messages (list of dicts) or string query

        Returns:
            Final result
        """
        if not self._agent_graph:
            raise RuntimeError("Agent not started. Call start() first.")

        if isinstance(messages, str):
            query_preview = messages[:200] + "..." if len(messages) > 200 else messages
            logger.info(f"[HostAgent] Query: {query_preview}")
            messages = [{"role": "user", "content": messages}]
        else:
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[HostAgent] Query: {query_preview}")
                    break

        result = await self._agent_graph.ainvoke({"messages": messages})

        if result and 'messages' in result:
            last_msg = result['messages'][-1] if result['messages'] else None
            if last_msg and hasattr(last_msg, 'content'):
                content = last_msg.content
                response_preview = content[:300] + "..." if len(content) > 300 else content
                logger.info(f"[HostAgent] Final response: {response_preview}")

        return result

    async def stream(
        self,
        messages: list[dict] | str,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Execute the agent workflow (streaming).

        Args:
            messages: Input messages (list of dicts) or string query

        Yields:
            Stream of updates
        """
        if not self._agent_graph:
            raise RuntimeError("Agent not started. Call start() first.")

        if isinstance(messages, str):
            query_preview = messages[:200] + "..." if len(messages) > 200 else messages
            logger.info(f"[HostAgent] Query: {query_preview}")
            messages = [{"role": "user", "content": messages}]
        else:
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[HostAgent] Query: {query_preview}")
                    break

        async for chunk in self._agent_graph.astream(
            {"messages": messages}, stream_mode="updates"
        ):
            if 'agent' in chunk:
                for msg in chunk['agent'].get('messages', []):
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_name = tc.get('name', 'unknown')
                            tool_args = tc.get('args', {})
                            args_str = str(tool_args)
                            if len(args_str) > 500:
                                args_str = args_str[:500] + "..."
                            logger.info(f"[HostAgent] Tool call: {tool_name}")
                            logger.info(f"[HostAgent]   Args: {args_str}")
                    elif hasattr(msg, 'content') and msg.content and not hasattr(msg, 'tool_call_id'):
                        content = msg.content
                        if len(content) > 300:
                            content = content[:300] + "..."
                        logger.info(f"[HostAgent] Response: {content}")
            if 'tools' in chunk:
                for msg in chunk['tools'].get('messages', []):
                    if hasattr(msg, 'content'):
                        content = msg.content if isinstance(msg.content, str) else str(msg.content)
                        if len(content) > 500:
                            content = content[:500] + "..."
                        tool_name = getattr(msg, 'name', 'unknown')
                        logger.info(f"[HostAgent] Tool result ({tool_name}): {content}")
            yield chunk

    async def on_messages(
        self,
        messages: Sequence[BaseMessage],
        cancellation_token: CancellationToken,
    ) -> dict[str, Any]:
        """Compatibility method for Autogen-style interface."""
        langchain_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                langchain_messages.append({"role": "user", "content": msg.content})
            elif hasattr(msg, 'content'):
                role = getattr(msg, 'role', 'user')
                langchain_messages.append({"role": role, "content": msg.content})
        return await self.run(langchain_messages)

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        """Reset agent state (LangChain agent is stateless by design)."""
        pass

    async def close(self):
        """Close MCP connections and cleanup resources."""
        self._mcp_client = None
        self._agent_graph = None