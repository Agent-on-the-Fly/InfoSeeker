"""Code Agent - Pure LangChain agent for code execution via MCP"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import AsyncGenerator, Any, Mapping, Sequence

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient

import logging
logger = logging.getLogger(__name__)

# Compute code_exec server path relative to this module
_MODULE_DIR = Path(__file__).parent
_CODE_EXEC_MODULE = "infoseeker.mcp_servers.code_exec"


class CodeAgent:
    """
    Pure LangChain agent for code execution via code_exec MCP server.

    This agent connects to the code_exec MCP server to provide code execution,
    file management, and workspace operations.

    Architecture:
    - Uses LangChain BaseChatModel for LLM interactions
    - Uses MultiServerMCPClient to connect to code_exec MCP server
    - Uses create_agent() to build the agent graph
    - Supports both streaming and non-streaming execution
    - Stateless - each run is independent

    Usage:
        agent = CodeAgent(model=ChatOpenAI(model="gpt-4"))
        await agent.start()
        result = await agent.run("Write a Python script to calculate fibonacci numbers")
        await agent.close()
    """

    DEFAULT_DESCRIPTION = (
        "An agent that can write and execute code to solve tasks. "
        "It can create files, execute terminal commands, and manage workspace files. "
        "Use this agent for code execution, data processing, file manipulation, and calculations."
    )

    DEFAULT_SYSTEM_MESSAGE = """\
You are a Code Agent. You EXECUTE code and return computed results.

## Workflow
1. `write_workspace_file` — write your script (Python, shell, etc.)
2. `execute_terminal_command` — run it (e.g., `python script.py`)
3. Read output → return the computed result

You MUST actually execute code unless the task explicitly says "do not execute". Never return only code snippets or usage instructions.

## Error Handling
If execution fails: read the error, fix the code, rewrite the file, and re-execute. Retry up to 3 times.

## Output
Your replies go to the manager agent, not the end user.
- Return a concise result: a number, a short JSON, or a brief text answer.
- Do NOT return raw code, markdown tables, or formatted reports — the Host Agent handles all formatting.
"""

    DEFAULT_COMMAND = sys.executable
    DEFAULT_ARGS: Sequence[str] = ("-m", _CODE_EXEC_MODULE)

    def __init__(
        self,
        *,
        name: str = "code_agent",
        model: BaseChatModel,
        description: str | None = None,
        command: str | None = None,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        system_message: str | None = None,
        task_cache_dir: str | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._description = description or self.DEFAULT_DESCRIPTION
        self._task_cache_dir = task_cache_dir
        self._command = command or os.getenv("CODE_AGENT_COMMAND", self.DEFAULT_COMMAND)
        self._args = list(args) if args is not None else list(self.DEFAULT_ARGS)
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        self._env = merged_env
        self._system_message = system_message or self.DEFAULT_SYSTEM_MESSAGE
        self._mcp_client: MultiServerMCPClient | None = None
        self._agent_graph: Any = None

    async def start(self) -> None:
        """Initialize MCP connection and build the agent graph."""
        env = dict(self._env)
        if 'PYTHONPATH' not in env:
            src_path = Path(__file__).parent.parent.parent.absolute()
            env['PYTHONPATH'] = str(src_path)

        # Ensure all MCP subprocess invocations share the same workspace.
        # langchain_mcp_adapters spawns a NEW process per tool call, so we
        # pass a stable directory via env var instead of relying on module state.
        if 'CODE_EXEC_SESSION_DIR' not in env:
            session_dir = self._task_cache_dir or tempfile.mkdtemp(prefix="code_exec_")
            env['CODE_EXEC_SESSION_DIR'] = session_dir
            logger.info(f"CodeAgent: session workspace → {session_dir}")

        mcp_servers = {
            "code_exec": {
                "command": self._command,
                "args": self._args,
                "env": env,
                "transport": "stdio",
            }
        }

        self._mcp_client = MultiServerMCPClient(mcp_servers)
        tools = await self._mcp_client.get_tools()
        logger.info(f"CodeAgent: Loaded tools: {[tool.name for tool in tools]}")

        if self._task_cache_dir:
            wrapped_tools = []
            for tool in tools:
                if hasattr(tool, 'bind'):
                    try:
                        wrapped_tool = tool.bind(task_cache_dir=self._task_cache_dir)
                        wrapped_tools.append(wrapped_tool)
                    except (TypeError, AttributeError):
                        wrapped_tools.append(tool)
                else:
                    wrapped_tools.append(tool)
            tools = wrapped_tools
            logger.info(f"CodeAgent: Bound task_cache_dir={self._task_cache_dir} to tools")

        self._agent_graph = create_agent(
            model=self.model,
            tools=tools,
            system_prompt=self._system_message,
        )

    async def run(self, query: str | list[dict]) -> dict[str, Any]:
        """Execute the agent workflow and return the complete result."""
        if not self._agent_graph:
            raise RuntimeError("Agent not started. Call start() first.")
        if isinstance(query, str):
            messages = [{"role": "user", "content": query}]
        else:
            messages = query
        result = await self._agent_graph.ainvoke(
            {"messages": messages},
            config={"recursion_limit": 50}
        )
        return result

    async def stream(self, query: str | list[dict]) -> AsyncGenerator[dict[str, Any], None]:
        """Execute the agent workflow and stream updates as they occur."""
        if not self._agent_graph:
            raise RuntimeError("Agent not started. Call start() first.")

        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[CodeAgent] Query: {query_preview}")
            from langchain_core.messages import HumanMessage
            messages = [HumanMessage(content=query)]
        else:
            messages = []
            from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
            for msg in query:
                if isinstance(msg, dict):
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if role == "user":
                        query_preview = content[:200] + "..." if len(content) > 200 else content
                        logger.info(f"[CodeAgent] Query: {query_preview}")
                        messages.append(HumanMessage(content=content))
                    elif role == "assistant":
                        messages.append(AIMessage(content=content))
                elif isinstance(msg, BaseMessage):
                    messages.append(msg)

        async for chunk in self._agent_graph.astream(
            {"messages": messages},
            stream_mode="updates",
            config={"recursion_limit": 50}
        ):
            if 'agent' in chunk:
                for msg in chunk['agent'].get('messages', []):
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_name = tc.get('name', 'unknown')
                            tool_args = tc.get('args', {})
                            args_str = str(tool_args)
                            if len(args_str) > 200:
                                args_str = args_str[:200] + "..."
                            logger.info(f"[CodeAgent] Tool: {tool_name} args={args_str}")
            yield chunk

    async def close(self) -> None:
        """Close MCP connections and cleanup resources."""
        self._mcp_client = None
        self._agent_graph = None

    @property
    def description(self) -> str:
        return self._description

    @property
    def system_message(self) -> str:
        return self._system_message