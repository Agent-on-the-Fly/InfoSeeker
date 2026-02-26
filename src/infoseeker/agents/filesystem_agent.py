"""FilesystemAgent - Direct LangChain agent using filesystem_tools MCP server"""

from __future__ import annotations

import os
import logging
import traceback
from typing import Any, AsyncGenerator
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient

logger = logging.getLogger(__name__)


class FilesystemAgent:
    """
    Direct filesystem agent using filesystem_tools MCP server.

    This agent connects directly to the filesystem_tools MCP server which provides
    comprehensive file operations including reading, writing, directory listing,
    document processing, image analysis, and more.

    Architecture:
    - Uses LangChain BaseChatModel for LLM interactions
    - Connects directly to filesystem_tools MCP server
    - Uses create_agent() to build the agent graph
    - Supports both streaming and non-streaming execution
    - Stateless - each run is independent

    Usage:
        agent = FilesystemAgent(model=ChatOpenAI(model="gpt-4"))
        await agent.start()
        result = await agent.run("Read the file config.json")
        await agent.close()
    """

    DEFAULT_DESCRIPTION = "Direct filesystem operations agent with comprehensive file tools."

    DEFAULT_COMMAND = "python"
    DEFAULT_ARGS = ["-m", "infoseeker.mcp_servers.filesystem_tools"]

    DEFAULT_SYSTEM_MESSAGE = """\
You are a filesystem agent. Use your tools to read, write, download, and analyze files.

## Key Behaviors
- For image identification: use `ask_question_about_image` first to find visible text/logos/brands. Customize `sys_prompt` to focus on what you're looking for. If no text found, use `image_to_text` for visual features.
- For documents (PDF, Excel, PPTX): use `process_document` for one-shot extraction, or specific tools for targeted work.
- For video: use `download_video` + `get_video_screenshots` or `ask_question_about_video`.
- If you cannot definitively identify something: report what you DID find, what you tried, and suggest next steps. Never just say "cannot identify".
- Be efficient — only use the tools you need.
"""

    def __init__(
        self,
        *,
        name: str = "filesystem_agent",
        model: BaseChatModel,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        system_message: str | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._command = command or self.DEFAULT_COMMAND
        self._args = list(args) if args is not None else list(self.DEFAULT_ARGS)
        self._env = dict(os.environ if env is None else env)
        self._system_message = system_message or self.DEFAULT_SYSTEM_MESSAGE
        self._mcp_client: MultiServerMCPClient | None = None
        self._agent_graph: Any = None

    async def start(self) -> None:
        """Initialize MCP connection to filesystem_tools and build the agent graph."""
        env = dict(self._env)
        if 'PYTHONPATH' not in env:
            src_path = Path(__file__).parent.parent.parent.absolute()
            env['PYTHONPATH'] = str(src_path)

        mcp_servers = {
            "filesystem_tools": {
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

        logger.info(f"[FilesystemAgent] Connected to filesystem_tools MCP server with {len(tools)} tools")

    async def run(self, query: str | list[dict]) -> dict[str, Any]:
        """Execute a filesystem task synchronously."""
        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[FilesystemAgent] Query: {query_preview}")
            messages = [{"role": "user", "content": query}]
        else:
            messages = query
            for msg in messages:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[FilesystemAgent] Query: {query_preview}")
                    break

        final_output = None
        events = []

        try:
            async for chunk in self.stream(messages):
                events.append(chunk)
                if 'agent' in chunk:
                    for msg in chunk['agent'].get('messages', []):
                        if hasattr(msg, 'content') and msg.content:
                            if not (hasattr(msg, 'tool_calls') and msg.tool_calls):
                                final_output = msg.content

            output_preview = (final_output or "")[:300] + "..." if len(final_output or "") > 300 else (final_output or "")
            logger.info(f"[FilesystemAgent] Result: {output_preview}")

            return {
                "output": final_output or "",
                "trajectory": events
            }
        except Exception as e:
            logger.error(f"[FilesystemAgent] Error: {e}\n{traceback.format_exc()}")
            raise

    async def stream(self, query: str | list[dict]) -> AsyncGenerator[dict[str, Any], None]:
        """Execute a filesystem task with streaming."""
        if self._agent_graph is None:
            raise RuntimeError("Agent not started. Call start() first.")

        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[FilesystemAgent] Query: {query_preview}")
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
                        logger.info(f"[FilesystemAgent] Query: {query_preview}")
                        messages.append(HumanMessage(content=content))
                    elif role == "assistant":
                        messages.append(AIMessage(content=content))
                elif isinstance(msg, BaseMessage):
                    messages.append(msg)

        async for chunk in self._agent_graph.astream({"messages": messages}):
            if 'agent' in chunk:
                for msg in chunk['agent'].get('messages', []):
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_name = tc.get('name', 'unknown')
                            tool_args = tc.get('args', {})
                            args_str = str(tool_args)
                            if len(args_str) > 200:
                                args_str = args_str[:200] + "..."
                            logger.info(f"[FilesystemAgent] Tool: {tool_name} args={args_str}")
            yield chunk

    async def close(self) -> None:
        """Close MCP connections and cleanup resources."""
        self._mcp_client = None
        self._agent_graph = None