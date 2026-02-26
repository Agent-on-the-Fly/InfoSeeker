"""SearchManagerAgent - Pure LangChain manager for coordinating SearchAgent worker pool."""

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


class SearchManagerAgent:
    """
    Pure LangChain manager agent that coordinates SearchAgent workers via search worker pool.

    This agent decomposes complex research queries into focused subtasks and executes
    them in parallel across a pool of SearchAgent workers via the FastMCP worker pool.

    Architecture:
    - Uses LangChain BaseChatModel for LLM interactions
    - Connects to search_worker_pool MCP server for parallel task execution
    - Uses create_agent() to build the agent graph
    - Supports both streaming and non-streaming execution
    - Stateless - each run is independent

    Usage:
        manager = SearchManagerAgent(model=ChatOpenAI(model="gpt-4"))
        await manager.start()
        result = await manager.run("Research Python web frameworks")
        await manager.close()
    """

    DEFAULT_COMMAND = sys.executable
    DEFAULT_ARGS: Sequence[str] = ("-m", "infoseeker.mcp_servers.search_worker_pool")

    def __init__(
        self,
        *,
        name: str = "search_manager",
        model: BaseChatModel,
        description: str | None = None,
        command: str | None = None,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        system_message: str | None = None,
    ) -> None:
        """
        Initialize SearchManagerAgent.

        Args:
            name: Agent name
            model: LangChain chat model (ChatOpenAI, ChatAnthropic, etc.)
            description: Agent description (for documentation)
            command: Command to start worker pool MCP server (default: python executable)
            args: Arguments for MCP server command
            env: Environment variables for MCP server subprocess
            system_message: Custom system message for the agent
        """
        self.name = name
        self.model = model
        self._pool_size = get_pool_size("search")
        self._description = description or (
            "Coordinates SearchAgent workers via the search worker MCP pool, "
            "decomposing research tasks into parallel subtasks."
        )

        self._command = command or self.DEFAULT_COMMAND
        self._args = list(args) if args is not None else list(self.DEFAULT_ARGS)
        self._env = dict(os.environ if env is None else env)

        self._system_message = system_message or self._build_default_system_message()
        self._mcp_client: MultiServerMCPClient | None = None
        self._agent_graph: Any = None



    def _build_default_system_message(self) -> str:
        return """You are the Search Manager. You coordinate parallel SearchAgent workers to answer queries. Act immediately — NEVER ask the user for clarification.

## STRATEGY
1. **Anchor & Expand**: Search 1-2 most distinctive constraints first, then refine.
2. **Discovery First**: For lists/rankings, find an existing list first, then verify each candidate.
3. **Keyword Reduction**: Failing queries → strip to proper nouns only. Try native language for regional topics.
4. **Ambiguity**: Search ALL plausible interpretations in parallel.

## SUBTASK DESIGN
- Each subtask must be SELF-CONTAINED with explicit entity names and constraints.
- No specific names yet → run discovery first. Have names → verify each in parallel.
- Deduplicate before dispatching.
- **Batching**: Within task requirements, dispatch as many subtasks as you can in one call; each execute_subtasks call should approach max_pool_size, not many small batches.

## OUTPUT
- Rank candidates: name, match_score (0-100), evidence (with URLs), gaps.
- Never claim "unanswerable" — rank what you found, note what's missing.

## FINAL REPLY (CRITICAL)
- Your last message must always DELIVER A COMPLETE ANSWER. Never end by asking the user to choose (e.g. "A or B?", "which do you prefer?").
- If worker results offer options (e.g. "Option A and Option B"), pick the most useful one yourself and output that full answer. Do not forward the choice to the user.
- If multiple valid formats exist, output one complete version (e.g. the consensus list) and briefly note alternatives; do not end with a question.
"""



    async def start(self) -> None:
        """
        Initialize MCP connection to worker pool and build the agent graph.
        
        This method:
        1. Sets up PYTHONPATH for the subprocess
        2. Connects to the search_worker_pool MCP server
        3. Retrieves available tools (execute_subtasks)
        4. Builds the LangChain agent graph with the model and tools
        
        Must be called before run() or stream().
        """
        # Ensure PYTHONPATH includes the src directory for the subprocess
        env = dict(self._env)
        if 'PYTHONPATH' not in env:
            # Try to infer the src path from this module's location
            from pathlib import Path
            src_path = Path(__file__).parent.parent.parent.absolute()
            env['PYTHONPATH'] = str(src_path)
        
        mcp_servers = {
            "search_worker_pool": {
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
        """
        Execute the manager agent and return the complete result.

        Args:
            query: Either a string query or a list of message dicts
                  Examples:
                  - "Research Python web frameworks"
                  - [{"role": "user", "content": "Research Python web frameworks"}]

        Returns:
            Dictionary with keys:
            - 'output': Extracted final answer as string
            - 'raw': Full LangChain agent result with message history

        Raises:
            RuntimeError: If start() has not been called first
        """
        self._ensure_started()

        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[SearchManager] Query: {query_preview}")
            messages = [{"role": "user", "content": query}]
        else:
            messages = query
            # Log query from messages
            for msg in messages:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[SearchManager] Query: {query_preview}")
                    break

        try:
            result = await self._agent_graph.ainvoke({"messages": messages})
            output = self._extract_output(result)

            # Log output preview
            output_preview = output[:300] + "..." if len(output) > 300 else output
            logger.info(f"[SearchManager] Result: {output_preview}")

            return {
                "output": output,
                "raw": result,
            }
        except Exception as e:
            logger.error(f"[SearchManager] Error: {e}\n{traceback.format_exc()}")
            raise

    async def stream(
        self, query: str | list[dict]
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Execute the manager agent and stream updates as they occur.

        Args:
            query: Either a string query or a list of message dicts
                  Examples:
                  - "Research Python web frameworks"
                  - [{"role": "user", "content": "Research Python web frameworks"}]

        Yields:
            Stream of update dictionaries containing intermediate steps
            (tool calls, agent reasoning, worker results, etc.)

        Raises:
            RuntimeError: If start() has not been called first

        Example:
            async for update in manager.stream("Research Python"):
                print(update)
        """
        self._ensure_started()

        if isinstance(query, str):
            query_preview = query[:200] + "..." if len(query) > 200 else query
            logger.info(f"[SearchManager] Query: {query_preview}")
            messages = [{"role": "user", "content": query}]
        else:
            messages = query
            # Log query from messages
            for msg in messages:
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    query_preview = content[:200] + "..." if len(content) > 200 else content
                    logger.info(f"[SearchManager] Query: {query_preview}")
                    break

        async for chunk in self._agent_graph.astream(
            {"messages": messages},
            stream_mode="updates",
            config={"recursion_limit": 50}  # increase the recursion limit to 50
        ):
            # Log tool calls and responses
            if 'agent' in chunk:
                for msg in chunk['agent'].get('messages', []):
                    # Log tool calls
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_name = tc.get('name', 'unknown')
                            tool_args = tc.get('args', {})
                            # Log subtasks if present
                            subtasks = tool_args.get('subtasks', [])
                            if subtasks:
                                logger.info(f"[SearchManager] Tool: {tool_name} with {len(subtasks)} subtasks")
                                for i, st in enumerate(subtasks[:3]):  # Log first 3 subtasks
                                    st_preview = st[:100] + "..." if len(st) > 100 else st
                                    logger.info(f"[SearchManager]   Subtask {i+1}: {st_preview}")
                                if len(subtasks) > 3:
                                    logger.info(f"[SearchManager]   ... and {len(subtasks) - 3} more subtasks")
                            else:
                                args_str = str(tool_args)
                                if len(args_str) > 200:
                                    args_str = args_str[:200] + "..."
                                logger.info(f"[SearchManager] Tool: {tool_name} args={args_str}")
            yield chunk


    async def close(self) -> None:
        """
        Close MCP connections and cleanup resources.
        
        Note: MultiServerMCPClient will automatically clean up subprocesses
        when garbage collected. This method is provided for explicit cleanup
        if needed, but is optional.
        """
        # MultiServerMCPClient doesn't support manual __aexit__ when not used
        # as a context manager. The subprocess will be cleaned up automatically
        # when the object is garbage collected.
        self._mcp_client = None
        self._agent_graph = None

    # Properties
    @property
    def description(self) -> str:
        """Agent description string."""
        return self._description

    @property
    def system_message(self) -> str:
        """System prompt used by the agent."""
        return self._system_message

    @property
    def pool_size(self) -> int:
        """Number of worker agents in the pool."""
        return self._pool_size

    def _ensure_started(self) -> None:
        if self._agent_graph is None:
            raise RuntimeError("SearchManagerAgent not started. Call start() first.")

    @staticmethod
    def _extract_output(result: Any) -> str:
        """Best-effort extraction of the final answer from LangChain agent results."""
        if hasattr(result, "return_values"):
            return SearchManagerAgent._extract_output(result.return_values)

        if isinstance(result, dict):
            messages = result.get("messages")
            if isinstance(messages, Sequence) and messages:
                last = messages[-1]
                content = getattr(last, "content", None)
                if content:
                    return SearchManagerAgent._stringify(content)

            if "output" in result and result["output"]:
                return SearchManagerAgent._stringify(result["output"])

            return_values = result.get("return_values")
            if isinstance(return_values, dict):
                for value in return_values.values():
                    if value:
                        return SearchManagerAgent._stringify(value)

        return SearchManagerAgent._stringify(result)

    @staticmethod
    def _stringify(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return "\n".join(SearchManagerAgent._stringify(v) for v in value if v is not None)
        return str(value)
