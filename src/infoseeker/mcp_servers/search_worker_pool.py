"""SearchWorkerPool MCP Server - Manages SearchAgent worker pool"""

import asyncio
import os
import time
import traceback
from typing import Any, Dict, List
from fastmcp import FastMCP
from langchain_openai import ChatOpenAI
import logging
from ..config.pools import get_pool_size

logger = logging.getLogger(__name__)

# Configuration: Read from YAML config
MAX_POOL_SIZE = get_pool_size('search')

# FastMCP server instance
mcp = FastMCP("SearchWorkerPool")


EXECUTE_SUBTASKS_DESCRIPTION = f"""\
Execute 1–{MAX_POOL_SIZE} independent web search subtasks in parallel.

LIMIT: Max {MAX_POOL_SIZE} subtasks per call. Split larger lists into multiple calls.

CAPABILITIES: Web search, URL scraping, content extraction. Agents are STATELESS and ISOLATED — they cannot see each other's results.

SUBTASK RULES:
- Each subtask must be SELF-CONTAINED with full entity names. Never write "the above" or "same as before".
- Write natural language queries, not keyword blobs.
- No duplicate or near-identical queries.
- Keep scope atomic — one specific target per subtask, not broad ranges.
- If verifying multiple constraints, list ALL in the query. State "Not found" for missing info.

Args:
  subtasks: List[str] — 1 to {MAX_POOL_SIZE} fully self-contained search queries.
"""



# Global pool management
worker_pool: List['WorkerAgentWrapper'] = []
pool_lock = asyncio.Lock()
pool_config: Dict[str, Any] = {}
_pool_initialized = False


async def initialize_pool(config: Dict[str, Any] = None, model=None):
    """Initialize SearchAgent worker pool (called by backend on startup or auto-initialized)"""
    global pool_config, worker_pool, _pool_initialized
    
    if _pool_initialized:
        return  # Already initialized
    
    # Auto-initialize with defaults if no config provided (standalone mode)
    if config is None:
        config = {
            'max_pool_size': MAX_POOL_SIZE,
            'agent_config': {}
        }
    
    pool_config = config

    from ..agents.search_agent import SearchAgent
    from ..managers._worker_wrapper import WorkerAgentWrapper

    max_pool_size = config.get('max_pool_size', MAX_POOL_SIZE)
    
    # Auto-create model if not provided (standalone mode)
    if model is None:
        model_kwargs = {
            "model": os.getenv('OPENAI_MODEL', 'gpt-5-mini'), 
            "api_key": os.getenv('OPENAI_API_KEY'),
            "reasoning_effort": "low"  # low is the default, as search agent is not a planning agent
        }
        base_url = os.getenv('OPENAI_BASE_URL')
        # model_kwargs = {
        #     "model": "kimi-k2-thinking-turbo", 
        #     "api_key": "sk-f8brVYMi4aiibzZ4UiqPlE4Nmw5Ve11SslH2qqS9DRP8LaI7",
        #     # "reasoning_effort": "low"  # low is the default, as search agent is not a planning agent
        # }
        # base_url = "https://api.moonshot.cn/v1"
        # if base_url:
        #     model_kwargs["base_url"] = base_url
        model = ChatOpenAI(**model_kwargs)

    # Step 1: Create all agents first (fast - no I/O blocking)
    agents = []
    for i in range(max_pool_size):
        agent = SearchAgent(
            name=f"search_agent_{i}",
            model=model,
            **config.get('agent_config', {})
        )
        agents.append(agent)

    # Step 2: Start all agents in parallel (slow - I/O bound)
    # Each agent.start() spawns Firecrawl MCP subprocess independently
    # With asyncio.gather, all 8 subprocesses start concurrently (~8x faster)
    start_tasks = [agent.start() for agent in agents if hasattr(agent, 'start')]
    if start_tasks:
        await asyncio.gather(*start_tasks)

    # Step 3: Wrap agents and add to pool
    for i, agent in enumerate(agents):
        wrapper = WorkerAgentWrapper(agent, f"search_agent_{i}")
        worker_pool.append(wrapper)
    
    _pool_initialized = True
    logger.info(f"[SearchWorkerPool] Initialized with {len(worker_pool)} workers")


@mcp.tool(description=EXECUTE_SUBTASKS_DESCRIPTION)
async def execute_subtasks(subtasks: List[str]) -> dict:
    """Internal implementation."""
    for i in range(len(subtasks)):
        logger.info(f"Subtask {i}: {subtasks[i]}")
    # Lazy initialization on first use (for standalone mode)
    if not _pool_initialized:
        await initialize_pool()
    
    # Validation
    if not subtasks or len(subtasks) < 1:
        raise ValueError("Must provide at least 1 subtask")

    max_pool_size = pool_config.get('max_pool_size', MAX_POOL_SIZE)
    if len(subtasks) > max_pool_size:
        raise ValueError(
            f"Too many subtasks ({len(subtasks)}) for pool size ({max_pool_size})"
        )

    # Get N available agents
    async with pool_lock:
        available = [w for w in worker_pool if not w.is_busy][:len(subtasks)]

        if len(available) < len(subtasks):
            raise RuntimeError(
                f"Not enough agents. Requested: {len(subtasks)}, Available: {len(available)}"
            )

        for agent in available:
            agent.is_busy = True

    try:
        async def execute_on_agent(agent, subtask, idx):
            max_retrys = 5
            start_time = time.perf_counter()

            # Log subtask execution start
            logger.info(f"[SearchWorkerPool] Agent {agent.agent_id} starting subtask [{idx}]: {subtask[:100]}...")

            for attempt in range(max_retrys):
                try:
                    # Use SearchAgent.run() interface
                    response = await agent.agent.run(subtask)
                    final_text = _extract_output_from_dict(response)
                    elapsed_time = time.perf_counter() - start_time

                    logger.info(f"[SearchWorkerPool] Agent {agent.agent_id} completed subtask [{idx}] in {round(elapsed_time, 2)}s")

                    return {
                        "subtask_index": idx,
                        "subtask": subtask,
                        "result": final_text,
                        "agent_id": agent.agent_id,
                        "time_taken_seconds": round(elapsed_time, 2)
                    }
                except Exception as e:
                    elapsed_time = time.perf_counter() - start_time

                    if attempt < max_retrys - 1:
                        # Log retry attempt with error details
                        logger.info(
                            f"[SearchWorkerPool] Agent {agent.agent_id} attempt {attempt + 1}/{max_retrys} failed "
                            f"for subtask [{idx}] after {round(elapsed_time, 2)}s: {type(e).__name__}: {str(e)[:200]}"
                        )
                        await asyncio.sleep(1)  # brief pause before retry
                    else:
                        # Final failure - log full details
                        error_details = traceback.format_exc()
                        error_message = (
                            f"Agent {agent.agent_id} failed after {max_retrys} attempts (took {round(elapsed_time, 2)}s)\n"
                            f"Subtask [{idx}]: {subtask}\n"
                            f"Error type: {type(e).__name__}\n"
                            f"Error message: {str(e)}\n"
                            f"Full traceback:\n{error_details}"
                        )
                        logger.info(f"[SearchWorkerPool] FATAL: {error_message}")
                        raise RuntimeError(error_message) from e


            # # Use pure LangChain SearchAgent interface
            # response = await agent.agent.run(subtask)
            
            # # SearchAgent.run() returns a dict with 'messages' key
            # # Extract the final answer from the result
            # final_text = _extract_output_from_dict(response)

            # return {
            #     "subtask_index": idx,
            #     "subtask": subtask,
            #     "result": final_text,
            #     "agent_id": agent.agent_id
            # }

        # Execute all subtasks in parallel
        tasks = [execute_on_agent(a, st, i) for i, (a, st) in enumerate(zip(available, subtasks))]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successful = []
        failed = []
        for result in results:
            if isinstance(result, Exception):
                failed.append({"error": str(result)})
            else:
                successful.append(result)

        return {
            "results": successful,
            "failed": failed,
            "subtasks_count": len(subtasks),
            "agents_used": len(available),
            "pool_size": max_pool_size
        }

    finally:
        async with pool_lock:
            for agent in available:
                agent.is_busy = False


def _extract_output_from_dict(result: Dict[str, Any]) -> str:
    """Extract text output from SearchAgent result dict."""
    if 'output' in result:
        return str(result['output'])
    
    messages = result.get('messages', [])
    if messages:
        last = messages[-1]
        if hasattr(last, 'content'):
            return last.content
        elif isinstance(last, dict) and 'content' in last:
            return last['content']
    
    return str(result)


if __name__ == "__main__":
    mcp.run()