"""Factory for creating Host Agent with initialized managers and worker pools"""

import asyncio
import logging
import os
import sys
from typing import Dict, Any, Union
from pathlib import Path

from autogen_core.models import ChatCompletionClient
from autogen_core import ComponentModel
from langchain_core.language_models import BaseChatModel

from ..infoseeker_config import InfoSeekerConfig, ModelClientConfigs
from ..types import RunPaths
from ..managers.search_manager_agent import SearchManagerAgent
from ..managers.browser_manager_agent import BrowserManagerAgent
from ..agents.code_agent import CodeAgent  # Direct connection to code_exec MCP (like FilesystemAgent)
from ..agents.filesystem_agent import FilesystemAgent
from ..agents.host_agent import HostAgent
from ..mcp_servers.manager_hub_parallel import initialize_managers
from ..tools.playwright.browser import get_browser_resource_config
from ..utils import get_internal_urls
from ..approval_guard import (
    ApprovalConfig,
    ApprovalGuard,
    ApprovalGuardContext,
    BaseApprovalGuard,
)
from ..input_func import InputFuncType
from ..config.pools import get_pool_size

# Worker agents for pool initialization
from ..agents.search_agent import SearchAgent
# FileSurfer removed - not used (FilesystemAgent is used instead, which connects directly to filesystem_tools MCP)

# NOTE: Worker pool MCP servers are NOT imported here.
# They run as standalone subprocesses via `python -m` and don't need imports.
# See mcp_servers/__init__.py for details.

logger = logging.getLogger(__name__)


def create_langchain_model(
    model_client_config: Union[ComponentModel, Dict[str, Any], None]
) -> BaseChatModel:
    """
    Convert Autogen model client configuration to LangChain model instance.

    Args:
        model_client_config: Autogen model client configuration

    Returns:
        LangChain BaseChatModel instance
    """
    # Load config if needed
    if model_client_config is None:
        model_client_config = ModelClientConfigs.get_default_client_config()

    if isinstance(model_client_config, dict):
        config = model_client_config
    else:
        # ComponentModel - need to convert to dict
        config = model_client_config.model_dump() if hasattr(model_client_config, 'model_dump') else model_client_config

    provider = config.get("provider", "")
    model_config = config.get("config", {})
    model_name = model_config.get("model", "gpt-4o")

    # gpt-5 and gpt-5-mini only support temperature=1.0 (default), so skip temperature parameter entirely
    is_gpt5 = "gpt-5" in model_name.lower()
    is_gpt5_mini = "gpt-5-mini" in model_name.lower()
    temperature = None if is_gpt5 or is_gpt5_mini else model_config.get("temperature", 0)

    # Determine provider and create appropriate LangChain model
    if "Anthropic" in provider or "anthropic" in model_name.lower():
        from langchain_anthropic import ChatAnthropic
        api_key = os.getenv("ANTHROPIC_API_KEY")
        kwargs = {"model": model_name, "api_key": api_key}
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatAnthropic(**kwargs)
    elif "OpenAI" in provider or "gpt" in model_name.lower():
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        kwargs = {"model": model_name, "api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatOpenAI(**kwargs)
    elif "google" in provider.lower() or "gemini" in model_name.lower():
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = os.getenv("GOOGLE_API_KEY")
        kwargs = {"model": model_name, "google_api_key": api_key}
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)
    else:
        # Default to OpenAI
        logger.warning(f"Unknown provider '{provider}', defaulting to OpenAI")
        from langchain_openai import ChatOpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        kwargs = {"model": model_name, "api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatOpenAI(**kwargs)


def get_autogen_model_client(
    model_client_config: Union[ComponentModel, Dict[str, Any], None],
    is_action_guard: bool = False,
) -> ChatCompletionClient:
    """
    Create Autogen ChatCompletionClient from configuration.

    This is used for Manager LLM Agents which still use Autogen.
    """
    if model_client_config is None:
        return ChatCompletionClient.load_component(
            ModelClientConfigs.get_default_client_config()
            if not is_action_guard
            else ModelClientConfigs.get_default_action_guard_config()
        )

    # Enhanced model client configuration with centralized model info
    if isinstance(model_client_config, dict):
        config = model_client_config.copy()

        # Check if this is an OpenAI config that might need model_info enhancement
        if (config.get("provider") == "OpenAIChatCompletionClient" and
            "config" in config and
            "model" in config["config"]):

            model_name = config["config"]["model"]

            # Try to get full configuration from centralized system
            try:
                from ..config.models import get_model_config_dict, MODEL_PRESETS

                # Find the model in our presets by matching the model name
                matching_key = None
                for key, preset in MODEL_PRESETS.items():
                    if preset.model == model_name:
                        matching_key = key
                        break

                if matching_key:
                    full_config = get_model_config_dict(matching_key)
                    if full_config and "config" in full_config:
                        # Merge the full configuration, preserving any existing settings
                        config["config"] = {**full_config["config"], **config["config"]}

            except ImportError:
                # If centralized config is not available, continue with original config
                pass

        return ChatCompletionClient.load_component(config)

    return ChatCompletionClient.load_component(model_client_config)


async def create_host_agent(
    config: InfoSeekerConfig,
    paths: RunPaths,
    input_func: InputFuncType | None = None,
) -> HostAgent:
    """
    Create and initialize Host Agent with all managers and worker pools.

    This replaces the old get_task_team() function for the new A2A MCP architecture.

    Args:
        config: InfoSeeker configuration
        paths: Run paths for workspaces
        input_func: Optional input function for user interaction

    Returns:
        Initialized HostAgent connected to ManagerHub MCP server
    """

    # ===== Get Model Clients =====

    # ALL manager agents now use pure LangChain (SearchManager, BrowserManager, CodeManager, FilesystemManager)
    # Worker agents still use Autogen, but managers coordinate via LangChain
    langchain_model_search = create_langchain_model(
        config.model_client_configs.search_agent or config.model_client_configs.coder
    )
    langchain_model_browser = create_langchain_model(config.model_client_configs.web_surfer)
    langchain_model_code = create_langchain_model(config.model_client_configs.coder)
    langchain_model_filesystem = create_langchain_model(config.model_client_configs.file_surfer)
    langchain_model_orchestrator = create_langchain_model(config.model_client_configs.orchestrator)

    # ===== Setup Approval Guard =====

    approval_guard: BaseApprovalGuard | None = None
    approval_policy = config.approval_policy if config.approval_policy else "never"

    if config.user_proxy_type in ["dummy", "metadata"] or input_func is not None:
        model_client_action_guard = get_autogen_model_client(
            config.model_client_configs.action_guard,
            is_action_guard=True,
        )

        def always_yes_input(prompt: str, input_type: str = "text_input") -> str:
            return "yes"

        input_fn = always_yes_input if input_func is None else input_func

        approval_guard = ApprovalGuard(
            input_func=input_fn,
            default_approval=False,
            model_client=model_client_action_guard,
            config=ApprovalConfig(approval_policy=approval_policy),
        )

    # ===== Browser Configuration =====

    browser_resource_config, _, _ = get_browser_resource_config(
        paths.external_run_dir,
        config.novnc_port,
        config.playwright_port,
        config.inside_docker,
        headless=config.browser_headless,
        local=config.browser_local or config.run_without_docker,
        network_name=config.network_name,
    )

    # ===== Worker Pool MCP Servers - Lazy Initialization =====

    # NOTE: Worker pools are NOT pre-initialized here because each manager agent spawns
    # its own worker pool MCP subprocess, which has separate memory from this main process.
    # Pre-initializing here has no effect on the subprocess state.
    #
    # Instead, each worker pool MCP server implements lazy initialization:
    # - When the manager agent connects and makes its first tool call
    # - The subprocess auto-initializes with default configuration
    # - See search_worker_pool.py:138-139 for example
    #
    # This architecture ensures proper isolation between worker pools and allows
    # each manager to control its own pool lifecycle.

    logger.info("Worker pools will auto-initialize when managers connect (lazy initialization)")

    # REMOVED: Pre-initialization calls (they don't work with subprocess architecture)
    # - await search_worker_pool.initialize_pool(config, model_client_search)
    # - await browser_worker_pool.initialize_pool(...)
    # - await code_worker_pool.initialize_pool(...)
    # - await filesystem_worker_pool.initialize_pool(...)
    # - await media_worker_pool.initialize_pool(...)

    # ===== Initialize Manager LLM Agents =====

    logger.info("Initializing Manager LLM Agents...")
    manager_agents: Dict[str, Any] = {}

    # SearchManagerAgent
    try:
        search_manager_agent = SearchManagerAgent(
            name="search_manager",
            model=langchain_model_search,  # LangChain model
        )
        await search_manager_agent.start()  # Connects to search_worker_pool MCP
        manager_agents['search'] = search_manager_agent
        logger.info("SearchManagerAgent initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize SearchManagerAgent: {exc}")

    # BrowserManagerAgent
    try:
        browser_manager_agent = BrowserManagerAgent(
            name="browser_manager",
            model=langchain_model_browser,  # LangChain model
        )
        await browser_manager_agent.start()  # Connects to browser_worker_pool MCP
        manager_agents['browser'] = browser_manager_agent
        logger.info("BrowserManagerAgent initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize BrowserManagerAgent: {exc}")

    # CodeAgent (direct connection to code_exec MCP)
    # Note: CodeAgent doesn't require Docker, so it can run even with run_without_docker=True
    try:
        code_agent = CodeAgent(
            name="code_agent",
            model=langchain_model_code,  # LangChain model
            task_cache_dir=str(paths.internal_run_dir),  # Pass task_cache_dir for workspace isolation
        )
        await code_agent.start()  # Connects to code_exec MCP
        manager_agents['code'] = code_agent
        logger.info("CodeAgent initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize CodeAgent: {exc}")

    # FilesystemAgent (direct connection to filesystem_tools MCP)
    # Note: FilesystemAgent doesn't require Docker, so it can run even with run_without_docker=True
    try:
        filesystem_agent = FilesystemAgent(
            name="filesystem_agent",
            model=langchain_model_filesystem,  # LangChain model
        )
        await filesystem_agent.start()  # Connects to filesystem_tools MCP
        manager_agents['filesystem'] = filesystem_agent
        logger.info("FilesystemAgent initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize FilesystemAgent: {exc}")

    # ===== Initialize ManagerHub MCP Server =====

    logger.info("Initializing ManagerHub MCP Server...")
    await initialize_managers(
        search_agent=manager_agents.get('search'),
        browser_agent=manager_agents.get('browser'),
        code_agent=manager_agents.get('code'),
        filesystem_agent=manager_agents.get('filesystem'),
    )

    # ===== Create Host Agent =====

    logger.info("Creating HostAgent with LangChain model...")

    # Configure MCP server parameters
    python_path = sys.executable

    # Prepare environment variables for ManagerHub subprocess
    # Extract model configuration from langchain_model_search (managers use same config)
    manager_hub_env = dict(os.environ)
    
    # Helper function to convert SecretStr to string if needed
    def _to_str(value):
        """Convert value to string, handling SecretStr and other types."""
        if value is None:
            return None
        # Handle pydantic SecretStr
        if hasattr(value, 'get_secret_value'):
            return value.get_secret_value()
        # Handle other types
        return str(value)
    
    # Extract model config from the LangChain model for ManagerHub subprocess
    if hasattr(langchain_model_search, 'model_name'):
        manager_hub_env['OPENAI_MODEL'] = _to_str(langchain_model_search.model_name)
    if hasattr(langchain_model_search, 'openai_api_key'):
        api_key = langchain_model_search.openai_api_key
        manager_hub_env['OPENAI_API_KEY'] = _to_str(api_key)
    elif 'OPENAI_API_KEY' in os.environ:
        manager_hub_env['OPENAI_API_KEY'] = os.environ['OPENAI_API_KEY']
    # Support custom base_url
    if hasattr(langchain_model_search, 'base_url') and langchain_model_search.base_url:
        manager_hub_env['OPENAI_BASE_URL'] = _to_str(langchain_model_search.base_url)
    elif hasattr(langchain_model_search, 'openai_api_base') and langchain_model_search.openai_api_base:
        manager_hub_env['OPENAI_BASE_URL'] = _to_str(langchain_model_search.openai_api_base)

    host_agent = HostAgent(
        name="host_agent",
        model=langchain_model_orchestrator,  # LangChain model
        manager_hub_command=python_path,
        manager_hub_args=["-m", "infoseeker.mcp_servers.manager_hub_parallel"],
        manager_hub_env=manager_hub_env,  # Pass model config to subprocess
        sequential_thinking_command="npx",
        sequential_thinking_args=["-y", "@modelcontextprotocol/server-sequential-thinking"],
        enable_sequential_thinking=False,  # Disabled by default; set True to enable planning MCP
    )

    # Start the MCP connections
    await host_agent.start()

    logger.info("HostAgent initialized successfully!")

    return host_agent