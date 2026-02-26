#!/usr/bin/env python3
"""Quick HostAgent test script. Run from repo root: python test_run.py"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# ---------------------------
# Repo root and src on path
# ---------------------------
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if not SRC_DIR.exists():
    raise FileNotFoundError(f"src not found: {SRC_DIR}")
sys.path.insert(0, str(SRC_DIR))

# ---------------------------
# Load .env so OPENAI_API_KEY doesn't need to be exported
# ---------------------------
_env_path = REPO_ROOT / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_path)
    except ImportError:
        for _line in _env_path.read_text().splitlines():
            _line = _line.strip()
            if not _line or _line.startswith("#"):
                continue
            _k, _, _v = _line.partition("=")
            if _k and _v:
                os.environ.setdefault(_k, _v.strip().strip('"'))

# ---------------------------
# Imports
# ---------------------------
from infoseeker.backend.host_agent_factory import create_host_agent
from infoseeker.infoseeker_config import InfoSeekerConfig, ModelClientConfigs
from infoseeker.types import RunPaths


def make_run_paths(base_dir: Path, run_suffix: str = "local") -> RunPaths:
    """RunPaths with everything under the same base dir (same as notebook)."""
    base_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        internal_root_dir=base_dir,
        external_root_dir=base_dir,
        run_suffix=run_suffix,
        internal_run_dir=base_dir,
        external_run_dir=base_dir,
    )


def build_config() -> InfoSeekerConfig:
    """Config from env; OPENAI_API_KEY required. OPENAI_MODEL / OPENAI_BASE_URL optional."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Set it or add to .env.")

    base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL", "gpt-5.1")

    def openai_component(model_name: str) -> dict:
        cfg = {
            "provider": "OpenAIChatCompletionClient",
            "config": {"model": model_name, "api_key": api_key},
        }
        if base_url:
            cfg["config"]["base_url"] = base_url
        return cfg

    model_client_configs = ModelClientConfigs(
        orchestrator=openai_component(model),
        search_agent=openai_component(model),
        web_surfer=openai_component(model),
        coder=openai_component(model),
        file_surfer=openai_component(model),
        action_guard=openai_component(model),
    )

    return InfoSeekerConfig(
        run_without_docker=True,
        browser_local=True,
        browser_headless=True,
        model_client_configs=model_client_configs,
    )


async def main() -> None:
    run_paths = make_run_paths(REPO_ROOT / ".runs" / "local", run_suffix="test")
    config = build_config()

    host_agent = await create_host_agent(config=config, paths=run_paths)

    query = (
        'Please compile a table listing the "CNN Hero of the Year" for every year the award was actually presented, '
        "from its first introduction through 2024 (including 2024), along with relevant details for each honoree.\n\n"
        "Please organize the results in one Markdown table with the following columns:\n"
        "Year of Award, Full Name, Gender, Date of Birth, Country of Birth, University, Devoted Country, "
        "Background/Occupation, Major Contributions\n\n"
        "Notes:\n"
        "- Skip the year when no single CNN Hero of the Year is honored.\n"
        '- For any field where information is unavailable or not applicable, please enter "NA".\n'
        '- Date of birth format "Mon DD, yyyy" (e.g., Feb 01, 1994); if day missing use "-, yyyy".\n'
        "- Gender: Male / Female / Non-binary.\n"
        '- If no college, "NA" in University. "Background/Occupation": primary profession. '
        '"Major Contribution": brief description. "Devoted Country" if known.\n'
        "Output format: ```markdown\n{data_content}\n```"
    )

    chunk_count = 0
    async for chunk in host_agent.stream(query):
        chunk_count += 1
        print(chunk)
        print("-" * 80)

    print(f"\nReceived {chunk_count} chunks.")

    await host_agent.close()


if __name__ == "__main__":
    asyncio.run(main())
