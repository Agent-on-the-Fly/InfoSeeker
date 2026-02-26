"""
Run WideSearch benchmark queries with HostAgent.

Usage:
    # Single query
    python run_benchmark.py --instance_id ws_en_001

    # Multiple queries from command line
    python run_benchmark.py --instance_ids ws_en_001 ws_en_002 ws_en_003

    # Test queries from a file (one instance_id per line)
    python run_benchmark.py --instance_file evaluate/subsets/ws_en_001-010.txt

    # Run all queries
    python run_benchmark.py --all

Output Structure:
    evaluate/results/
    ├── predictions/           # Compact files for evaluation
    │   ├── ws_en_001.json
    │   └── ...
    └── trajectories/          # Full execution traces
        ├── ws_en_001.json
        └── ...
"""

import os
import sys
import json
import asyncio
import argparse
import logging
from datetime import datetime
from pathlib import Path

# Setup paths
EVAL_DIR = Path(__file__).resolve().parent           # evaluate/evaluate_wide
EVAL_ROOT = EVAL_DIR.parent                          # evaluate/
REPO_ROOT = EVAL_ROOT.parent                         # InfoSeeker/ (project root)
sys.path.insert(0, str(REPO_ROOT / 'src'))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / '.env')

# Configure logging to show agent trajectory
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s',
    handlers=[logging.StreamHandler()]
)

# Reduce noise from external libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

from datasets import load_dataset
from infoseeker.backend.host_agent_factory import create_host_agent
from infoseeker.infoseeker_config import InfoSeekerConfig, ModelClientConfigs
from infoseeker.types import RunPaths


def serialize_chunk(chunk: dict) -> dict:
    """Convert LangChain message objects to serializable dicts."""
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


def extract_final_answer_from_events(events: list) -> str:
    """Extract final answer from the last agent message in events."""
    for event in reversed(events):
        chunk = event.get("chunk", {})
        # Check both 'agent' and 'model' keys (LangChain uses 'model')
        for key in ['agent', 'model']:
            if key in chunk:
                for msg in chunk[key].get('messages', []):
                    content = msg.get('content')
                    # Only return content if this message doesn't have tool calls
                    if content and not msg.get('tool_calls'):
                        return content
    return ""


def parse_tool_result_content(content):
    """Parse tool result content, extracting nested JSON if present."""
    if not content:
        return content
    if isinstance(content, dict):
        return content
    try:
        parsed = json.loads(content)
        return parsed
    except (json.JSONDecodeError, TypeError):
        return content


def restructure_trajectory(raw_trajectory: dict) -> dict:
    """Restructure trajectory for better readability with clear hierarchy."""
    structured = {
        "instance_id": raw_trajectory["instance_id"],
        "query": raw_trajectory["query"],
        "start_time": raw_trajectory["start_time"],
        "end_time": raw_trajectory.get("end_time"),
        "execution_trace": [],
        "final_answer": raw_trajectory.get("final_answer"),
    }

    for event in raw_trajectory.get("host_events", []):
        chunk = event.get("chunk", {})
        trace_entry = {"timestamp": event.get("timestamp")}

        # Handle agent/model messages (tool calls or responses)
        for key in ['agent', 'model']:
            if key in chunk:
                for msg in chunk[key].get('messages', []):
                    if msg.get('tool_calls'):
                        trace_entry["type"] = "tool_call"
                        trace_entry["tool_calls"] = msg['tool_calls']
                    elif msg.get('content'):
                        trace_entry["type"] = "response"
                        trace_entry["content"] = msg['content']

        # Handle tool results
        if 'tools' in chunk:
            for msg in chunk['tools'].get('messages', []):
                trace_entry["type"] = "tool_result"
                trace_entry["tool_name"] = msg.get('name')
                # Parse the content to extract manager trajectories as proper JSON
                trace_entry["result"] = parse_tool_result_content(msg.get('content'))

        if "type" in trace_entry:
            structured["execution_trace"].append(trace_entry)

    return structured


def load_widesearch_dataset():
    """Load WideSearch dataset from HuggingFace."""
    dataset = load_dataset("ByteDance-Seed/WideSearch")
    return {item['instance_id']: item for item in dataset['full']}


async def run_single_query_with_trajectory(host_agent, query_data: dict) -> dict:
    """Run a single query, capture full trajectory at all levels."""
    instance_id = query_data['instance_id']
    query = query_data['query']

    print(f"\n{'='*60}")
    print(f"Running: {instance_id}")
    print(f"Query: {query[:200]}...")
    print(f"{'='*60}")

    trajectory = {
        "instance_id": instance_id,
        "query": query,
        "start_time": datetime.now().isoformat(),
        "host_events": [],  # HostAgent level events
        "final_answer": None
    }

    # Stream and collect host-level events
    async for chunk in host_agent.stream(query):
        event = {
            "timestamp": datetime.now().isoformat(),
            "chunk": serialize_chunk(chunk)
        }
        trajectory["host_events"].append(event)

    trajectory["end_time"] = datetime.now().isoformat()
    trajectory["final_answer"] = extract_final_answer_from_events(trajectory["host_events"])

    print(f"\nPrediction (first 500 chars):")
    print(trajectory["final_answer"][:500] if trajectory["final_answer"] else "(empty)")

    return trajectory


def save_instance_result(result: dict, output_dir: Path):
    """Save prediction and trajectory to separate files."""
    instance_id = result['instance_id']

    # Create subdirectories
    predictions_dir = output_dir / "predictions"
    trajectories_dir = output_dir / "trajectories"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    trajectories_dir.mkdir(parents=True, exist_ok=True)

    # Prepare prediction data
    prediction_data = {
        "instance_id": instance_id,
        "query": result["query"],
        "prediction": result["final_answer"],
        "evaluation": result.get("evaluation"),
        "language": result.get("language"),
    }

    # Save individual prediction (pretty JSON for inspection)
    prediction_file = predictions_dir / f"{instance_id}.json"
    with open(prediction_file, 'w') as f:
        json.dump(prediction_data, f, ensure_ascii=False, indent=2)

    # Append to combined JSONL file (for evaluation)
    combined_file = output_dir / "predictions.jsonl"
    with open(combined_file, 'a') as f:
        f.write(json.dumps(prediction_data, ensure_ascii=False) + '\n')

    # Restructure and save full trajectory with clear hierarchy
    structured_trajectory = restructure_trajectory(result)
    structured_trajectory["evaluation"] = result.get("evaluation")
    structured_trajectory["language"] = result.get("language")

    trajectory_file = trajectories_dir / f"{instance_id}.json"
    with open(trajectory_file, 'w') as f:
        json.dump(structured_trajectory, f, ensure_ascii=False, indent=2)

    print(f"Saved {instance_id}: prediction + trajectory")


def _build_model_config(model_name: str, reasoning_effort: str | None = None) -> dict:
    """Build an OpenAI model client config dict."""
    cfg: dict = {"model": model_name}
    if reasoning_effort:
        cfg["reasoning_effort"] = reasoning_effort
    return {"provider": "OpenAIChatCompletionClient", "config": cfg}


async def main(
    instance_ids: list[str],
    output_dir: str,
    *,
    orchestrator_model: str = "gpt-5.1",
    worker_model: str = "gpt-5.1",
    reasoning_effort: str | None = "none",
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Setup paths
    notebook_runs = REPO_ROOT / '.notebook_runs'
    notebook_runs.mkdir(exist_ok=True)

    run_paths = RunPaths(
        internal_root_dir=notebook_runs,
        external_root_dir=notebook_runs,
        run_suffix="eval",
        internal_run_dir=notebook_runs,
        external_run_dir=notebook_runs,
    )

    # Configure models (from CLI args)
    orchestrator_config = _build_model_config(orchestrator_model, reasoning_effort)
    worker_config = _build_model_config(worker_model)

    model_client_configs = ModelClientConfigs(
        orchestrator=orchestrator_config,
        search_agent=worker_config,
        web_surfer=worker_config,
        media_agent=worker_config,
    )

    config = InfoSeekerConfig(
        run_without_docker=True,
        browser_local=True,
        browser_headless=True,
        model_client_configs=model_client_configs,
    )

    # Load dataset
    print("Loading WideSearch dataset...")
    dataset = load_widesearch_dataset()

    # Initialize HostAgent
    print("Initializing HostAgent...")
    host_agent = await create_host_agent(config=config, paths=run_paths)

    try:
        for instance_id in instance_ids:
            if instance_id not in dataset:
                print(f"Warning: {instance_id} not found in dataset, skipping")
                continue

            query_data = dataset[instance_id]
            result = await run_single_query_with_trajectory(host_agent, query_data)

            # Add evaluation data from dataset
            result["evaluation"] = json.loads(query_data['evaluation']) if isinstance(query_data['evaluation'], str) else query_data['evaluation']
            result["language"] = query_data['language']

            # Save to individual files (prediction + trajectory)
            save_instance_result(result, output_path)

    finally:
        print("\nCleaning up...")
        await host_agent.close()


def load_instance_ids_from_file(file_path: str) -> list[str]:
    """Load instance IDs from a file (one per line, # for comments)."""
    instance_ids = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                instance_ids.append(line)
    return instance_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run WideSearch benchmark with HostAgent")

    # Instance selection
    parser.add_argument("--instance_id", type=str, help="Single instance ID")
    parser.add_argument("--instance_ids", nargs="+", help="Multiple instance IDs")
    parser.add_argument("--instance_file", type=str, help="File with instance IDs (one per line)")
    parser.add_argument("--all", action="store_true", help="Run all queries")

    # Output
    parser.add_argument("--output", default=str(EVAL_ROOT / "results"),
                        help="Output directory (default: <repo>/results)")

    # Model configuration
    parser.add_argument("--model", type=str, default="gpt-5.1",
                        help="Model for both orchestrator and workers (default: gpt-5.1)")
    parser.add_argument("--orchestrator-model", type=str, default=None,
                        help="Override model for orchestrator only")
    parser.add_argument("--worker-model", type=str, default=None,
                        help="Override model for workers only")
    parser.add_argument("--reasoning-effort", type=str, default="none",
                        choices=["none", "low", "medium", "high"],
                        help="Reasoning effort for orchestrator (default: none)")

    args = parser.parse_args()

    # Determine which queries to run
    if args.instance_id:
        instance_ids = [args.instance_id]
    elif args.instance_ids:
        instance_ids = args.instance_ids
    elif args.instance_file:
        instance_ids = load_instance_ids_from_file(args.instance_file)
        print(f"Loaded {len(instance_ids)} instance IDs from {args.instance_file}")
    elif args.all:
        dataset = load_widesearch_dataset()
        instance_ids = list(dataset.keys())
    else:
        instance_ids = ["ws_en_001"]  # Default

    # Resolve models: specific overrides > --model > default
    orch_model = args.orchestrator_model or args.model
    wkr_model = args.worker_model or args.model

    print(f"Orchestrator model: {orch_model} (reasoning_effort={args.reasoning_effort})")
    print(f"Worker model:       {wkr_model}")

    asyncio.run(main(
        instance_ids,
        args.output,
        orchestrator_model=orch_model,
        worker_model=wkr_model,
        reasoning_effort=args.reasoning_effort,
    ))
