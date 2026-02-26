"""
Generate answers for BrowseComp-ZH benchmark using HostAgent.

Usage:
    # Single query by index
    python gen_answer.py --instance_id 0

    # Multiple queries from command line
    python gen_answer.py --instance_ids 0 1 2

    # Test queries from a file (one index per line)
    python gen_answer.py --instance_file subsets/zh_001-010.txt

    # Run all queries
    python gen_answer.py --all

    # Run queries from a range
    python gen_answer.py --start_id 0 --end_id 10

Output Structure:
    results/
    ├── predictions/           # Compact files for evaluation
    │   ├── 0.json
    │   └── ...
    └── trajectories/          # Full execution traces
        ├── 0.json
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
SCRIPT_DIR = Path(__file__).resolve().parent         # evaluate/evaluate_zh
EVAL_ROOT = SCRIPT_DIR.parent                        # evaluate/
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

from infoseeker.backend.host_agent_factory import create_host_agent
from infoseeker.infoseeker_config import InfoSeekerConfig, ModelClientConfigs
from infoseeker.types import RunPaths

# Query template from BrowseComp-ZH evaluation code (Chinese version)
QUERY_TEMPLATE_CN = """
{Question}

你的回答应该遵循以下格式：

解释：{{你对最终答案的解释}}

确切答案：{{你的简洁、最终答案}}

置信度：{{你对答案的置信度分数，在0%到100%之间}}

""".strip()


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
        "question": raw_trajectory["question"],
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
                parsed_result = parse_tool_result_content(msg.get('content'))
                trace_entry["result"] = parsed_result
                
                # Extract and flatten worker trajectories from execute_parallel results
                if trace_entry["tool_name"] == "execute_parallel" and isinstance(parsed_result, dict):
                    # Look for manager trajectories (search_manager, browser_manager, etc.)
                    for manager_key in ["search_manager", "browser_manager", "code_manager", "filesystem_manager"]:
                        if manager_key in parsed_result:
                            manager_data = parsed_result[manager_key]
                            if isinstance(manager_data, dict) and "trajectory" in manager_data:
                                # Extract worker trajectories from manager's execute_subtasks tool results
                                worker_trajectories = []
                                for manager_event in manager_data.get("trajectory", []):
                                    manager_chunk = manager_event.get("chunk", {})
                                    # Check tools messages for execute_subtasks
                                    if "tools" in manager_chunk:
                                        for tool_msg in manager_chunk["tools"].get("messages", []):
                                            if tool_msg.get("name") == "execute_subtasks":
                                                tool_content = parse_tool_result_content(tool_msg.get("content"))
                                                if isinstance(tool_content, dict) and "results" in tool_content:
                                                    # Extract worker trajectories from each result
                                                    for worker_result in tool_content.get("results", []):
                                                        worker_traj = {
                                                            "agent_id": worker_result.get("agent_id"),
                                                            "subtask_index": worker_result.get("subtask_index"),
                                                            "subtask": worker_result.get("subtask"),
                                                            "time_taken_seconds": worker_result.get("time_taken_seconds"),
                                                            "trajectory": worker_result.get("trajectory", [])
                                                        }
                                                        worker_trajectories.append(worker_traj)
                                
                                # Add worker trajectories to the trace entry if found
                                if worker_trajectories:
                                    trace_entry["worker_trajectories"] = worker_trajectories

        if "type" in trace_entry:
            structured["execution_trace"].append(trace_entry)

    return structured


def load_browsecomp_zh_dataset(dataset_file: str) -> dict:
    """Load BrowseComp-ZH dataset from JSON file."""
    # Convert to absolute path if relative
    if not os.path.isabs(dataset_file):
        dataset_file = str(SCRIPT_DIR / dataset_file)
    
    dataset = {}
    with open(dataset_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    for idx, item in enumerate(data):
        item_id = str(idx)  # Use index as ID
        dataset[item_id] = {
            'id': item_id,
            'question': item.get('Question', ''),
            'answer': item.get('Answer', ''),
            'topic': item.get('Topic', ''),
        }
    
    return dataset


async def run_single_query_with_trajectory(host_agent, query_data: dict) -> dict:
    """Run a single query, capture full trajectory at all levels."""
    instance_id = str(query_data.get('id', 'unknown'))
    question = query_data.get('question', '')

    print(f"\n{'='*60}")
    print(f"Running: {instance_id}")
    print(f"Question: {question[:200]}...")
    print(f"{'='*60}")

    # Build full question using QUERY_TEMPLATE_CN
    full_question = QUERY_TEMPLATE_CN.format(Question=question)
    
    # Add instruction for concise answer (Chinese)
    full_question += "\n\n不要问我任何问题，直接给我简洁的答案。"

    trajectory = {
        "instance_id": instance_id,
        "id": instance_id,  # Also include 'id' for compatibility
        "question": question,
        "start_time": datetime.now().isoformat(),
        "host_events": [],  # HostAgent level events
        "final_answer": None
    }

    # Stream and collect host-level events
    async for chunk in host_agent.stream(full_question):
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
    # Format compatible with eval.py (needs 'id' and 'generated_answer_text')
    prediction_data = {
        "id": instance_id,  # eval.py expects 'id', not 'instance_id'
        "instance_id": instance_id,  # Keep for compatibility
        "question": result["question"],
        "generated_answer_text": result["final_answer"],  # eval.py expects this field
        "prediction": result["final_answer"],  # Keep for compatibility
        "answer": result.get("answer"),  # Reference answer
        "topic": result.get("topic"),  # Topic field
    }

    # Save individual prediction (pretty JSON for inspection)
    prediction_file = predictions_dir / f"{instance_id}.json"
    with open(prediction_file, 'w', encoding='utf-8') as f:
        json.dump(prediction_data, f, ensure_ascii=False, indent=2)

    # Append to combined JSONL file (for evaluation)
    combined_file = output_dir / "predictions.jsonl"
    with open(combined_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(prediction_data, ensure_ascii=False) + '\n')

    # Restructure and save full trajectory with clear hierarchy
    structured_trajectory = restructure_trajectory(result)
    structured_trajectory["answer"] = result.get("answer")  # Reference answer
    structured_trajectory["topic"] = result.get("topic")  # Topic field

    trajectory_file = trajectories_dir / f"{instance_id}.json"
    with open(trajectory_file, 'w', encoding='utf-8') as f:
        json.dump(structured_trajectory, f, ensure_ascii=False, indent=2)

    print(f"Saved {instance_id}: prediction + trajectory")


async def main(instance_ids: list[str], output_dir: str, dataset_file: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Setup paths
    notebook_runs = REPO_ROOT / '.notebook_runs'
    notebook_runs.mkdir(exist_ok=True)

    run_paths = RunPaths(
        internal_root_dir=notebook_runs,
        external_root_dir=notebook_runs,
        run_suffix="browsecomp_zh_eval",
        internal_run_dir=notebook_runs,
        external_run_dir=notebook_runs,
    )

    # Configure models
    # Load API key and base URL from .env file
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env file. Please set it in .env")
    
    base_url = os.getenv("OPENAI_BASE_URL")  # Optional, can be None if not set in .env
    
    # Orchestrator model
    orchestrator_config = {
        "provider": "OpenAIChatCompletionClient",
        "config": {
            "model": "gpt-4.1",  # Change model here (e.g., "gpt-4o", "gpt-5-mini")
            "api_key": api_key,
        }
    }
    if base_url:
        orchestrator_config["config"]["base_url"] = base_url

    # SearchManagerAgent model
    search_config = {
        "provider": "OpenAIChatCompletionClient",
        "config": {
            "model": "gpt-5.1",  # Change model here
            "api_key": api_key,
        }
    }
    if base_url:
        search_config["config"]["base_url"] = base_url

    # BrowserManagerAgent model
    browser_config = {
        "provider": "OpenAIChatCompletionClient",
        "config": {
            "model": "gpt-5-mini",  # Change model here
            "api_key": api_key,
        }
    }
    if base_url:
        browser_config["config"]["base_url"] = base_url

    # MediaManagerAgent model (if used)
    media_config = {
        "provider": "OpenAIChatCompletionClient",
        "config": {
            "model": "gpt-5.1",  # Change model here
            "api_key": api_key,
        }
    }
    if base_url:
        media_config["config"]["base_url"] = base_url

    # CodeManagerAgent model (only used if run_without_docker=False)
    coder_config = {
        "provider": "OpenAIChatCompletionClient",
        "config": {
            "model": "gpt-5.1",  # Change model here
            "api_key": api_key,
        }
    }
    if base_url:
        coder_config["config"]["base_url"] = base_url

    # FilesystemAgent model
    filesystem_config = {
        "provider": "OpenAIChatCompletionClient",
        "config": {
            "model": "gpt-5.1",  # Change model here
            "api_key": api_key,
        }
    }
    if base_url:
        filesystem_config["config"]["base_url"] = base_url

    model_client_configs = ModelClientConfigs(
        orchestrator=orchestrator_config,
        search_agent=search_config,
        web_surfer=browser_config,
        media_agent=media_config,
        coder=coder_config,  # For CodeManagerAgent
        file_surfer=filesystem_config,  # For FilesystemAgent
    )

    config = InfoSeekerConfig(
        run_without_docker=True,
        browser_local=True,
        browser_headless=True,
        model_client_configs=model_client_configs,
    )

    # Load dataset
    print(f"Loading BrowseComp-ZH dataset from {dataset_file}...")
    dataset = load_browsecomp_zh_dataset(dataset_file)
    print(f"Loaded {len(dataset)} items from dataset")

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

            # Add reference data from dataset
            result["answer"] = query_data.get("answer")
            result["topic"] = query_data.get("topic")

            # Save to individual files (prediction + trajectory)
            save_instance_result(result, output_path)

    finally:
        print("\nCleaning up...")
        await host_agent.close()


def load_instance_ids_from_file(file_path: str) -> list[str]:
    """Load instance IDs from a file (one per line, # for comments)."""
    instance_ids = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                instance_ids.append(line)
    return instance_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate answers for BrowseComp-ZH benchmark with HostAgent")
    parser.add_argument("--instance_id", type=str, help="Single instance ID (index)")
    parser.add_argument("--instance_ids", nargs="+", help="Multiple instance IDs (indices)")
    parser.add_argument("--instance_file", type=str, help="File with instance IDs (one per line)")
    parser.add_argument("--all", action="store_true", help="Run all queries")
    parser.add_argument("--start_id", type=int, help="Start ID for range (inclusive)")
    parser.add_argument("--end_id", type=int, help="End ID for range (inclusive)")
    parser.add_argument("--dataset_file", type=str,
                        default=str(EVAL_ROOT / "dataset" / "Browsecomp_zh" / "raw_data" / "browsecomp-zh-decrypted.json"),
                        help="Path to BrowseComp-ZH dataset JSON file")
    parser.add_argument("--output", default=str(SCRIPT_DIR / "results"),
                        help="Output directory (each instance saved as {instance_id}.json)")
    args = parser.parse_args()

    # Determine which queries to run
    if args.instance_id:
        instance_ids = [args.instance_id]
    elif args.instance_ids:
        instance_ids = args.instance_ids
    elif args.instance_file:
        instance_ids = load_instance_ids_from_file(args.instance_file)
        print(f"Loaded {len(instance_ids)} instance IDs from {args.instance_file}")
    elif args.start_id is not None and args.end_id is not None:
        instance_ids = [str(i) for i in range(args.start_id, args.end_id + 1)]
        print(f"Running IDs from {args.start_id} to {args.end_id} ({len(instance_ids)} items)")
    elif args.all:
        # Load dataset to get all IDs - convert to absolute path
        dataset_path = args.dataset_file
        if not os.path.isabs(dataset_path):
            dataset_path = str(SCRIPT_DIR / dataset_path)
        dataset = load_browsecomp_zh_dataset(dataset_path)
        instance_ids = sorted(dataset.keys(), key=lambda x: int(x) if x.isdigit() else 0)
        print(f"Running all {len(instance_ids)} queries")
    else:
        instance_ids = ["0"]  # Default

    # Convert dataset_file to absolute path
    dataset_file = args.dataset_file
    if not os.path.isabs(dataset_file):
        dataset_file = str(SCRIPT_DIR / dataset_file)
    
    asyncio.run(main(instance_ids, args.output, dataset_file))

