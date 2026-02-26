"""
Evaluate predictions against WideSearch benchmark.

Usage:
    # Single JSON file
    python run_evaluation.py --predictions evaluate/results/predictions/ws_en_021.json

    # JSONL file with multiple predictions
    python run_evaluation.py --predictions evaluate/results/predictions.jsonl

    # Directory of JSON files
    python run_evaluation.py --predictions evaluate/results/predictions/

    # Custom benchmark path
    python run_evaluation.py --predictions ... --benchmark-path /path/to/WideSearch-main

    # Custom output
    python run_evaluation.py --predictions ... --output evaluate/evaluations/ws_en_021.json
"""

import os
import sys
import json
import argparse
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent            # evaluate/evaluate_wide
EVAL_ROOT = EVAL_DIR.parent                          # evaluate/


def _resolve_benchmark_path(cli_arg: str | None) -> Path:
    """Resolve WideSearch benchmark root in priority order:
    1. --benchmark-path CLI argument
    2. WIDESEARCH_BENCHMARK_PATH environment variable
    3. Default: <REPO_ROOT>/benchmark/WideSearch-main
    """
    if cli_arg:
        p = Path(cli_arg).resolve()
    elif os.environ.get("WIDESEARCH_BENCHMARK_PATH"):
        p = Path(os.environ["WIDESEARCH_BENCHMARK_PATH"]).resolve()
    else:
        p = EVAL_ROOT / "dataset" / "WideSearch-main"
    if not p.exists():
        raise FileNotFoundError(
            f"WideSearch benchmark not found at: {p}\n"
            "Set --benchmark-path or WIDESEARCH_BENCHMARK_PATH env var."
        )
    return p


def _import_widesearch(benchmark_path: Path):
    """Import WideSearch evaluation modules after adding benchmark to sys.path."""
    sys.path.insert(0, str(benchmark_path))
    # WideSearch uses absolute imports like "from src.evaluation...."
    from src.evaluation.data_loader import WideSearchDataLoaderHF, WideSearchResponse
    from src.evaluation.evaluation import evaluate_single_query
    return WideSearchDataLoaderHF, WideSearchResponse, evaluate_single_query


def load_predictions(predictions_path: str) -> list[dict]:
    """Load predictions from JSON file, JSONL file, or directory of JSON files."""
    path = Path(predictions_path)
    predictions = []

    if path.is_dir():
        # Directory of JSON files
        for json_file in sorted(path.glob("*.json")):
            with open(json_file, 'r') as f:
                predictions.append(json.load(f))
    else:
        # Single file - try JSON first, then JSONL
        with open(path, 'r') as f:
            content = f.read()

        try:
            # Try parsing as single JSON object
            data = json.loads(content)
            if isinstance(data, list):
                predictions = data
            else:
                predictions = [data]
        except json.JSONDecodeError:
            # Fall back to JSONL (one JSON per line)
            for line in content.strip().split('\n'):
                if line.strip():
                    predictions.append(json.loads(line))

    return predictions


def main(predictions_path: str, output_path: str, benchmark_path: Path):
    # Import WideSearch evaluation modules
    WideSearchDataLoaderHF, WideSearchResponse, evaluate_single_query = _import_widesearch(benchmark_path)

    # Load predictions
    print(f"Loading predictions from {predictions_path}...")
    predictions = load_predictions(predictions_path)
    print(f"Loaded {len(predictions)} predictions")

    # Load WideSearch dataset for gold answers
    print("Loading WideSearch dataset...")
    data_loader = WideSearchDataLoaderHF()

    results = []
    for pred in predictions:
        instance_id = pred['instance_id']
        print(f"\nEvaluating {instance_id}...")

        # Get query with gold answer
        query = data_loader.load_query_by_instance_id(instance_id)

        # Create response object from prediction
        response = WideSearchResponse(
            instance_id=instance_id,
            response=pred['prediction']
        )

        # Evaluate
        eval_result = evaluate_single_query(query, response)

        result = {
            "instance_id": instance_id,
            "score": eval_result.score,
            "precision_by_row": eval_result.precision_by_row,
            "recall_by_row": eval_result.recall_by_row,
            "f1_by_row": eval_result.f1_by_row,
            "precision_by_item": eval_result.precision_by_item,
            "recall_by_item": eval_result.recall_by_item,
            "f1_by_item": eval_result.f1_by_item,
            "msg": eval_result.msg
        }
        results.append(result)

        print(f"  Score: {eval_result.score}")
        print(f"  F1 by row: {eval_result.f1_by_row:.4f}")
        print(f"  F1 by item: {eval_result.f1_by_item:.4f}")

    # Save results
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved evaluation results to {output_path}")

    # Print summary
    if results:
        avg_score = sum(r['score'] for r in results) / len(results)
        avg_f1_row = sum(r['f1_by_row'] for r in results) / len(results)
        avg_f1_item = sum(r['f1_by_item'] for r in results) / len(results)
        print(f"\n{'='*40}")
        print(f"SUMMARY ({len(results)} queries)")
        print(f"{'='*40}")
        print(f"Avg Score: {avg_score:.4f}")
        print(f"Avg F1 by row: {avg_f1_row:.4f}")
        print(f"Avg F1 by item: {avg_f1_item:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate predictions against WideSearch benchmark")
    parser.add_argument("--predictions", required=True, help="Path to predictions (JSON file, JSONL file, or directory)")
    parser.add_argument("--output", default=str(EVAL_ROOT / "results" / "eval_results.json"),
                        help="Output path for evaluation results")
    parser.add_argument("--benchmark-path", default=None,
                        help="Path to WideSearch-main directory (overrides WIDESEARCH_BENCHMARK_PATH env var)")
    args = parser.parse_args()

    # Resolve benchmark path
    benchmark_path = _resolve_benchmark_path(args.benchmark_path)
    print(f"Using WideSearch benchmark at: {benchmark_path}")

    # Ensure output directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    main(args.predictions, args.output, benchmark_path)
