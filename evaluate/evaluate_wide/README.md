# WideSearch Benchmark Evaluation

Benchmark evaluation toolkit for WideSearch. Uses HostAgent to run queries and evaluate predictions against gold answers.

## Prerequisites

- **Conda environment**: `conda activate infoseeker` (requires `langchain_core`, `datasets`, `dotenv`, etc.)
- **Environment variables**: `OPENAI_API_KEY` set in shell or in `<repo_root>/.env`
- **WideSearch benchmark code** (for evaluation only): clone into `evaluate/dataset/` before running `run_evaluation.py`:

  ```bash
  cd evaluate/dataset
  git clone https://github.com/ByteDance-Seed/WideSearch.git WideSearch-main
  ```

  Or set a custom path via `--benchmark-path` or the `WIDESEARCH_BENCHMARK_PATH` environment variable.

## Quick Start

### 1. Run Benchmark

```bash
# Single query
python run_benchmark.py --instance_id ws_en_001

# Multiple queries
python run_benchmark.py --instance_ids ws_en_001 ws_en_002 ws_en_003

# Load from file (one instance_id per line)
python run_benchmark.py --instance_file subsets/ws_en_001-010.txt

# Run all queries
python run_benchmark.py --all

# Custom output directory
python run_benchmark.py --instance_id ws_en_001 --output /path/to/results/

# Custom model configuration
python run_benchmark.py --instance_id ws_en_001 --model gpt-4o
python run_benchmark.py --instance_id ws_en_001 --orchestrator-model gpt-5.1 --worker-model gpt-4o
python run_benchmark.py --instance_id ws_en_001 --model gpt-5.1 --reasoning-effort high
```

### 2. Evaluate Predictions

```bash
# Single JSON file
python run_evaluation.py --predictions results/predictions/ws_en_001.json

# JSONL file (multiple predictions)
python run_evaluation.py --predictions results/predictions.jsonl

# All JSON files in a directory
python run_evaluation.py --predictions results/predictions/

# Custom WideSearch benchmark path
python run_evaluation.py --predictions results/predictions/ --benchmark-path /path/to/WideSearch-main

# Custom output path
python run_evaluation.py --predictions results/predictions/ --output results/eval_results.json
```

## CLI Reference

### `run_benchmark.py`

| Argument | Default | Description |
|---|---|---|
| `--instance_id` | — | Single instance ID to run |
| `--instance_ids` | — | Multiple instance IDs |
| `--instance_file` | — | File with instance IDs (one per line) |
| `--all` | — | Run all queries in dataset |
| `--output` | `<evaluate>/results` | Output directory |
| `--model` | `gpt-5.1` | Model for both orchestrator and workers |
| `--orchestrator-model` | (from `--model`) | Override model for orchestrator only |
| `--worker-model` | (from `--model`) | Override model for workers only |
| `--reasoning-effort` | `none` | Orchestrator reasoning effort (`none`/`low`/`medium`/`high`) |

### `run_evaluation.py`

| Argument | Default | Description |
|---|---|---|
| `--predictions` | **(required)** | Path to predictions (JSON, JSONL, or directory) |
| `--output` | `<evaluate>/results/eval_results.json` | Output path for evaluation results |
| `--benchmark-path` | `../dataset/WideSearch-main` | Path to WideSearch-main (overrides `WIDESEARCH_BENCHMARK_PATH` env var) |

## Output Structure

```
results/
├── predictions/           # Compact prediction files (for evaluation)
│   ├── ws_en_001.json
│   └── ...
├── predictions.jsonl      # Combined predictions file
├── trajectories/          # Full execution traces
│   ├── ws_en_001.json
│   └── ...
└── eval_results.json      # Evaluation metrics
```

## File Descriptions

| File | Description |
|---|---|
| `run_benchmark.py` | Run WideSearch queries via HostAgent and save predictions + trajectories |
| `run_evaluation.py` | Evaluate predictions against gold answers and compute metrics |
| `subsets/` | Test subset files (10 queries per file: `ws_en_001-010.txt` … `ws_en_091-100.txt`) |

## Dependencies

- `datasets` — Load WideSearch dataset from HuggingFace (`ByteDance-Seed/WideSearch`)
- `infoseeker` — HostAgent multi-agent framework (local, under `<repo_root>/src/`)
- WideSearch benchmark code — For evaluation only (at `../dataset/WideSearch-main/`)
