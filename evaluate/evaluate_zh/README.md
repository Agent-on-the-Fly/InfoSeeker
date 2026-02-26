# BrowseComp-ZH Benchmark Evaluation

Full evaluation pipeline for BrowseComp-ZH: Generate answers → Judge evaluation → Collect statistics.

## Prerequisites

- **Conda environment**: `conda activate infoseeker`
- **Environment variables**: `OPENAI_API_KEY` set in shell or in `<repo_root>/.env`
- **BrowseComp-ZH dataset**: place the decrypted dataset at `evaluate/dataset/Browsecomp_zh/raw_data/browsecomp-zh-decrypted.json`. This file is not included in the repo — obtain it from the BrowseComp-ZH benchmark maintainers and decrypt it using:

  ```bash
  cd evaluate/dataset/Browsecomp_zh/data
  python browsecomp-zh-decrypt.py
  ```

## Quick Start

### 1. Generate Answers (`run_benchmark.py`)

Use HostAgent to generate answers:

```bash
# Single query (by index)
python run_benchmark.py --instance_id 0

# Multiple queries
python run_benchmark.py --instance_ids 0 1 2

# Load from file (one ID per line)
python run_benchmark.py --instance_file sub/instance_ids.txt

# Run all queries
python run_benchmark.py --all

# Run a range
python run_benchmark.py --start_id 0 --end_id 10

# Custom dataset file
python run_benchmark.py --instance_id 0 --dataset_file /path/to/browsecomp-zh-decrypted.json
```

**Output**: `results/predictions/{id}.json` and `results/trajectories/{id}.json`

### 2. Judge Evaluation (`run_evaluation.py`)

Evaluate generated answers using a Judge LLM:

```bash
# Evaluate a single file
python run_evaluation.py \
    --judge_model_name gpt-4o \
    --answers_file results/predictions/0.json

# Evaluate an entire directory
python run_evaluation.py \
    --judge_model_name gpt-4o \
    --answers_file results/predictions

# Evaluate a JSONL file
python run_evaluation.py \
    --judge_model_name gpt-4o \
    --answers_file results/predictions.jsonl

# Only evaluate specific IDs
python run_evaluation.py \
    --judge_model_name gpt-4o \
    --answers_file results/predictions \
    --instance_ids_file sub/eval_ids.txt
```

**Common options**:
- `--skip_evaluated`: skip items that already have eval results
- `--num_workers 8`: number of parallel evaluation processes
- `--eval_results_folder ./eval_results`: custom output directory

### 3. Collect Statistics (stats-only mode)

Aggregate accuracy and calibration error from existing eval results:

```bash
# Collect stats from eval_results folder
python run_evaluation.py --stats-only

# Custom paths
python run_evaluation.py --stats-only \
    --eval_results_folder eval_results \
    --output_path stats
```

**Output**: `stats/infer_acc.json` and `stats/infer_acc.csv`

## CLI Reference

### `run_benchmark.py`

| Argument | Default | Description |
|---|---|---|
| `--instance_id` | — | Single instance ID (index) |
| `--instance_ids` | — | Multiple instance IDs |
| `--instance_file` | — | File with instance IDs (one per line) |
| `--all` | — | Run all queries in dataset |
| `--start_id` / `--end_id` | — | Run a range of IDs (inclusive) |
| `--dataset_file` | `evaluate/dataset/Browsecomp_zh/.../browsecomp-zh-decrypted.json` | Dataset JSON path |
| `--output` | `evaluate/evaluate_zh/results` | Output directory |

### `run_evaluation.py`

**Judge mode** (default):

| Argument | Default | Description |
|---|---|---|
| `--judge_model_name` | **(required)** | Judge LLM model name |
| `--judge_api_key` | `$OPENAI_API_KEY` | Judge API key (auto-loaded from env) |
| `--judge_base_url` | `$OPENAI_BASE_URL` | Optional base URL for judge API |
| `--answers_file` | **(required)** | Predictions file/directory |
| `--dataset_file` | `evaluate/dataset/Browsecomp_zh/.../browsecomp-zh-decrypted.json` | Dataset JSON path |
| `--eval_results_folder` | `evaluate/evaluate_zh/eval_results` | Output folder |
| `--skip_evaluated` | `false` | Skip already-evaluated items |
| `--num_workers` | CPU count | Parallel evaluation processes |
| `--instance_ids_file` | — | Filter to specific IDs only |

**Stats-only mode** (`--stats-only`):

| Argument | Default | Description |
|---|---|---|
| `--eval_results_folder` | `evaluate/evaluate_zh/eval_results` | Eval results folder |
| `--output_path` | `evaluate/evaluate_zh/stats` | Statistics output folder |

## Output Structure

```
evaluate/evaluate_zh/
├── results/
│   ├── predictions/          # Generated answers
│   │   ├── 0.json
│   │   └── ...
│   ├── predictions.jsonl     # Combined predictions
│   └── trajectories/         # Full execution traces
│       ├── 0.json
│       └── ...
├── eval_results/             # Judge evaluation results
│   ├── 0_eval.json
│   ├── all_results_summary.json
│   └── aggregate_metrics.json
└── stats/                    # Aggregated statistics
    ├── infer_acc.json
    └── infer_acc.csv
```

## End-to-End Example

```bash
# 1. Generate answers
python run_benchmark.py --all

# 2. Evaluate with Judge LLM
python run_evaluation.py \
    --judge_model_name gpt-4o \
    --answers_file results/predictions

# 3. Collect statistics
python run_evaluation.py --stats-only
```
