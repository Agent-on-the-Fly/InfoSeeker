"""
Evaluate BrowseComp-ZH benchmark predictions using a Judge LLM,
and optionally collect statistics (accuracy, calibration error).

Usage:
    # Judge evaluation
    python run_evaluation.py \
        --judge_model_name gpt-4o \
        --answers_file results/predictions.jsonl

    # Stats-only mode (skip judge, collect stats from existing eval results)
    python run_evaluation.py --stats-only --eval_results_folder eval_results
"""

import argparse
import json
import os
import re
import sys
import time
import datetime
import multiprocessing
from pathlib import Path
from openai import OpenAI, APIError
from dotenv import load_dotenv

# Setup paths
SCRIPT_DIR = Path(__file__).resolve().parent         # evaluate/evaluate_zh
EVAL_ROOT = SCRIPT_DIR.parent                        # evaluate/
REPO_ROOT = EVAL_ROOT.parent                         # InfoSeeker/ (project root)

# Load environment variables from .env file
load_dotenv(REPO_ROOT / '.env')

# --- Configuration for retries ---
JUDGE_API_MAX_RETRIES = 5
JUDGE_API_INITIAL_DELAY = 5
JUDGE_API_BACKOFF_FACTOR = 2

# Grader template from BrowseComp-ZH evaluation code (Chinese version)
GRADER_TEMPLATE_CN = """
判断以下[response]对[question]的回答是否正确，基于下面给出的精确且明确的[correct_answer]。

[question]: {question}

[response]: {response}

你的判断必须遵循以下格式和标准：

extracted_final_answer: 从[response]中提取的最终确切答案。**重要**：如果[response]中包含"确切答案："、"答案："、"最终答案："等明确标记，必须优先提取这些标记后面的内容作为最终答案。如果无法从回答中提取确切、最终的答案，请将提取的答案设为'None'。

[correct_answer]: {correct_answer}

reasoning: 解释为什么extracted_final_answer基于[correct_answer]是正确的或不正确的，只关注[correct_answer]和extracted_final_answer之间是否有有意义的差异。不要评论问题的背景，不要试图解决问题，不要为与[correct_answer]不同的答案辩护，只关注答案是否匹配。

**重要**：如果extracted_final_answer包含[correct_answer]的核心内容（即使有括号补充说明、别名或"系列"等修饰词），只要核心答案匹配，应该判断为正确。只关注答案的核心部分是否匹配，不要因为补充说明而误判。

correct: 如果extracted_final_answer与上面给出的[correct_answer]匹配，或者对于数值问题在小的误差范围内，则回答'yes'。否则回答'no'，即如果存在任何不一致、歧义、不等价，或者提取的答案不正确。

confidence: 从[response]中提取的0%到100%之间的置信度分数。如果没有可用的置信度分数，请填写100。

""".strip()

CHOICE_STRINGS = ["yes", "no"]


def call_judge_api(client, model_name, messages, max_tokens=5120):
    """Call judge API with retry logic."""
    current_delay = JUDGE_API_INITIAL_DELAY
    for attempt in range(JUDGE_API_MAX_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=max_tokens,
            )
            return completion.choices[0].message.content
        except APIError as e:
            print(f"Judge API Error (attempt {attempt + 1}/{JUDGE_API_MAX_RETRIES}): {e}")
            if attempt < JUDGE_API_MAX_RETRIES - 1:
                retry_after_s = 0
                if e.response and e.response.headers:
                    if e.response.headers.get("retry-after-ms"):
                        try:
                            retry_after_s = int(e.response.headers.get("retry-after-ms")) / 1000.0 + 0.1
                        except (ValueError, TypeError):
                            pass
                    elif e.response.headers.get("Retry-After"):
                        try:
                            retry_after_s = int(e.response.headers.get("Retry-After")) + 0.1
                        except (ValueError, TypeError):
                            pass
                
                actual_sleep = max(current_delay, retry_after_s)
                print(f"Retrying in {actual_sleep:.2f} seconds...")
                time.sleep(actual_sleep)
                current_delay *= JUDGE_API_BACKOFF_FACTOR
            else:
                print("Max retries reached. Judge API call failed for APIError.")
                return None
        except Exception as e:
            print(f"An unexpected error occurred with Judge API (attempt {attempt + 1}/{JUDGE_API_MAX_RETRIES}): {e}")
            if attempt < JUDGE_API_MAX_RETRIES - 1:
                print(f"Retrying in {current_delay} seconds...")
                time.sleep(current_delay)
                current_delay *= JUDGE_API_BACKOFF_FACTOR
            else:
                print("Max retries reached for unexpected error. Judge API call failed.")
                return None
    return None


def grade_sample(judge_client, judge_model_name, question: str, correct_answer: str, response: str) -> str:
    """Grade a single sample using the BrowseComp-ZH grader template."""
    grader_prompt = GRADER_TEMPLATE_CN.format(
        question=question,
        correct_answer=correct_answer,
        response=response,
    )

    # Match the reference code format: system message + user message
    prompt_messages = [
        {"role": "system", "content": "you are a helpful assistant!"},
        {"role": "user", "content": grader_prompt}
    ]
    grading_response = call_judge_api(judge_client, judge_model_name, prompt_messages)
    
    if not grading_response:
        return "no"  # Default to "no" if API call failed
    
    match = re.search(r"correct:\s*(yes|no)", grading_response, re.IGNORECASE)
    return match.group(1).lower() if match else "no"  # Default to "no" if no match


def parse_grader_response(response_text: str) -> dict:
    """Parse the grader response to extract all fields.
    
    Uses the same regex pattern as the reference code to handle markdown formatting
    (e.g., *extracted_final_answer* or **extracted_final_answer**).
    """
    result = {
        "extracted_final_answer": None,
        "reasoning": None,
        "correct": None,
        "confidence": None,
    }
    
    if not response_text:
        return result
    
    # Use the same regex pattern as reference code to handle markdown formatting
    # Pattern: \*{0,2}field_name\*{0,2}\s*?:\s*(.*?)\n
    pattern = r"""
        \*{0,2}extracted_final_answer\*{0,2}\s*?:\s*(.*?)\n
        \*{0,2}reasoning\*{0,2}\s*:\s*?(.*?)\n
        \*{0,2}correct\*{0,2}\s*:\s*?(.*?)\n
        \*{0,2}confidence\*{0,2}\s*?:\s*(.*?)$
    """
    
    matches = re.search(pattern, response_text, re.DOTALL | re.VERBOSE | re.IGNORECASE)
    if matches:
        result["extracted_final_answer"] = matches.group(1).strip() if matches.group(1) else None
        result["reasoning"] = matches.group(2).strip() if matches.group(2) else None
        result["correct"] = matches.group(3).strip().lower() if matches.group(3) else None
        
        # Parse confidence (may include % or not)
        confidence_str = matches.group(4).strip() if matches.group(4) else None
        if confidence_str:
            # Remove % if present
            confidence_str = confidence_str.replace('%', '').strip()
            try:
                result["confidence"] = float(confidence_str)
            except ValueError:
                pass
    else:
        # Fallback to individual field extraction if combined pattern fails
        # Extract extracted_final_answer
        answer_match = re.search(r"extracted_final_answer:\s*(.+?)(?:\n|$)", response_text, re.IGNORECASE | re.DOTALL)
        if answer_match:
            result["extracted_final_answer"] = answer_match.group(1).strip()
        
        # Extract reasoning
        reasoning_match = re.search(r"reasoning:\s*(.+?)(?:\ncorrect:|$)", response_text, re.IGNORECASE | re.DOTALL)
        if reasoning_match:
            result["reasoning"] = reasoning_match.group(1).strip()
        
        # Extract correct (yes/no)
        correct_match = re.search(r"correct:\s*(yes|no)", response_text, re.IGNORECASE)
        if correct_match:
            result["correct"] = correct_match.group(1).lower()
        
        # Extract confidence
        confidence_match = re.search(r"confidence:\s*(\d+(?:\.\d+)?)\s*%?", response_text, re.IGNORECASE)
        if confidence_match:
            try:
                result["confidence"] = float(confidence_match.group(1))
            except ValueError:
                pass
    
    return result


def evaluate_single_item_worker(task_args):
    """Worker function for evaluating a single item."""
    generated_answer_data, original_data_map, args_dict = task_args

    judge_model_name = args_dict['judge_model_name']
    judge_base_url = args_dict['judge_base_url']
    judge_api_key = args_dict['judge_api_key']
    eval_results_folder = args_dict['eval_results_folder']
    judge_max_tokens = args_dict['judge_max_tokens']

    item_id_str = str(generated_answer_data.get("id"))
    if not item_id_str:
        print(f"Worker (PID {os.getpid()}): Missing 'id' in generated answer data. Skipping.")
        return {"error": "Missing 'id' in generated answer data"}

    eval_filepath = os.path.join(eval_results_folder, f"{item_id_str}_eval.json")

    print(f"Worker (PID {os.getpid()}): Evaluating answer for item ID: {item_id_str}")

    client_params = {"api_key": judge_api_key}
    if judge_base_url:
        client_params["base_url"] = judge_base_url
    try:
        judge_client = OpenAI(**client_params)
    except Exception as e:
        print(f"Worker (PID {os.getpid()}): Error initializing Judge OpenAI client for item {item_id_str}: {e}")
        error_eval_data = {
            "id": item_id_str, "error": "Judge client initialization failed", "details": str(e),
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
        with open(eval_filepath, 'w', encoding='utf-8') as f_err_out:
            json.dump(error_eval_data, f_err_out, ensure_ascii=False, indent=4)
        return error_eval_data

    model_generated_text = generated_answer_data.get("generated_answer_text")
    if model_generated_text is None:
        print(f"Worker (PID {os.getpid()}): No 'generated_answer_text' for item {item_id_str}. Skipping.")
        error_eval_data = {
            "id": item_id_str, "error": "Missing generated_answer_text in input answers_file",
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
        with open(eval_filepath, 'w', encoding='utf-8') as f_err_out:
            json.dump(error_eval_data, f_err_out, ensure_ascii=False, indent=4)
        return error_eval_data

    original_item = original_data_map.get(item_id_str)
    if not original_item:
        print(f"Worker (PID {os.getpid()}): Original data for ID {item_id_str} not found in dataset_file. Skipping.")
        return {"id": item_id_str, "error": "Original data not found in dataset_file"}

    question = original_item.get("question", "")
    correct_answer = original_item.get("answer", "")
    
    # Grade the sample
    grade_result = grade_sample(judge_client, judge_model_name, question, correct_answer, model_generated_text)
    
    # Parse the full grader response for detailed information
    grader_prompt = GRADER_TEMPLATE_CN.format(
        question=question,
        correct_answer=correct_answer,
        response=model_generated_text,
    )
    # Match the reference code format: system message + user message
    prompt_messages = [
        {"role": "system", "content": "you are a helpful assistant!"},
        {"role": "user", "content": grader_prompt}
    ]
    grading_response = call_judge_api(judge_client, judge_model_name, prompt_messages, judge_max_tokens)
    parsed_response = parse_grader_response(grading_response) if grading_response else {}
    
    # Metrics based on grading response
    is_correct = grade_result == "yes"
    is_incorrect = grade_result == "no"
    
    eval_data = {
        "id": item_id_str,
        "question": question,
        "generated_answer_text": model_generated_text,
        "reference_answer_text": correct_answer,
        "judge_model_name": judge_model_name,
        "grade_result": grade_result,
        "is_correct": is_correct,
        "is_incorrect": is_incorrect,
        "evaluation_details": {
            "raw_judge_response": grading_response,
            "extracted_final_answer": parsed_response.get("extracted_final_answer"),
            "reasoning": parsed_response.get("reasoning"),
            "confidence": parsed_response.get("confidence"),
        },
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
    }

    with open(eval_filepath, 'w', encoding='utf-8') as f_eval_out:
        json.dump(eval_data, f_eval_out, ensure_ascii=False, indent=4)
    return eval_data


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


def load_answers_from_file_or_directory(answers_path: str) -> list:
    """Load answers from a single JSON file, JSONL file, or directory of JSON files."""
    answers_path = Path(answers_path)
    if not answers_path.exists():
        raise FileNotFoundError(f"Answers file or directory not found: {answers_path}")
    
    generated_answers = []
    
    # If it's a directory, load all JSON files in it
    if answers_path.is_dir():
        json_files = sorted(answers_path.glob("*.json"))
        if not json_files:
            raise ValueError(f"No JSON files found in directory: {answers_path}")
        print(f"Found {len(json_files)} JSON files in directory: {answers_path}")
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        if "generated_answer_text" in data and "error" not in data:
                            if data.get("id") is not None:
                                generated_answers.append(data)
                    elif isinstance(data, list):
                        for item in data:
                            if "generated_answer_text" in item and "error" not in item:
                                if item.get("id") is not None:
                                    generated_answers.append(item)
            except Exception as e:
                print(f"Warning: Failed to load {json_file}: {e}")
                continue
    
    # If it's a file, load it
    elif answers_path.is_file():
        with open(answers_path, 'r', encoding='utf-8') as f:
            content = f.read()
            try:
                # Try to parse as JSON (single file or array)
                data = json.loads(content)
                if isinstance(data, list):
                    for ans_data in data:
                        if "generated_answer_text" in ans_data and "error" not in ans_data:
                            if ans_data.get("id") is not None:
                                generated_answers.append(ans_data)
                elif isinstance(data, dict):
                    if "generated_answer_text" in data and "error" not in data:
                        if data.get("id") is not None:
                            generated_answers.append(data)
            except json.JSONDecodeError:
                # If JSON parsing fails, treat as JSONL
                f.seek(0)
                for line_num, line in enumerate(f):
                    try:
                        ans_data = json.loads(line.strip())
                        if "generated_answer_text" in ans_data and "error" not in ans_data:
                            if ans_data.get("id") is not None:
                                generated_answers.append(ans_data)
                    except json.JSONDecodeError:
                        print(f"Warning: Skipping malformed JSON line {line_num+1}: {line.strip()}")
                        continue
    
    return generated_answers


def main():
    parser = argparse.ArgumentParser(description="Evaluate BrowseComp-ZH predictions using a Judge LLM with multiprocessing.")
    parser.add_argument("--judge_model_name", required=True, help="Name of the Judge LLM.")
    parser.add_argument("--judge_base_url", default=None, help="Optional Base URL for Judge LLM API.")
    parser.add_argument("--judge_api_key", default=None, help="API key for the Judge LLM service (auto-loaded from env if not provided).")
    parser.add_argument("--answers_file", required=True, 
                        help="Path to: (1) a single JSON file, (2) a JSONL file, or (3) a directory containing JSON files.")
    parser.add_argument("--dataset_file", type=str,
                        default=str(EVAL_ROOT / "dataset" / "Browsecomp_zh" / "raw_data" / "browsecomp-zh-decrypted.json"),
                        help="Path to the original JSON dataset file (for questions, reference answers).")
    parser.add_argument("--eval_results_folder", default=str(SCRIPT_DIR / "eval_results"), 
                        help="Folder to store individual evaluation JSON results.")
    parser.add_argument("--judge_max_tokens", type=int, default=5120, help="Max tokens for the judge's response.")
    parser.add_argument("--skip_evaluated", action='store_true', 
                        help="Skip items if an evaluation file already exists.")
    parser.add_argument("--num_workers", type=int, default=multiprocessing.cpu_count(), 
                        help="Number of worker processes.")
    parser.add_argument("--instance_ids_file", type=str, default=None,
                        help="Optional file containing instance IDs to evaluate (one ID per line). If provided, only these IDs will be evaluated.")
    
    args = parser.parse_args()
    
    # Auto-load from environment if not provided via command line
    if not args.judge_api_key:
        args.judge_api_key = os.getenv("OPENAI_API_KEY")
        if not args.judge_api_key:
            print("Error: --judge_api_key is required or OPENAI_API_KEY must be set in environment.")
            return
    
    if not args.judge_base_url:
        args.judge_base_url = os.getenv("OPENAI_BASE_URL")

    # Convert dataset_file to absolute path if relative
    dataset_file = args.dataset_file
    if not os.path.isabs(dataset_file):
        dataset_file = str(SCRIPT_DIR / dataset_file)

    os.makedirs(args.eval_results_folder, exist_ok=True)
    print(f"Evaluation results will be saved to: {args.eval_results_folder}")
    print(f"Using {args.num_workers} worker processes for evaluation.")

    # Load original dataset
    original_data_map = {}
    try:
        original_data_map = load_browsecomp_zh_dataset(dataset_file)
    except FileNotFoundError:
        print(f"Error: Original dataset file not found at {dataset_file}. Exiting.")
        return
    except Exception as e:
        print(f"Error loading dataset: {e}. Exiting.")
        return
    
    if not original_data_map:
        print(f"No data loaded from {dataset_file}. Exiting.")
        return

    print(f"Loaded {len(original_data_map)} items from dataset")

    # Load answers from file or directory
    try:
        generated_answers_to_evaluate = load_answers_from_file_or_directory(args.answers_file)
    except FileNotFoundError as e:
        print(f"Error: {e}. Exiting.")
        return
    except Exception as e:
        print(f"Error loading answers: {e}. Exiting.")
        return

    if not generated_answers_to_evaluate:
        print(f"No valid answers found in {args.answers_file} to evaluate.")
        return
    
    print(f"Loaded {len(generated_answers_to_evaluate)} valid answers to evaluate.")
    
    # Filter by instance IDs file if provided
    if args.instance_ids_file:
        instance_ids_file_path = Path(args.instance_ids_file)
        if not instance_ids_file_path.is_absolute():
            # Try relative to current working directory first, then REPO_ROOT
            if instance_ids_file_path.exists():
                pass  # Use as-is (relative to cwd)
            else:
                instance_ids_file_path = REPO_ROOT / instance_ids_file_path
        
        if instance_ids_file_path.exists():
            with open(instance_ids_file_path, 'r', encoding='utf-8') as f:
                target_ids = set(line.strip() for line in f if line.strip())
            
            print(f"Filtering to {len(target_ids)} IDs from {args.instance_ids_file}")
            original_count = len(generated_answers_to_evaluate)
            generated_answers_to_evaluate = [
                ans for ans in generated_answers_to_evaluate 
                if str(ans.get("id", "")) in target_ids
            ]
            filtered_count = len(generated_answers_to_evaluate)
            print(f"Filtered from {original_count} to {filtered_count} answers matching the ID list")
            
            if not generated_answers_to_evaluate:
                print("No answers match the provided ID list. Exiting.")
                return
        else:
            print(f"Warning: Instance IDs file not found: {instance_ids_file_path}. Proceeding without filtering.")
    
    tasks_to_process = []
    skipped_count = 0
    for ans_data in generated_answers_to_evaluate:
        item_id_str = str(ans_data["id"])
        eval_filepath = os.path.join(args.eval_results_folder, f"{item_id_str}_eval.json")
        
        if args.skip_evaluated and os.path.exists(eval_filepath):
            skipped_count += 1
            continue
        
        args_dict_for_worker = {
            'judge_model_name': args.judge_model_name,
            'judge_base_url': args.judge_base_url,
            'judge_api_key': args.judge_api_key,
            'eval_results_folder': args.eval_results_folder,
            'judge_max_tokens': args.judge_max_tokens,
        }
        tasks_to_process.append((ans_data, original_data_map, args_dict_for_worker))

    if skipped_count > 0:
        print(f"Skipped {skipped_count} already evaluated items (output files exist).")
    
    if not tasks_to_process:
        print("No new items to evaluate.")
        if skipped_count == len(generated_answers_to_evaluate) and skipped_count > 0:
            print("All valid answer items were already evaluated and skipped.")
        return

    print(f"Items to be evaluated in this run: {len(tasks_to_process)}.")

    start_time = time.time()
    all_eval_results_data_from_run = []
    failed_task_count = 0

    with multiprocessing.Pool(processes=args.num_workers) as pool:
        results_from_workers = pool.map(evaluate_single_item_worker, tasks_to_process)
        for res in results_from_workers:
            if res is not None:
                if "error" in res and "evaluation_details" not in res:
                    failed_task_count += 1
                else:
                    all_eval_results_data_from_run.append(res)
            else:
                failed_task_count += 1

    summary_path = os.path.join(args.eval_results_folder, "all_results_summary.json")
    try:
        with open(summary_path, 'w', encoding='utf-8') as f_summary:
            json.dump(all_eval_results_data_from_run, f_summary, ensure_ascii=False, indent=4)
        print(f"Aggregated evaluation results saved to: {summary_path}")
    except Exception as e:
        print(f"Error writing summary file {summary_path}: {e}")

    end_time = time.time()
    print(f"\n--- Evaluation Processing Complete ---")
    print(f"Total time taken for evaluation: {end_time - start_time:.2f} seconds")

    # Calculate aggregate metrics
    total_evaluated_in_run = 0
    correct_count_in_run = 0
    incorrect_count_in_run = 0
    
    for eval_data in all_eval_results_data_from_run:
        if "evaluation_details" not in eval_data:
            if "error" in eval_data and "id" in eval_data:
                print(f"Info: Item {eval_data['id']} had a pre-judge error: {eval_data['error']}")
            continue

        total_evaluated_in_run += 1
        if eval_data.get("is_correct"):
            correct_count_in_run += 1
        elif eval_data.get("is_incorrect"):
            incorrect_count_in_run += 1

    print("\n--- Aggregate Evaluation Statistics (Based on items processed in this run) ---")
    accuracy = None

    if total_evaluated_in_run > 0:
        accuracy = (correct_count_in_run / total_evaluated_in_run) * 100
        print(f"Total items evaluated: {total_evaluated_in_run}")
        print(f"Items judged 'Correct (yes)': {correct_count_in_run}")
        print(f"Items judged 'Incorrect (no)': {incorrect_count_in_run}")
        print(f"Accuracy: {accuracy:.2f}%")
    else:
        print("No items were successfully processed; skipping aggregate metrics calculation.")

    metrics = {
        "total_items_evaluated": total_evaluated_in_run,
        "correct_count": correct_count_in_run,
        "incorrect_count": incorrect_count_in_run,
        "accuracy_percent": round(accuracy, 2) if accuracy is not None else None,
        "failed_task_count": failed_task_count,
        "skipped_count": skipped_count,
    }
    
    print(f"\nAccuracy: {metrics['accuracy_percent']:.2f}%" if metrics['accuracy_percent'] is not None else "Accuracy: N/A")
    
    metrics_path = os.path.join(args.eval_results_folder, "aggregate_metrics.json")
    try:
        with open(metrics_path, 'w', encoding='utf-8') as f_metrics:
            json.dump(metrics, f_metrics, ensure_ascii=False, indent=4)
        print(f"Aggregate metrics saved to: {metrics_path}")
    except Exception as e:
        print(f"Error writing aggregate metrics file {metrics_path}: {e}")

    if failed_task_count > 0:
        print(f"Number of tasks that failed before or during judge evaluation: {failed_task_count}")

    if skipped_count > 0 and len(tasks_to_process) == 0:
        print(f"\nNote: {skipped_count} items were skipped as they were already evaluated. To include them in a full aggregate report, you would need to load and parse their existing evaluation files separately.")


# ──────────────────────────────────────────────────────────────
# Statistics collection (merged from collect_stats.py)
# ──────────────────────────────────────────────────────────────

CONFIDENCE_BINS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]


def _parse_confidence(confidence):
    """Parse confidence to integer (0-100)."""
    if confidence is None:
        return 0
    if isinstance(confidence, (int, float)):
        return int(confidence)
    s = str(confidence).replace('%', '').strip()
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return 0


def _calculate_ece(bin_stats_list, total):
    """Calculate Expected Calibration Error (ECE)."""
    if total == 0:
        return 0.0
    error = 0.0
    for bs in bin_stats_list:
        n = bs['samples']
        if not n:
            continue
        accuracy = bs['correct'] / n
        avg_conf = bs['conf_sum'] / n / 100
        error += (n / total) * abs(accuracy - avg_conf)
    return error * 100


def collect_stats(eval_results_folder: str, output_folder: str | None = None):
    """Collect accuracy and calibration statistics from eval results."""
    folder = Path(eval_results_folder)
    if not folder.exists():
        print(f"Eval results folder not found: {folder}")
        return

    cal = [{'samples': 0, 'correct': 0, 'conf_sum': 0} for _ in CONFIDENCE_BINS]
    correct = wrong = 0

    # Load from summary or individual files
    summary = folder / "all_results_summary.json"
    if summary.exists():
        with open(summary, 'r', encoding='utf-8') as f:
            items = json.load(f)
    else:
        items = []
        for ef in sorted(folder.glob("*_eval.json")):
            with open(ef, 'r', encoding='utf-8') as f:
                items.append(json.load(f))

    if not items:
        print("No evaluation results found.")
        return

    for item in items:
        is_ok = item.get("is_correct", False)
        if isinstance(is_ok, str):
            is_ok = is_ok.lower() in ('yes', 'true', '1')

        conf = None
        if "evaluation_details" in item:
            conf = item["evaluation_details"].get("confidence")
        elif "eval_result" in item and item["eval_result"]:
            er = item["eval_result"][0]
            is_ok = er.get("is_correct", "").lower() == "yes"
            conf = er.get("model_extracted_confidence")
        else:
            conf = item.get("confidence")

        if is_ok:
            correct += 1
        else:
            wrong += 1

        ci = _parse_confidence(conf)
        idx = min(ci // 20, len(CONFIDENCE_BINS) - 1)
        cal[idx]['samples'] += 1
        cal[idx]['conf_sum'] += ci
        if is_ok:
            cal[idx]['correct'] += 1

    total = correct + wrong
    acc = correct / total * 100 if total else 0
    ece = _calculate_ece(cal, total)

    print(f"\n{'='*50}")
    print(f"Statistics ({total} items)")
    print(f"{'='*50}")
    print(f"  Accuracy:          {acc:.2f}%  ({correct}/{total})")
    print(f"  Calibration Error: {ece:.2f}%")

    # Save if output folder provided
    if output_folder:
        out = Path(output_folder)
        out.mkdir(parents=True, exist_ok=True)
        stats_data = {
            "total": total, "correct": correct, "wrong": wrong,
            "accuracy_percent": round(acc, 4),
            "calibration_error_percent": round(ece, 4),
        }
        with open(out / "infer_acc.json", 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, indent=2, ensure_ascii=False)
        # CSV
        with open(out / "infer_acc.csv", 'w', encoding='utf-8') as f:
            f.write("Accuracy (%),Calibration Error (%),Correct,Wrong,Total\n")
            f.write(f"{acc:.4f},{ece:.4f},{correct},{wrong},{total}\n")
        print(f"\n  Saved to: {out / 'infer_acc.json'}, {out / 'infer_acc.csv'}")


if __name__ == "__main__":
    multiprocessing.freeze_support()

    # Check for --stats-only mode before full argparse
    if "--stats-only" in sys.argv:
        import argparse as _ap
        p = _ap.ArgumentParser(description="Collect statistics from existing evaluation results")
        p.add_argument("--stats-only", action="store_true")
        p.add_argument("--eval_results_folder", default=str(SCRIPT_DIR / "eval_results"),
                        help="Eval results folder")
        p.add_argument("--output_path", default=str(SCRIPT_DIR / "stats"),
                        help="Statistics output folder")
        a = p.parse_args()
        collect_stats(a.eval_results_folder, a.output_path)
    else:
        main()

