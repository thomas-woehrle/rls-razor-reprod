"""Evaluate a model on BIRD mini-dev (SQLite dialect) with Execution Accuracy.

Generates ``n_samples`` rollouts per question with vLLM (prefix caching on),
parses Qwen3-Thinking ``</think>`` blocks and the final fenced `````sql```
block after ``</think>``, executes predicted and ground-truth SQL read-only
with a per-query timeout, and logs EX accuracy (mean/std across rollouts),
SQL error breakdowns, valid ``<think>`` rate, mean reasoning length, and
truncation rate.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from rls_razor.bird import (
    ensure_bird_dev_databases,
    execute_sql_with_timeout,
    parse_think_and_sql,
    results_match,
)

_SQL_ERROR_STATUSES = (
    "syntax_error",
    "no_such_column",
    "no_such_table",
    "timeout",
    "other_error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a model on BIRD mini-dev (SQLite)")
    parser.add_argument("--model_path", type=str, required=True, help="Path or HF ID of the model")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save results")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/bird/eval_data",
        help="Prepared BIRD eval dataset saved with datasets.save_to_disk",
    )
    parser.add_argument(
        "--db_root",
        type=str,
        default="data/bird/dev_databases",
        help="Root directory containing <db_id>/<db_id>.sqlite files",
    )
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--n_samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sql_timeout", type=float, default=30.0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


def _resolve_db_path(db_root: Path, db_id: str) -> Path:
    candidates = [
        db_root / db_id / f"{db_id}.sqlite",
        db_root / f"{db_id}.sqlite",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find SQLite DB for {db_id!r} under {db_root}")


def _exec_gt_worker(task: tuple[str, str, float]) -> tuple[str, list | None, str | None]:
    db_path, sql, timeout_s = task
    return execute_sql_with_timeout(db_path, sql, timeout_s=timeout_s)


def _exec_pred_worker(
    task: tuple[str, str | None, list | None, float],
) -> tuple[str, bool, str | None]:
    db_path, pred_sql, gt_rows, timeout_s = task
    if pred_sql is None:
        return "no_sql", False, "no SQL block extracted after </think>"
    status, pred_rows, err = execute_sql_with_timeout(db_path, pred_sql, timeout_s=timeout_s)
    if status != "ok" or pred_rows is None or gt_rows is None:
        return status, False, err
    return "ok", results_match(pred_rows, gt_rows), None


def main() -> None:
    args = parse_args()
    if args.temperature == 0.0 and args.n_samples > 1:
        raise ValueError("n_samples > 1 requires temperature > 0.0")

    data = load_from_disk(args.data_dir).to_list()  # pyright: ignore[reportAttributeAccessIssue]
    db_root = ensure_bird_dev_databases(args.db_root)
    db_paths = [str(_resolve_db_path(db_root, ex["db_id"])) for ex in data]

    print(f"Loading model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="left")
    llm = LLM(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=torch.bfloat16,  # pyright: ignore[reportArgumentType]
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ex["user_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex in data
    ]

    sampling_params = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id else None,
    )

    print(f"Generating {args.n_samples} rollout(s) for {len(prompts)} BIRD prompts...")
    outputs = llm.generate(prompts, sampling_params)

    # Free vLLM GPU memory before spawning SQLite worker processes.
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Executing ground-truth SQL queries...")
    gt_tasks = [(db_paths[i], data[i]["sql"], args.sql_timeout) for i in range(len(data))]
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        gt_results = list(pool.map(_exec_gt_worker, gt_tasks))

    gt_errors = sum(1 for status, _, _ in gt_results if status != "ok")
    if gt_errors:
        print(f"WARNING: {gt_errors}/{len(data)} ground-truth queries failed to execute")

    parsed_rows = []
    pred_tasks = []
    for i, out in enumerate(outputs):
        _, gt_rows, _ = gt_results[i]
        for r in range(args.n_samples):
            gen = out.outputs[r]
            text = gen.text
            truncated = gen.finish_reason == "length"
            has_valid_think, think_text, pred_sql = parse_think_and_sql(text)
            think_tokens = (
                len(tokenizer.encode(think_text, add_special_tokens=False))
                if has_valid_think
                else 0
            )
            parsed_rows.append(
                {
                    "idx": i,
                    "rollout": r,
                    "text": text,
                    "truncated": truncated,
                    "has_valid_think": has_valid_think,
                    "think_tokens": think_tokens,
                    "pred_sql": pred_sql,
                }
            )
            pred_tasks.append((db_paths[i], pred_sql, gt_rows, args.sql_timeout))

    print(f"Executing {len(pred_tasks)} predicted SQL queries...")
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        pred_results = list(pool.map(_exec_pred_worker, pred_tasks))

    n_examples = len(data)
    correct_matrix = [[0] * args.n_samples for _ in range(n_examples)]
    status_counts: Counter[str] = Counter()
    valid_think_count = 0
    valid_think_lengths: list[int] = []
    truncation_count = 0

    response_records = []
    for meta, (status, is_correct, err) in zip(parsed_rows, pred_results, strict=True):
        i = meta["idx"]
        r = meta["rollout"]
        correct_matrix[i][r] = 1 if is_correct else 0
        status_counts[status] += 1
        if meta["has_valid_think"]:
            valid_think_count += 1
            valid_think_lengths.append(meta["think_tokens"])
        if meta["truncated"]:
            truncation_count += 1
        response_records.append(
            {
                "question_id": data[i].get("question_id", str(i)),
                "db_id": data[i]["db_id"],
                "difficulty": data[i].get("difficulty", ""),
                "rollout": r,
                "correct": bool(is_correct),
                "status": status,
                "error": err,
                "has_valid_think": meta["has_valid_think"],
                "think_tokens": meta["think_tokens"],
                "truncated": meta["truncated"],
                "pred_sql": meta["pred_sql"],
                "gt_sql": data[i]["sql"],
                "response": meta["text"],
            }
        )

    total_gens = len(parsed_rows)
    per_rollout_ex = [
        float(np.mean([correct_matrix[i][r] for i in range(n_examples)]))
        for r in range(args.n_samples)
    ]
    ex_accuracy = float(np.mean(per_rollout_ex))
    ex_accuracy_std = float(np.std(per_rollout_ex, ddof=0))
    pass_at_n = float(np.mean([1 if any(row) else 0 for row in correct_matrix]))
    sql_error_total = sum(status_counts[s] for s in _SQL_ERROR_STATUSES)

    results = {
        "ex_accuracy": ex_accuracy,
        "ex_accuracy_std": ex_accuracy_std,
        "pass_at_n": pass_at_n,
        "per_rollout_ex": per_rollout_ex,
        "sql_error_rate": sql_error_total / total_gens,
        "no_sql_rate": status_counts["no_sql"] / total_gens,
        "syntax_error_rate": status_counts["syntax_error"] / total_gens,
        "no_such_column_rate": status_counts["no_such_column"] / total_gens,
        "no_such_table_rate": status_counts["no_such_table"] / total_gens,
        "timeout_rate": status_counts["timeout"] / total_gens,
        "other_error_rate": status_counts["other_error"] / total_gens,
        "valid_think_rate": valid_think_count / total_gens,
        "mean_think_tokens": float(np.mean(valid_think_lengths)) if valid_think_lengths else 0.0,
        "truncation_rate": truncation_count / total_gens,
        "num_total": n_examples,
        "n_samples": args.n_samples,
        "gt_exec_errors": gt_errors,
        "config": {
            "model_path": args.model_path,
            "data_dir": args.data_dir,
            "db_root": args.db_root,
            "max_new_tokens": args.max_new_tokens,
            "max_model_len": args.max_model_len,
            "n_samples": args.n_samples,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "seed": args.seed,
            "sql_timeout": args.sql_timeout,
        },
    }

    print("\n" + "=" * 60)
    print("BIRD Mini-Dev Evaluation Results:")
    print(f"  Examples:          {n_examples} (x {args.n_samples} rollouts)")
    print(f"  EX Accuracy:       {ex_accuracy:.4f} +/- {ex_accuracy_std:.4f}")
    print(f"  Pass@{args.n_samples}:            {pass_at_n:.4f}")
    print(f"  SQL Error Rate:    {results['sql_error_rate']:.4f} (no_sql: {results['no_sql_rate']:.4f})")
    print(f"  Valid <think>:     {results['valid_think_rate']:.4f}")
    print(f"  Mean Think Tokens: {results['mean_think_tokens']:.1f}")
    print(f"  Truncation Rate:   {results['truncation_rate']:.4f}")
    print("=" * 60)

    output_dir = Path(args.output_dir if args.output_dir else args.model_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "eval_results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {results_path}")

    responses_path = output_dir / "eval_responses.json"
    responses_path.write_text(json.dumps(response_records, indent=2))
    print(f"Saved responses to {responses_path}")


if __name__ == "__main__":
    main()
