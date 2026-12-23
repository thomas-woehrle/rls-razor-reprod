"""Prepare BIRD training and mini-dev evaluation datasets on disk.

Downloads:
  - HF ``birdsql/bird23-train-filtered`` (~6.6k rows)
  - HF ``birdsql/bird_mini_dev`` (``mini_dev_sqlite`` split, 500 rows)
  - Official BIRD ``train.zip`` and ``dev.zip`` SQLite databases (if not already present)

Serializes each SQLite database with ``rls_razor.bird.serialize_sqlite_schema``
and formats every prompt with the shared ``rls_razor.bird.format_prompt``.
Training rows exceeding ``--max_length`` tokens under the target tokenizer are
filtered out (reporting exact counts); eval rows are never filtered.

Usage:
    .venv/bin/python scripts/prepare_bird_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

from rls_razor.bird import (
    download_bird_databases_hf,
    format_for_sft,
    format_prompt,
    serialize_sqlite_schema,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare BIRD train/eval datasets")
    parser.add_argument("--out_dir", type=Path, default=Path("data/bird"))
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B-Thinking-2507")
    parser.add_argument("--sample_rows", type=int, default=2)
    parser.add_argument("--max_cell_chars", type=int, default=100)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--skip_download", action="store_true")
    return parser.parse_args()


def _build_schema_cache(
    db_root: Path,
    db_ids: set[str],
    *,
    sample_rows: int,
    max_cell_chars: int,
) -> dict[str, str]:
    cache: dict[str, str] = {}
    missing: list[str] = []
    for db_id in sorted(db_ids):
        candidates = [db_root / db_id / f"{db_id}.sqlite", db_root / f"{db_id}.sqlite"]
        db_path = next((p for p in candidates if p.exists()), None)
        if db_path is None:
            missing.append(db_id)
            continue
        cache[db_id] = serialize_sqlite_schema(
            db_path, sample_rows=sample_rows, max_cell_chars=max_cell_chars
        )
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} SQLite DB(s) under {db_root}: {missing[:10]}"
        )
    return cache


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    train_db_dir = out_dir / "train_databases"
    dev_db_dir = out_dir / "dev_databases"

    if not args.skip_download:
        download_bird_databases_hf("train", train_db_dir)
        download_bird_databases_hf("dev", dev_db_dir)

    print("Loading BIRD datasets from Hugging Face...")
    raw_train = load_dataset("birdsql/bird23-train-filtered", split="train")
    raw_eval = load_dataset("birdsql/bird_mini_dev", split="mini_dev_sqlite")

    print("Serializing SQLite schemas...")
    train_schemas = _build_schema_cache(
        train_db_dir,
        set(raw_train["db_id"]),
        sample_rows=args.sample_rows,
        max_cell_chars=args.max_cell_chars,
    )
    eval_schemas = _build_schema_cache(
        dev_db_dir,
        set(raw_eval["db_id"]),
        sample_rows=args.sample_rows,
        max_cell_chars=args.max_cell_chars,
    )

    print(f"Loading tokenizer {args.model_name} to measure sequence lengths...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_rows = []
    train_lengths = []
    dropped = 0
    for row in raw_train:
        db_id = row["db_id"]
        user_prompt = format_prompt(train_schemas[db_id], row["evidence"], row["question"])
        item = {
            "db_id": db_id,
            "question": row["question"],
            "evidence": row["evidence"] or "",
            "sql": row["SQL"],
            "user_prompt": user_prompt,
        }
        sft_pair = format_for_sft(item, tokenizer)
        tok_len = len(tokenizer(sft_pair["prompt"] + sft_pair["completion"], add_special_tokens=False)["input_ids"])
        train_lengths.append(tok_len)
        if tok_len > args.max_length:
            dropped += 1
            continue
        item["token_len"] = tok_len
        train_rows.append(item)

    arr = np.array(train_lengths)
    print(
        f"Train token lengths (all {len(arr)} rows): "
        f"p50={np.percentile(arr, 50):.0f}, p90={np.percentile(arr, 90):.0f}, "
        f"p99={np.percentile(arr, 99):.0f}, max={arr.max()}"
    )
    print(f"Filtered train rows > {args.max_length} tokens: dropped {dropped}/{len(arr)}, kept {len(train_rows)}")

    eval_rows = []
    eval_prompt_lengths = []
    for i, row in enumerate(raw_eval):
        db_id = row["db_id"]
        user_prompt = format_prompt(eval_schemas[db_id], row["evidence"], row["question"])
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_len = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        eval_prompt_lengths.append(prompt_len)
        eval_rows.append(
            {
                "question_id": str(row.get("question_id", i)),
                "db_id": db_id,
                "question": row["question"],
                "evidence": row["evidence"] or "",
                "sql": row["SQL"],
                "difficulty": row.get("difficulty", ""),
                "user_prompt": user_prompt,
                "prompt_token_len": prompt_len,
            }
        )

    earr = np.array(eval_prompt_lengths)
    print(
        f"Eval prompt token lengths ({len(earr)} rows): "
        f"p50={np.percentile(earr, 50):.0f}, p90={np.percentile(earr, 90):.0f}, "
        f"p99={np.percentile(earr, 99):.0f}, max={earr.max()}"
    )

    train_out = out_dir / "train_data"
    eval_out = out_dir / "eval_data"
    Dataset.from_list(train_rows).save_to_disk(str(train_out))
    Dataset.from_list(eval_rows).save_to_disk(str(eval_out))
    print(f"Saved train dataset ({len(train_rows)} rows) -> {train_out}")
    print(f"Saved eval dataset ({len(eval_rows)} rows) -> {eval_out}")


if __name__ == "__main__":
    main()
