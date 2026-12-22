"""Evaluate a model on the MedCalc-Bench v1.0 test set.

Generates responses with vLLM using the Table 4 prompt template from
Lin et al. (2025/2026) and scores accuracy following Khandekar et al. (2024):
  - decimal outputs: within [Lower Limit, Upper Limit] (+/-5% tolerance)
  - integer / date / gestational-age outputs: normalized exact match
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from rls_razor.medcalc import (
    extract_medcalc_answer,
    format_prompt_messages,
    medcalc_is_correct,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a model on MedCalc-Bench")
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path or HF ID of the model"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save evaluation results (defaults to model_path)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0 for greedy)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/medcalc_v1_0/eval_data",
        help="MedCalc test set saved with datasets.save_to_disk",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.85,
        help="Fraction of GPU memory vLLM may reserve",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=6144,
        help="Maximum total sequence length (prompt + completion) for vLLM",
    )
    return parser.parse_args()


def load_model_and_tokenizer(model_path, gpu_memory_utilization=0.85, max_model_len=6144):
    print(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    llm = LLM(
        model=model_path,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype=torch.bfloat16,  # pyright: ignore[reportArgumentType]
        max_model_len=max_model_len,
        trust_remote_code=True,
    )
    return llm, tokenizer


def load_test_data(tokenizer, data_dir="data/medcalc_v1_0/eval_data"):
    data = load_from_disk(data_dir).to_list()  # pyright: ignore[reportAttributeAccessIssue]
    for example in data:
        messages = format_prompt_messages(example)
        example["rendered_prompt"] = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return data


def generate_responses(llm, tokenizer, prompts, max_new_tokens=2048, temperature=0.0):
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id else None,
    )
    print(f"Generating responses for {len(prompts)} prompts...")
    outputs = llm.generate(prompts, sampling_params)
    return [output.outputs[0].text for output in outputs]


def main():
    args = parse_args()
    llm, tokenizer = load_model_and_tokenizer(
        args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    test_data = load_test_data(tokenizer, args.data_dir)
    prompts = [example["rendered_prompt"] for example in test_data]

    responses = generate_responses(
        llm, tokenizer, prompts, args.max_new_tokens, args.temperature
    )

    print("\nEvaluating responses...")
    scores = [
        1
        if medcalc_is_correct(
            response=resp,
            ground_truth=ex["Ground Truth Answer"],
            lower_limit=ex["Lower Limit"],
            upper_limit=ex["Upper Limit"],
            output_type=ex["Output Type"],
        )
        else 0
        for resp, ex in zip(responses, test_data, strict=True)
    ]
    accuracy = float(np.mean(scores))

    print("\n" + "=" * 60)
    print("MedCalc-Bench Evaluation Results:")
    print(f"  Total samples: {len(scores)}")
    print(f"  Correct: {sum(scores)}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("=" * 60)

    output_dir = args.output_dir if args.output_dir else args.model_path
    os.makedirs(output_dir, exist_ok=True)

    results_to_save = {
        "accuracy": accuracy,
        "num_correct": int(sum(scores)),
        "num_total": len(scores),
        "per_sample_scores": scores,
        "config": {
            "model_path": args.model_path,
            "data_dir": args.data_dir,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
        },
    }
    output_path = os.path.join(output_dir, "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results_to_save, f, indent=2)
    print(f"\nSaved results to {output_path}")

    responses_path = os.path.join(output_dir, "eval_responses.json")
    with open(responses_path, "w") as f:
        json.dump(
            [
                {
                    "row_number": test_data[i]["Row Number"],
                    "calculator": test_data[i]["Calculator Name"],
                    "output_type": test_data[i]["Output Type"],
                    "response": responses[i],
                    "extracted_answer": extract_medcalc_answer(responses[i]),
                    "ground_truth": test_data[i]["Ground Truth Answer"],
                    "lower_limit": test_data[i]["Lower Limit"],
                    "upper_limit": test_data[i]["Upper Limit"],
                    "correct": bool(scores[i]),
                }
                for i in range(len(responses))
            ],
            f,
            indent=2,
        )
    print(f"Saved responses to {responses_path}")


if __name__ == "__main__":
    main()
