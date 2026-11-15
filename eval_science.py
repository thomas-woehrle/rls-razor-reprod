"""Evaluate a model on the science Q&A test set.

The test prompts are already chat messages (system, then user). Accuracy is an
exact match between the letter inside ``<answer>`` and the ``answer`` column,
the same check GRPO trains against.
"""

import argparse
import json
import os

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from rls_razor.science import extract_xml_answer


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a model on the science test set")
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the trained model"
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
        default="data/science_data/eval_data",
        help="Science test set saved with datasets.save_to_disk",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.8,
        help="Fraction of GPU memory vLLM may reserve",
    )
    parser.add_argument(
        "--disable_thinking",
        action="store_true",
        help="Pass enable_thinking=False to the chat template",
    )
    return parser.parse_args()


def load_model_and_tokenizer(model_path, gpu_memory_utilization=0.8):
    """Load model using vLLM and tokenizer from the given path."""
    print(f"Loading model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    llm = LLM(
        model=model_path,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype=torch.bfloat16,  # pyright: ignore[reportArgumentType]
        # Longest eval prompt is under 1k tokens. 4096 covers that plus max_new_tokens.
        max_model_len=4096,
        trust_remote_code=True,
    )
    return llm, tokenizer


def load_test_data(tokenizer, data_dir="data/science_data/eval_data", chat_template_kwargs=None):
    """Load and prepare the science test dataset."""
    data = load_from_disk(data_dir).to_list()  # pyright: ignore[reportAttributeAccessIssue]
    template_kwargs = dict(chat_template_kwargs or {})

    for example in data:
        messages = [
            {"role": message["role"], "content": message["content"]}
            for message in example["prompt"]
        ]
        example["prompt"] = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )

    return data


def generate_responses(llm, tokenizer, prompts, max_new_tokens=2048, temperature=0.0):
    """Generate responses from the model using vLLM."""
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id else None,
    )

    print(f"Generating responses for {len(prompts)} prompts...")
    outputs = llm.generate(prompts, sampling_params)
    return [output.outputs[0].text for output in outputs]


def evaluate_correctness(responses, answers):
    """Exact match of the extracted letter against the gold answer."""
    return [
        1 if extract_xml_answer(response) == answer else 0
        for response, answer in zip(responses, answers)
    ]


def main():
    args = parse_args()

    llm, tokenizer = load_model_and_tokenizer(
        args.model_path, gpu_memory_utilization=args.gpu_memory_utilization
    )
    template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    test_data = load_test_data(tokenizer, args.data_dir, chat_template_kwargs=template_kwargs)

    prompts = [example["prompt"] for example in test_data]
    answers = [example["answer"] for example in test_data]

    responses = generate_responses(
        llm, tokenizer, prompts, args.max_new_tokens, args.temperature
    )

    print("\nEvaluating responses...")
    scores = evaluate_correctness(responses, answers)
    accuracy = np.mean(scores)

    print("\n" + "=" * 60)
    print("Evaluation Results:")
    print(f"  Total samples: {len(scores)}")
    print(f"  Correct: {sum(scores)}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("=" * 60)

    output_dir = args.output_dir if args.output_dir else args.model_path
    os.makedirs(output_dir, exist_ok=True)

    results_to_save = {
        "accuracy": float(accuracy),
        "num_correct": int(sum(scores)),
        "num_total": len(scores),
        "per_sample_scores": scores,
        "config": {
            "model_path": args.model_path,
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
                    "prompt": test_data[i]["prompt"],
                    "response": responses[i],
                    "answer": answers[i],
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
