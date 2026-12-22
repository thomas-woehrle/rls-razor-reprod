"""Extract per-token next-token distributions on supervised completion tokens.

=============================================================================
HANDOFF SUMMARY (for a downstream agent taking over on a free GPU)
=============================================================================
Goal:
  Run a single forward pass of the base model (default:
  ``Qwen/Qwen2.5-1.5B-Instruct``) over the SFT training set (default:
  ``data/tooluse_data/train_data``, 4,046 rows, ~365k completion tokens) and
  save per-token statistics to reproduce Figure 3 ("Gradient Magnitude
  Landscape") of the EAFT paper (arXiv:2601.02151) and qualitatively inspect
  "Confident Conflicts" (low target probability, low entropy).

Why this script was not run yet:
  All 4 GPUs on the original machine were at ~23.1 / 24.6 GB VRAM from active
  training jobs. Move to a machine/GPU with >= 8 GB free VRAM and run:

    uv run python scripts/dump_token_landscape.py \\
      --output output/token_landscape_tooluse_1_5b_base.npz

  Expected runtime: ~1–2 min on an RTX 4500 Ada / similar GPU (batch size 4).
  Use ``--limit 64`` for a quick smoke test before running all 4,046 examples.

Output schema (single self-contained ``.npz``, ~120–150 MB compressed):
  Each row ``i`` (``0 <= i < N``, ``N ~ 365k``) is one supervised completion
  token position, matching TRL ``SFTTrainer`` with ``completion_only_loss: true``.

  - ``example_idx``    (int32,   [N])      Row index in the HF dataset (0..4045)
  - ``comp_pos``       (int16,   [N])      0-based token index inside completion
  - ``target_id``      (int32,   [N])      Gold token ID
  - ``target_prob``    (float32, [N])      Model prob P(y_t | x, y_<t) on gold
  - ``full_entropy``   (float32, [N])      Exact full-vocab Shannon entropy (nats)
  - ``topk_log_probs`` (float16, [N, k])   Full-vocab log-probs of top-k tokens
                                           (descending; default k=100)
  - ``topk_ids``       (int32,   [N, k])   Token IDs of those top-k tokens
  - ``meta_json``      (str scalar)        JSON with model, data, task, k, etc.

Computing top-k' entropy offline for any k' <= k (matches rls_razor/eaft_loss.py):
  ``lp = data["topk_log_probs"][:, :k_prime].astype(np.float32)``
  ``lp = lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)``  # log_softmax
  ``H_k = -(np.exp(lp) * lp).sum(axis=-1)``                      # nats
  ``H_tilde = H_k / np.log(k_prime)``                            # in [0, 1]

  For EAFT Figure 3 (k'=20):
    x = target_prob, y = H_k
    Left  (SFT)  color = 1 - target_prob
    Right (EAFT) color = H_tilde * (1 - target_prob)

Suggested downstream tasks after running this script:
  1. Plot Figure 3 (SFT vs. EAFT gradient magnitude landscape, k'=20).
  2. Filter confident conflicts (e.g. target_prob < 0.05 and H_20 < 0.5) and
     tabulate the most frequent ``(top1_pred -> gold)`` token pairs.
  3. Print context snippets and/or render HTML color-coded completions for
     qualitative inspection (note: ``train_data`` omits ``Thought:`` while the
     prompt asks for it, so check formatting vs. semantic conflicts).
=============================================================================
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from rls_razor import medcalc, science, tooluse

_TASKS = {
    "medcalc": medcalc.format_for_sft,
    "science": science.format_for_sft,
    "tooluse": tooluse.format_for_sft,
}

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _tokenize_examples(
    raw_dataset: Dataset,
    format_fn,
    tokenizer,
    max_length: int,
) -> list[tuple[int, list[int], list[int]]]:
    """Tokenize rows identically to TRL SFTTrainer (completion_only_loss=True).

    Returns a list of ``(example_idx, input_ids, labels)`` tuples where prompt
    tokens have label ``-100`` and completion tokens have their token IDs.
    """
    items: list[tuple[int, list[int], list[int]]] = []
    mismatches = 0
    eos_suffix: str | None = None
    for idx, row in enumerate(raw_dataset):
        formatted = format_fn(row)
        assistant_prefix = formatted.get("assistant_prefix")
        if assistant_prefix:
            if eos_suffix is None:
                marker = "__EOS_PROBE__"
                probe = tokenizer.apply_chat_template(
                    formatted["prompt"] + [{"role": "assistant", "content": marker}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                eos_suffix = probe.split(marker)[-1]
            prompt_base = tokenizer.apply_chat_template(
                formatted["prompt"],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_text = prompt_base + assistant_prefix
            full_text = (
                prompt_text + formatted["completion"][0]["content"] + eos_suffix
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        else:
            prompt_ids = tokenizer.apply_chat_template(
                formatted["prompt"],
                tokenize=True,
                add_generation_prompt=True,
            )["input_ids"]
            full_ids = tokenizer.apply_chat_template(
                formatted["prompt"] + formatted["completion"],
                tokenize=True,
                add_generation_prompt=False,
            )["input_ids"]

        if full_ids[: len(prompt_ids)] != prompt_ids:
            mismatches += 1

        prompt_len = len(prompt_ids)
        if max_length is not None and len(full_ids) > max_length:
            full_ids = full_ids[:max_length]

        labels = [-100] * min(prompt_len, len(full_ids)) + full_ids[prompt_len:]
        if any(lbl != -100 for lbl in labels[1:]):
            items.append((idx, full_ids, labels))

    if mismatches:
        print(
            f"warning: {mismatches}/{len(raw_dataset)} rows had prompt/full prefix mismatch"
        )
    return items


def _collate_right_pad(
    batch: list[tuple[int, list[int], list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for _, ids, _ in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    example_indices: list[int] = []

    for row_i, (ex_idx, ids, lbls) in enumerate(batch):
        seq_len = len(ids)
        example_indices.append(ex_idx)
        input_ids[row_i, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_i, :seq_len] = 1
        labels[row_i, :seq_len] = torch.tensor(lbls, dtype=torch.long)

    return (
        example_indices,
        input_ids.to(device),
        attention_mask.to(device),
        labels.to(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump per-token top-k log-probs and entropy on SFT completion tokens."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HF model name or local checkpoint directory.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/tooluse_data/train_data"),
        help="Path to HF Dataset on disk.",
    )
    parser.add_argument(
        "--task",
        choices=sorted(_TASKS),
        default="tooluse",
        help="Dataset adapter (matches train.py).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .npz file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Number of top next-token log-probs and token IDs to store per token.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Inference batch size (4 uses ~6–8 GB VRAM for a 1.5B model).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=3072,
        help="Max sequence length (3072 matches hparams/sft_tooluse.yaml).",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(_DTYPES),
        default="bfloat16",
        help="Model weight dtype.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device (e.g. cuda:0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of examples (for quick smoke tests).",
    )
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Use np.savez instead of np.savez_compressed (faster write, larger file).",
    )
    args = parser.parse_args()

    if args.top_k < 2:
        raise SystemExit(f"--top-k must be >= 2, got {args.top_k}")

    t0 = time.time()
    raw_dataset = load_from_disk(str(args.data))
    if not isinstance(raw_dataset, Dataset):
        raise SystemExit(f"{args.data} is not a datasets.Dataset")
    if args.limit is not None:
        raw_dataset = raw_dataset.select(range(min(args.limit, len(raw_dataset))))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    print(f"Tokenizing {len(raw_dataset)} examples ({args.task})...")
    items = _tokenize_examples(
        raw_dataset, _TASKS[args.task], tokenizer, max_length=args.max_length
    )
    # Sort by length to minimize right-padding waste; restore example order at save time.
    items.sort(key=lambda item: len(item[1]))

    device = torch.device(args.device)
    print(f"Loading {args.model} ({args.dtype}) on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=_DTYPES[args.dtype],
    ).to(device)
    model.eval()

    example_idx_chunks: list[np.ndarray] = []
    comp_pos_chunks: list[np.ndarray] = []
    target_id_chunks: list[np.ndarray] = []
    target_prob_chunks: list[np.ndarray] = []
    full_entropy_chunks: list[np.ndarray] = []
    topk_log_probs_chunks: list[np.ndarray] = []
    topk_ids_chunks: list[np.ndarray] = []

    total_batches = (len(items) + args.batch_size - 1) // args.batch_size
    total_tokens = 0

    backbone = getattr(model, "model", None)
    lm_head = model.get_output_embeddings()
    use_backbone_slice = (
        backbone is not None
        and lm_head is not None
        and not getattr(model.config, "final_logit_softcapping", None)
    )

    with torch.inference_mode():
        for batch_i in range(total_batches):
            batch = items[batch_i * args.batch_size : (batch_i + 1) * args.batch_size]
            ex_indices, input_ids, attention_mask, labels = _collate_right_pad(
                batch, pad_token_id=pad_token_id, device=device
            )

            shift_labels = labels[:, 1:]
            valid = shift_labels.ne(-100)
            token_labels = shift_labels[valid]
            if token_labels.numel() == 0:
                continue

            # Build per-token (example_idx, comp_pos) aligned with shift_labels[valid].
            valid_cpu = valid.cpu()
            ex_arr: list[int] = []
            pos_arr: list[int] = []
            for row_i, ex_idx in enumerate(ex_indices):
                n_valid = int(valid_cpu[row_i].sum().item())
                if n_valid:
                    ex_arr.extend([ex_idx] * n_valid)
                    pos_arr.extend(range(n_valid))

            if use_backbone_slice:
                hidden = backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).last_hidden_state[:, :-1, :]
                valid_hidden = hidden[valid]
                del hidden
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                valid_logits_all = outputs.logits[:, :-1, :][valid]
                del outputs

            # Compute fp32 log_softmax in chunks to bound peak VRAM on large vocabs.
            n_tok = int(token_labels.numel())
            chunk_size = 1024
            tp_parts: list[np.ndarray] = []
            ent_parts: list[np.ndarray] = []
            tk_lp_parts: list[np.ndarray] = []
            tk_id_parts: list[np.ndarray] = []
            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                if use_backbone_slice:
                    chunk_logits = lm_head(valid_hidden[start:end]).float()
                else:
                    chunk_logits = valid_logits_all[start:end].float()
                chunk_labels = token_labels[start:end]
                log_probs = F.log_softmax(chunk_logits, dim=-1)
                target_log_prob = log_probs.gather(
                    -1, chunk_labels.unsqueeze(-1)
                ).squeeze(-1)
                tp_parts.append(target_log_prob.exp().cpu().numpy().astype(np.float32))
                ent_parts.append(
                    (-(log_probs.exp() * log_probs).sum(dim=-1))
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                topk = log_probs.topk(args.top_k, dim=-1, sorted=True)
                tk_lp_parts.append(topk.values.cpu().numpy().astype(np.float16))
                tk_id_parts.append(topk.indices.cpu().numpy().astype(np.int32))
                del chunk_logits, log_probs, topk

            example_idx_chunks.append(np.asarray(ex_arr, dtype=np.int32))
            comp_pos_chunks.append(np.asarray(pos_arr, dtype=np.int16))
            target_id_chunks.append(token_labels.cpu().numpy().astype(np.int32))
            target_prob_chunks.append(np.concatenate(tp_parts))
            full_entropy_chunks.append(np.concatenate(ent_parts))
            topk_log_probs_chunks.append(np.concatenate(tk_lp_parts, axis=0))
            topk_ids_chunks.append(np.concatenate(tk_id_parts, axis=0))

            total_tokens += int(token_labels.numel())
            if (batch_i + 1) % 100 == 0 or batch_i + 1 == total_batches:
                elapsed = time.time() - t0
                print(
                    f"  batch {batch_i + 1}/{total_batches} "
                    f"({total_tokens:,} tokens, {elapsed:.1f}s)"
                )

    example_idx = np.concatenate(example_idx_chunks)
    comp_pos = np.concatenate(comp_pos_chunks)
    target_id = np.concatenate(target_id_chunks)
    target_prob = np.concatenate(target_prob_chunks)
    full_entropy = np.concatenate(full_entropy_chunks)
    topk_log_probs = np.concatenate(topk_log_probs_chunks, axis=0)
    topk_ids = np.concatenate(topk_ids_chunks, axis=0)

    # Restore dataset row order (stable sort by example_idx, then comp_pos).
    order = np.lexsort((comp_pos, example_idx))
    example_idx = example_idx[order]
    comp_pos = comp_pos[order]
    target_id = target_id[order]
    target_prob = target_prob[order]
    full_entropy = full_entropy[order]
    topk_log_probs = topk_log_probs[order]
    topk_ids = topk_ids[order]

    meta = {
        "model": args.model,
        "data": str(args.data),
        "task": args.task,
        "top_k": args.top_k,
        "max_length": args.max_length,
        "dtype": args.dtype,
        "num_examples": len(items),
        "num_tokens": int(len(example_idx)),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez if args.uncompressed else np.savez_compressed
    save_fn(
        args.output,
        example_idx=example_idx,
        comp_pos=comp_pos,
        target_id=target_id,
        target_prob=target_prob,
        full_entropy=full_entropy,
        topk_log_probs=topk_log_probs,
        topk_ids=topk_ids,
        meta_json=np.asarray(json.dumps(meta)),
    )
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"Saved {len(example_idx):,} tokens from {len(items):,} examples to "
        f"{args.output} ({size_mb:.1f} MB) in {time.time() - t0:.1f}s."
    )


if __name__ == "__main__":
    main()
