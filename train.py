"""Train GRPO or SFT from a resolved params file.

The orchestrator wrapper owns the W&B run (``WANDB_*`` env vars). This script
does not set ``run_name``, project, entity, or id. Unknown params fail when
the trainer config is constructed. The final model is saved; there is no
checkpoint selection, matching the paper's sweep-then-evaluate protocol.
``task`` selects the dataset adapter, ``tooluse`` or ``science``. ``eaft_k``
on an SFT run replaces the cross-entropy with the entropy-gated loss.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

from datasets import Dataset, load_from_disk
from transformers import AutoProcessor, AutoTokenizer, ProcessorMixin

from orch.yamlio import load_path
from rls_razor import bird, medcalc, science, tooluse

POPPED = ("method", "task", "model_name", "dtype", "train_data")

_TASKS = {
    "tooluse": (
        tooluse.format_for_grpo,
        tooluse.format_for_sft,
        tooluse.tooluse_reward,
    ),
    "science": (
        science.format_for_grpo,
        science.format_for_sft,
        science.science_reward,
    ),
    "medcalc": (
        None,
        medcalc.format_for_sft_trl,
        None,
    ),
    "bird": (
        None,
        bird.format_for_sft,
        None,
    ),
}

_TOKENIZER_FORMAT_TASKS = {"bird"}


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _isolate_master_port() -> None:
    """Give this job its own torch rendezvous port.

    Colocated vLLM initializes distributed with ``env://``. TRL picks
    ``MASTER_PORT`` from a fixed list starting at 29500, and only checks that
    the port looks free before another job binds it. Jobs that start together
    on one machine therefore all take the same port, and the later ones fail
    with "address already in use". A single-process job does not share a
    rendezvous with anyone, so a port derived from this process is enough.
    """
    world = os.environ.get("WORLD_SIZE", "1").strip()
    if world not in {"", "1"}:
        return
    start = 20000 + (os.getpid() % 20000)
    for port in range(start, start + 32):
        if _port_is_free(port):
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ["MASTER_PORT"] = str(port)
            return
    raise SystemExit(f"no free MASTER_PORT near {start}")


def _cap_logprob_chunks(trainer, chunk_size: int) -> None:
    original = trainer._get_per_token_logps_and_entropies

    def chunked(model, input_ids, attention_mask, logits_to_keep, batch_size=None, **kwargs):
        del batch_size
        return original(model, input_ids, attention_mask, logits_to_keep, chunk_size, **kwargs)

    trainer._get_per_token_logps_and_entropies = chunked


def build_config(params: dict, run_dir: str):
    """Return method, task, model, data, the trainer args, and the popped knobs.

    The knobs are ``logprob_chunk`` and ``eaft_k``. ``eaft_k`` is the top-k of
    the entropy gate; ``None`` keeps standard SFT.
    """
    cfg = dict(params)
    missing = [key for key in (*POPPED, "seed") if key not in cfg]
    if missing:
        raise SystemExit(f"config is missing {', '.join(missing)}")
    method = cfg.pop("method")
    task = cfg.pop("task")
    if task not in _TASKS:
        raise SystemExit(f"unknown task {task!r}")
    model_name = cfg.pop("model_name")
    dtype = cfg.pop("dtype")
    train_data = cfg.pop("train_data")
    logprob_chunk = cfg.pop("logprob_chunk", None)
    if logprob_chunk is not None and (
        isinstance(logprob_chunk, bool) or not isinstance(logprob_chunk, int) or logprob_chunk < 1
    ):
        raise SystemExit(f"logprob_chunk must be a positive integer or null, got {logprob_chunk!r}")
    eaft_k = cfg.pop("eaft_k", None)
    if eaft_k is not None and (isinstance(eaft_k, bool) or not isinstance(eaft_k, int) or eaft_k < 2):
        raise SystemExit(f"eaft_k must be an integer >= 2 or null, got {eaft_k!r}")
    eaft_power = cfg.pop("eaft_power", None)
    if eaft_power is not None:
        if isinstance(eaft_power, bool) or not isinstance(eaft_power, (int, float)) or eaft_power <= 0:
            raise SystemExit(f"eaft_power must be a positive number or null, got {eaft_power!r}")
        if eaft_k is None:
            raise SystemExit("eaft_power requires eaft_k to be set")
        eaft_power = float(eaft_power)
    if eaft_k is not None and method != "sft":
        raise SystemExit("eaft_k is only valid when method is sft")
    if eaft_k is not None and cfg.get("use_liger_kernel"):
        raise SystemExit("eaft_k requires use_liger_kernel: false; Liger skips the logits EAFT needs")
    if eaft_k is not None and cfg.get("loss_type", "nll") != "nll":
        raise SystemExit("eaft_k requires loss_type nll; it replaces the SFT loss itself")
    common = {
        "output_dir": os.path.join(run_dir, "checkpoints"),
        "report_to": "wandb",
        "eval_strategy": "no",
        "save_strategy": "no",
        "model_init_kwargs": {"device_map": {"": 0}, "dtype": dtype},
    }
    if method == "grpo":
        from trl import GRPOConfig

        training_args = GRPOConfig(**cfg, **common)
    elif method == "sft":
        from trl import SFTConfig

        training_args = SFTConfig(**cfg, **common)
    else:
        raise SystemExit(f"unknown method {method!r}")
    return method, task, model_name, train_data, training_args, logprob_chunk, eaft_k, eaft_power


def main() -> None:
    import argparse
    from functools import partial

    parser = argparse.ArgumentParser(description="Train GRPO or SFT from a params file")
    parser.add_argument("--config", type=Path, required=True, help="Resolved params.yaml")
    args = parser.parse_args()
    loaded = load_path(args.config)
    if not isinstance(loaded, dict):
        raise SystemExit(f"{args.config} is not a mapping")
    run_dir = os.environ.get("ORCH_RUN_DIR")
    model_dir = os.environ.get("ORCH_MODEL_DIR")
    if not run_dir or not model_dir:
        raise SystemExit("ORCH_RUN_DIR and ORCH_MODEL_DIR must be set")

    method, task, model_name, train_data, training_args, logprob_chunk, eaft_k, eaft_power = (
        build_config(loaded, run_dir)
    )
    raw_dataset = load_from_disk(train_data)
    if not isinstance(raw_dataset, Dataset):
        raise SystemExit(f"{train_data} is not a datasets.Dataset")
    format_grpo, format_sft, reward_fn = _TASKS[task]
    format_row = format_grpo if method == "grpo" else format_sft
    if format_row is None:
        raise SystemExit(f"task {task!r} does not support method {method!r}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if task in _TOKENIZER_FORMAT_TASKS:
        format_row = partial(format_row, tokenizer=tokenizer)
    train_dataset = raw_dataset.map(format_row, remove_columns=raw_dataset.column_names)

    if method == "grpo":
        from trl import GRPOTrainer

        _isolate_master_port()
        trainer = GRPOTrainer(
            model=model_name,
            reward_funcs=reward_fn,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
        )
        if logprob_chunk is not None:
            _cap_logprob_chunks(trainer, logprob_chunk)
    else:
        from trl import SFTTrainer

        from rls_razor.eaft_loss import eaft_loss

        loss_fn = (
            None
            if eaft_k is None
            else partial(
                eaft_loss,
                k=eaft_k,
                power=1.0 if eaft_power is None else eaft_power,
            )
        )
        trainer = SFTTrainer(
            model=model_name,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            compute_loss_func=loss_fn,
        )
    trainer.train()
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(model_dir)
    try:
        processor = AutoProcessor.from_pretrained(model_name)
    except Exception:
        processor = None
    if isinstance(processor, ProcessorMixin):
        processor.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)


if __name__ == "__main__":
    main()
