"""Science Q&A formatting, the answer check, and the GRPO reward.

Training rows have a system message, a user question, and an ``output_text``
demonstration whose final answer is an A–D letter inside an ``<answer>`` tag.
Eval rows store that letter in ``answer``. The check is the one
``eval_science.py`` scores the test set with, so the reward GRPO optimises is
the metric reported for both methods.
"""

from __future__ import annotations


def extract_xml_answer(text: str) -> str:
    """Text inside the last ``<answer>`` tag, stripped.

    A response with no tag yields the whole text, which does not match a gold
    letter, so that sample scores zero.
    """
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()


def _messages(messages):
    return [{"role": message["role"], "content": message["content"]} for message in messages]


def _gold_letter(output_text: str) -> str:
    letter = extract_xml_answer(output_text)
    if letter not in {"A", "B", "C", "D"}:
        raise ValueError(f"science demonstration has no A-D answer, got {letter!r}")
    return letter


def format_for_sft(row):
    return {
        "prompt": _messages(row["messages"]),
        "completion": [{"role": "assistant", "content": row["output_text"]}],
    }


def format_for_grpo(row):
    # answer is a dataset column, so GRPOTrainer passes it to the reward.
    return {
        "prompt": _messages(row["messages"]),
        "answer": _gold_letter(row["output_text"]),
    }


def science_reward(completions, answer, **kwargs) -> list[float]:
    """Binary exact-match reward. Completions are conversational: one assistant message."""
    return [
        float(extract_xml_answer(completion[0]["content"]) == gold)
        for completion, gold in zip(completions, answer, strict=True)
    ]
