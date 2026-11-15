"""Science formatting and the shared answer check."""

import pytest

from rls_razor.science import (
    extract_xml_answer,
    format_for_grpo,
    format_for_sft,
    science_reward,
)

SYSTEM = "Reply with <answer>."
QUESTION = "What is 2+2?\nA: 4\nB: 5\nC: 6\nD: 7"
TRACE = "<reasoning>\nFour.\n</reasoning>\n<answer>\nA\n</answer>"


def _row():
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": QUESTION},
        ],
        "output_text": TRACE,
    }


def test_sft_keeps_the_chat_and_the_demonstration():
    formatted = format_for_sft(_row())
    assert formatted["prompt"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
    ]
    assert formatted["completion"] == [{"role": "assistant", "content": TRACE}]


def test_grpo_passes_the_gold_letter():
    formatted = format_for_grpo(_row())
    assert formatted["prompt"][0]["role"] == "system"
    assert formatted["answer"] == "A"


def test_grpo_rejects_a_demonstration_without_a_letter():
    row = _row()
    row["output_text"] = "<reasoning>\nno letter\n</reasoning>"
    with pytest.raises(ValueError):
        format_for_grpo(row)


def test_reward_matches_the_eval_check():
    gold = ["A"]
    correct = [[{"role": "assistant", "content": "working...\n<answer>\nA\n</answer>"}]]
    wrong = [[{"role": "assistant", "content": "<answer>B</answer>"}]]
    missing = [[{"role": "assistant", "content": "I think it is A"}]]
    assert science_reward(correct, gold) == [1.0]
    assert science_reward(wrong, gold) == [0.0]
    assert science_reward(missing, gold) == [0.0]
    assert extract_xml_answer(correct[0][0]["content"]) == "A"
