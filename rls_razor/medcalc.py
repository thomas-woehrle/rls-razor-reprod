"""MedCalc-Bench SFT formatting matching Lin et al. (2025/2026), Appendix Table 4.

Paper: "SFT Doesn't Always Hurt General Capabilities: Revisiting Domain-Specific
Fine-Tuning in LLMs" (arXiv:2509.20758, ICLR 2026).

Each MedCalc-Bench row provides ``Patient Note``, ``Question``,
``Ground Truth Explanation`` (step-by-step CoT rationale), and
``Ground Truth Answer`` (final answer without units). Following Table 4 of the
paper, the entire explanation is placed inside ``<think>...</think>`` and the
final answer is wrapped as JSON inside ``<answer>...</answer>``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

SYSTEM_PROMPT = (
    "You are a helpful assistant. You first think about the reasoning process "
    "in the mind and then provide the user with the answer."
)

USER_TEMPLATE = """You are a helpful assistant for calculating a score for a given patient note. Please think step-by-step to solve the question and then generate the required score.
Here is the patient note:
{note}
Here is the task:
{question}
Please show your entire reasoning process in a single <think> </think> block (do not open or close the tag more than once). Your final response must be in JSON format within <answer> </answer> tags. For example,
<think>
[entire reasoning process here]
</think>

<answer>
{{"answer": str(short and direct answer of the question)}}
</answer>"""

ASSISTANT_PREFIX = "Let me solve this step by step.\n<think>\n"


def format_for_sft(row):
    """Format a MedCalc-Bench row into conversational prompt/completion messages.

    Matches Appendix Table 4 of Lin et al. (2025/2026): masks the assistant
    prefill ``Let me solve this step by step.\\n<think>\\n`` as part of the
    prompt, followed by ``Ground Truth Explanation``, ``</think>``, and
    ``<answer>\\n{"answer": ...}\\n</answer>`` as supervised completion tokens.
    """
    note = "" if row["Patient Note"] is None else str(row["Patient Note"])
    question = "" if row["Question"] is None else str(row["Question"])
    explanation = (
        ""
        if row["Ground Truth Explanation"] is None
        else str(row["Ground Truth Explanation"]).strip()
    )
    answer = (
        ""
        if row["Ground Truth Answer"] is None
        else str(row["Ground Truth Answer"]).strip()
    )

    answer_json = json.dumps({"answer": answer})
    completion_text = (
        f"{explanation}\n</think>\n\n"
        f"<answer>\n{answer_json}\n</answer>"
    )

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(note=note, question=question),
            },
        ],
        "assistant_prefix": ASSISTANT_PREFIX,
        "completion": [{"role": "assistant", "content": completion_text}],
    }


def format_for_sft_trl(row):
    """TRL SFTTrainer-compatible conversational format (no extra prefix key).

    Places ``<think>...</think>`` and ``<answer>...</answer>`` directly inside
    the assistant message so Qwen2.5, Qwen3, and Gemma3 render consistently
    under ``apply_chat_template`` with ``completion_only_loss=True``.
    """
    note = "" if row["Patient Note"] is None else str(row["Patient Note"])
    question = "" if row["Question"] is None else str(row["Question"])
    explanation = (
        ""
        if row["Ground Truth Explanation"] is None
        else str(row["Ground Truth Explanation"]).strip()
    )
    answer = (
        ""
        if row["Ground Truth Answer"] is None
        else str(row["Ground Truth Answer"]).strip()
    )

    answer_json = json.dumps({"answer": answer})
    completion_text = (
        f"<think>\n{explanation}\n</think>\n\n"
        f"<answer>\n{answer_json}\n</answer>"
    )

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(note=note, question=question),
            },
        ],
        "completion": [{"role": "assistant", "content": completion_text}],
    }


def format_prompt_messages(row) -> list[dict[str, str]]:
    """Build system + user chat messages for MedCalc-Bench inference/eval."""
    note = "" if row["Patient Note"] is None else str(row["Patient Note"])
    question = "" if row["Question"] is None else str(row["Question"])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(note=note, question=question),
        },
    ]


def extract_medcalc_answer(text: str) -> str:
    """Extract the final answer string from ``<answer>{"answer": ...}</answer>``."""
    match = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    body = match[-1].strip() if match else text.strip()

    # Try parsing JSON {"answer": "..."} inside <answer>.
    json_match = re.search(r"\{[^{}]*\}", body, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "answer" in obj and obj["answer"] is not None:
                return str(obj["answer"]).strip()
        except json.JSONDecodeError:
            pass
        # Fallback for single-quoted dict-like outputs
        kv = re.search(r"""["']answer["']\s*:\s*["']([^"']+)["']""", json_match.group(0))
        if kv:
            return kv.group(1).strip()

    return body


def _parse_date(text: str) -> datetime | None:
    cleaned = text.strip()
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", cleaned)
    if m:
        mo, dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000 if yr < 50 else 1900
        try:
            return datetime(yr, mo, dy)
        except ValueError:
            return None
    return None


def _parse_weeks_days(text: str) -> tuple[int, int] | None:
    wk = re.search(r"(\d+)\s*weeks?", text, flags=re.IGNORECASE)
    dy = re.search(r"(\d+)\s*days?", text, flags=re.IGNORECASE)
    if wk or dy:
        return (int(wk.group(1)) if wk else 0, int(dy.group(1)) if dy else 0)
    return None


def _parse_float(text: str) -> float | None:
    cleaned = text.strip().replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        pass
    m = re.search(r"[-+]?\d*\.?\d+", cleaned)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            return None
    return None


def medcalc_is_correct(
    response: str,
    ground_truth: str,
    lower_limit: str,
    upper_limit: str,
    output_type: str,
) -> bool:
    """Evaluate a MedCalc-Bench prediction following Khandekar et al. (2024)."""
    pred = extract_medcalc_answer(response)
    gt = str(ground_truth).strip()
    if not pred:
        return False

    # Date outputs (e.g. '09/23/2014')
    if output_type == "date":
        p_dt = _parse_date(pred)
        g_dt = _parse_date(gt)
        if p_dt is not None and g_dt is not None:
            return p_dt.date() == g_dt.date()
        return pred == gt

    # Gestational age outputs (e.g. "('0 weeks', '6 days')")
    if "week" in gt.lower():
        p_wd = _parse_weeks_days(pred)
        g_wd = _parse_weeks_days(gt)
        if p_wd is not None and g_wd is not None:
            return p_wd == g_wd
        return pred == gt

    # Numeric outputs (decimal with ±5% [lower_limit, upper_limit] or integer exact match)
    p_val = _parse_float(pred)
    lo_val = _parse_float(str(lower_limit))
    hi_val = _parse_float(str(upper_limit))
    if p_val is not None and lo_val is not None and hi_val is not None:
        return (lo_val - 1e-6) <= p_val <= (hi_val + 1e-6)

    return pred.lower() == gt.lower()
