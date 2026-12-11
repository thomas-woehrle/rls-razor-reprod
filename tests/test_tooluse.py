"""Tool-use SFT targets and the Thought: label variant."""

from rls_razor.tooluse import format_for_sft, prefix_thought, with_thought_labels

SEGMENT = (
    ' I need to send a request to set the cookie.\n'
    'Action: sendHttpRequest\n'
    'Action Input: {"method": "GET"}'
)


def test_prefix_thought_labels_the_opening_line_only():
    labeled = prefix_thought(SEGMENT)
    assert labeled.split("\n")[0] == "Thought: I need to send a request to set the cookie."
    assert "Action: sendHttpRequest" in labeled
    assert prefix_thought(labeled) == labeled


def test_with_thought_labels_keeps_the_answer_and_labels_every_segment():
    row = {
        "prompt": "Question: set a cookie",
        "golden_answer": [{"Action": "sendHttpRequest", "Action_Input": "{}"}],
        "golden_response": [SEGMENT, " The cookie was set.\nAction: getClientRequestData"],
    }
    labeled = with_thought_labels(row)
    assert labeled["golden_answer"] == row["golden_answer"]
    assert labeled["prompt"] == row["prompt"]
    completion = format_for_sft(labeled)["completion"][0]["content"]
    assert completion.startswith("Thought: I need to send a request")
    assert "\nThought: The cookie was set." in completion
