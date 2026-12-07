import json

from commerce_llm_lab import tasks
from tests.test_qa import make_product


def test_qa_messages_end_with_a_parseable_target():
    item = {"question": "Is it loud?", "answerable": False, "answer": "Not mentioned.", "citations": []}
    messages = tasks.qa_messages(make_product(), item)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "[listing]" in messages[1]["content"] and "Is it loud?" in messages[1]["content"]
    assert tasks.parse_qa(messages[2]["content"]) == {
        "answerable": False,
        "answer": "Not mentioned.",
        "citations": [],
    }
    assert len(tasks.qa_messages(make_product(), item, with_target=False)) == 2


def test_parse_qa_rejects_malformed_output():
    assert tasks.parse_qa("I think it is fine.") is None
    assert tasks.parse_qa(json.dumps({"answerable": "yes", "answer": "a", "citations": []})) is None
    assert tasks.parse_qa(json.dumps({"answerable": True, "answer": "a"})) is None
    assert (
        tasks.parse_qa('```json\n{"answerable": true, "answer": "a", "citations": ["listing"]}\n```')
        is not None
    )


def test_relevance_round_trip_and_bare_labels():
    messages = tasks.relevance_messages("air fryer", make_product(), "exact")
    assert tasks.parse_relevance(messages[-1]["content"]) == "exact"
    assert tasks.parse_relevance("Substitute.") == "substitute"
    assert tasks.parse_relevance('{"label": "great"}') is None
