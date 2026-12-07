import json

import pytest

from commerce_llm_lab.metrics import qa_metrics, rater_agreement, relevance_metrics, spearman


def out(answerable, citations):
    return json.dumps({"answerable": answerable, "answer": "a", "citations": citations})


REFS = {
    "q1": {"type": "listing", "answerable": True, "citations": ["listing"]},
    "q2": {"type": "reviews", "answerable": True, "citations": ["R1", "R2"]},
    "q3": {"type": "unanswerable", "answerable": False, "citations": []},
    "q4": {"type": "unanswerable", "answerable": False, "citations": []},
}
IDS = {i: {"listing", "R1", "R2"} for i in REFS}


def test_perfect_outputs_score_one():
    outputs = {"q1": out(True, ["listing"]), "q2": out(True, ["R1", "R2"]), "q3": out(False, []),
               "q4": out(False, [])}  # fmt: skip
    m = qa_metrics(outputs, REFS, IDS)
    assert m["json_valid"] == m["answerable_accuracy"] == m["citation_f1"] == m["refusal_f1"] == 1.0
    assert m["invented_citation_rate"] == 0.0
    assert m["empty_answer_rate"] == 0.0


def test_qa_errors_are_counted():
    outputs = {
        "q1": "not json",  # invalid output counts as a wrong answerability decision
        "q2": out(True, ["R1", "R9"]),  # one correct citation, one invented
        "q3": out(True, ["listing"]),  # failed to refuse
        "q4": out(False, []),
    }
    m = qa_metrics(outputs, REFS, IDS)
    assert m["json_valid"] == 0.75
    assert m["answerable_accuracy"] == 0.5
    assert m["refusal_precision"] == 1.0 and m["refusal_recall"] == 0.5
    assert m["citation_precision"] == 0.5 and m["citation_recall"] == 0.5
    assert m["invented_citation_rate"] == pytest.approx(1 / 3, abs=1e-3)


def test_relevance_accuracy_and_macro_f1():
    refs = {"a": "exact", "b": "substitute", "c": "irrelevant", "d": "irrelevant"}
    outputs = {"a": '{"label": "exact"}', "b": '{"label": "exact"}', "c": "irrelevant", "d": "oops"}
    m = relevance_metrics(outputs, refs)
    assert m["accuracy"] == 0.5
    assert m["parse_rate"] == 0.75
    assert m["per_label"]["exact"]["precision"] == 0.5
    assert m["per_label"]["substitute"]["recall"] == 0.0
    assert m["per_label"]["complement"]["support"] == 0


def test_agreement_is_perfect_for_identical_raters():
    a = [5, 4, 3, 1, 2, 5]
    m = rater_agreement(a, a)
    assert m["exact"] == m["within_1"] == m["spearman"] == m["qwk"] == 1.0


def test_agreement_penalizes_far_disagreements_more():
    a = [5, 5, 4, 1, 2, 3]
    near = rater_agreement(a, [4, 5, 4, 2, 2, 3])
    far = rater_agreement(a, [1, 5, 4, 5, 2, 3])
    assert near["qwk"] > far["qwk"]
    assert near["within_1"] == 1.0 and far["within_1"] < 1.0


def test_spearman_handles_ties_and_reversal():
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2, 2], [1, 1, 2, 2]) == pytest.approx(1.0)


def test_empty_answers_are_counted():
    outputs = {"q1": out(True, ["listing"]), "q2": out(True, ["R1"]),
               "q3": json.dumps({"answerable": False, "answer": " ", "citations": []}), "q4": out(False, [])}  # fmt: skip
    assert qa_metrics(outputs, REFS, IDS)["empty_answer_rate"] == 0.25


def test_ndcg():
    from commerce_llm_lab.metrics import mean_ndcg, ndcg_at_k

    assert ndcg_at_k([3, 2, 1], [3, 2, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([1, 2, 3], [3, 2, 0]) < 1.0
    assert ndcg_at_k([1, 2], [0, 0]) == 0.0
    assert mean_ndcg({"q": [(0.9, "exact"), (0.1, "irrelevant")]}) == pytest.approx(1.0)
