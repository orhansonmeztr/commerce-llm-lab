import json

from commerce_llm_lab.data import preferences as pref
from tests.test_qa import make_product

IDS = {"listing", "P0001-R01", "P0001-R02"}
REF_ANS = {"answerable": True}
REF_UNANS = {"answerable": False}


def qa(answerable=True, answer="It is 5 qt.", citations=("listing",)):
    return json.dumps({"answerable": answerable, "answer": answer, "citations": list(citations)})


def test_qa_checks():
    assert pref.check_qa(qa(), REF_ANS, IDS) == []
    assert pref.check_qa("nope", REF_ANS, IDS) == ["invalid JSON"]
    assert "empty answer" in pref.check_qa(qa(False, "", ()), REF_UNANS, IDS)
    assert any("invented" in p for p in pref.check_qa(qa(citations=["P0001-R09"]), REF_ANS, IDS))
    assert "wrong answerability decision" in pref.check_qa(qa(), REF_UNANS, IDS)
    assert "answer without citations" in pref.check_qa(qa(citations=()), REF_ANS, IDS)


def test_summary_checks():
    good = "Reviewers like the size [P0001-R01] but one found it loud [P0001-R02]. " + "word " * 30
    assert pref.check_summary(good, IDS) == []
    assert "no citations" in pref.check_summary("word " * 40, IDS)
    assert any("invented" in p for p in pref.check_summary(good + " [P0001-R07]", IDS))
    assert any("words" in p for p in pref.check_summary("Short [P0001-R01].", IDS))


def test_prompts_and_validation():
    prompt = pref.summary_ranking_prompt(make_product(), ["s1", "s2", "s3"])
    assert "CANDIDATE C" in prompt and "rating_counts" in prompt
    assert "CANDIDATE B" in pref.qa_ranking_prompt(make_product(), "Q?", ["a", "b"])
    ok = {"A": {"score": 5, "problems": "none"}, "B": {"score": 2, "problems": "x"}}
    assert pref.validate_ranking(ok, 2) == []
    assert pref.validate_ranking({"A": {"score": 5}}, 2) != []


def test_pick_pair_needs_a_good_chosen_and_a_gap():
    assert pref.pick_pair([5, 3, 0, 4]) == (0, 2)
    assert pref.pick_pair([3, 2, 1]) is None  # nothing good enough
    assert pref.pick_pair([5, 5, 5]) is None  # no gap
