from commerce_llm_lab import judge
from tests.test_qa import make_product


def scores(**overrides):
    return {**{k: 5 for k in judge.QA_CRITERIA}, "reason": "none", **overrides}


def test_prompts_contain_sources_and_criteria():
    prompt = judge.qa_judge_prompt(make_product(), "Is it loud?", '{"answerable": false}')
    assert "[listing]" in prompt and "Is it loud?" in prompt
    assert all(k in prompt for k in judge.QA_CRITERIA)
    assert all(
        k in judge.summary_judge_prompt(make_product(), "Good [P0001-R01].") for k in judge.SUMMARY_CRITERIA
    )


def test_validate_scores():
    assert judge.validate_scores(scores(), judge.QA_CRITERIA) == []
    assert judge.validate_scores(scores(grounding=6), judge.QA_CRITERIA) != []
    assert judge.validate_scores(scores(grounding="5"), judge.QA_CRITERIA) != []
    assert judge.validate_scores({k: 5 for k in judge.QA_CRITERIA}, judge.QA_CRITERIA) != []  # no reason


def test_mean_scores_and_perfect_share():
    m = judge.mean_scores([scores(), scores(grounding=3)], judge.QA_CRITERIA)
    assert m["grounding"] == 4.0 and m["conciseness"] == 5.0
    assert m["all_5_share"] == 0.5 and m["n"] == 2
