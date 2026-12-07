import random

from commerce_llm_lab.data import qa


def make_product(n_reviews=4, conflict=False):
    specs = [{"noise": ["contradicts_listing"] if conflict and i == 0 else []} for i in range(n_reviews)]
    return {
        "product_id": "P0001",
        "title": "Zorvik Air Fryer",
        "brand": "Zorvik",
        "price_usd": 59.0,
        "category": "Kitchen & Dining",
        "subcategory": "air fryer",
        "attributes": {"capacity": "5 qt", "power": "1500 W"},
        "description": "A compact air fryer.",
        "reviews": [
            {"review_id": f"P0001-R{i + 1:02d}", "rating": 4, "title": "ok", "text": "Works well."}
            for i in range(n_reviews)
        ],
        "gen_meta": {"review_specs": specs},
    }


def test_sources_show_every_citation_id():
    text = qa.format_sources(make_product())
    assert "[listing]" in text
    assert all(f"[P0001-R0{i}]" in text for i in range(1, 5))


def test_conflict_questions_only_when_a_review_contradicts_the_listing():
    for seed in range(50):
        assert "conflict" not in qa.choose_question_types(random.Random(seed), make_product())
        assert "conflict" in qa.choose_question_types(random.Random(seed), make_product(conflict=True))


def test_no_opinion_question_with_fewer_than_three_reviews():
    for seed in range(50):
        types = qa.choose_question_types(random.Random(seed), make_product(n_reviews=2))
        assert "opinion" not in types and len(types) == 6


def item(t, answerable=True, citations=("listing",)):
    return {
        "type": t,
        "question": "q?",
        "answerable": answerable,
        "answer": "a",
        "citations": list(citations),
    }


GOOD = {
    "qa": [
        item("listing"),
        item("reviews", citations=["P0001-R01"]),
        item("mixed", citations=["listing", "P0001-R02"]),
        item("unanswerable", answerable=False, citations=[]),
    ],
    "summary": "Reviewers like it [P0001-R01] and find it easy to use [P0001-R02]. " + "word " * 30,
}
TYPES = ["listing", "reviews", "mixed", "unanswerable"]


def test_valid_annotation_passes():
    assert qa.validate_annotation(GOOD, make_product(), TYPES) == []


def test_annotation_checks_citations_and_answerability():
    product = make_product()
    bad_cite = {**GOOD, "qa": [item("listing", citations=["P0001-R99"])] + GOOD["qa"][1:]}
    assert any("unknown" in e for e in qa.validate_annotation(bad_cite, product, TYPES))

    reviews_without_review = {**GOOD, "qa": [GOOD["qa"][0], item("reviews")] + GOOD["qa"][2:]}
    assert any("cites no review" in e for e in qa.validate_annotation(reviews_without_review, product, TYPES))

    answered_unanswerable = {**GOOD, "qa": GOOD["qa"][:3] + [item("unanswerable")]}
    assert any(
        "marked answerable" in e for e in qa.validate_annotation(answered_unanswerable, product, TYPES)
    )

    bad_summary = {**GOOD, "summary": "Good [P0001-R07]. " + "word " * 40}
    assert qa.validate_annotation(bad_summary, product, TYPES) != []


def test_agreement_needs_same_answerability_and_a_shared_citation():
    a = item("reviews", citations=["P0001-R01", "P0001-R02"])
    assert qa.agrees(a, {"answerable": True, "citations": ["P0001-R02"]})
    assert not qa.agrees(a, {"answerable": True, "citations": ["listing"]})
    assert not qa.agrees(a, {"answerable": False, "citations": []})
    none = item("unanswerable", answerable=False, citations=[])
    assert qa.agrees(none, {"answerable": False, "citations": []})
