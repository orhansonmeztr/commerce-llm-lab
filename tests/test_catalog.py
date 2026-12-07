import random

import pytest
import yaml

from commerce_llm_lab.data import catalog
from commerce_llm_lab.data.common import parse_json

with open("configs/data.yaml") as f:
    REVIEW_CFG = yaml.safe_load(f)["reviews"]


@pytest.mark.parametrize(
    "text",
    ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here you go:\n{"a": 1}\nThanks', '```\n{"a": 1}\n```'],
)
def test_parse_json_tolerates_fences_and_surrounding_text(text):
    assert parse_json(text) == {"a": 1}


def test_review_specs_are_reproducible_and_within_config():
    a = catalog.sample_review_specs(random.Random("seed|x"), REVIEW_CFG)
    b = catalog.sample_review_specs(random.Random("seed|x"), REVIEW_CFG)
    assert a == b
    quality, specs = a
    assert quality in REVIEW_CFG["quality_weights"]
    low, high = REVIEW_CFG["count_range"]
    assert low <= len(specs) <= high
    assert all(1 <= s["rating"] <= 5 for s in specs)


def test_terse_reviewers_always_write_short_reviews():
    for i in range(300):
        _, specs = catalog.sample_review_specs(random.Random(i), REVIEW_CFG)
        assert all(s["length"] == "short" for s in specs if "terse" in s["persona"])


def make_page(specs, words=40):
    return {
        "attributes": {f"spec{i}": i for i in range(6)},
        "description": "word " * 100,
        "reviews": [{"rating": s["rating"], "title": "t", "text": "w " * words} for s in specs],
    }


SPECS = [{"rating": 5, "length": "medium"}, {"rating": 2, "length": "medium"}]


def test_valid_product_passes():
    assert catalog.validate_product(make_page(SPECS), SPECS) == []


def test_product_with_wrong_rating_or_count_fails():
    page = make_page(SPECS)
    page["reviews"][1]["rating"] = 4
    assert any("rating" in e for e in catalog.validate_product(page, SPECS))
    assert catalog.validate_product(make_page(SPECS[:1]), SPECS) != []


def test_review_length_is_checked_loosely():
    short = [{"rating": 5, "length": "short"}]
    long = [{"rating": 5, "length": "long"}]
    assert catalog.validate_product(make_page(short, words=55), short) == []
    assert catalog.validate_product(make_page(short, words=80), short) != []
    assert catalog.validate_product(make_page(long, words=50), long) == []
    assert catalog.validate_product(make_page(long, words=20), long) != []


def test_briefs_with_real_brand_or_duplicate_titles_fail():
    ok = {"title": "A", "brand": "Zorvik", "price_usd": 10, "positioning": "p"}
    assert catalog.validate_briefs([ok, {**ok, "title": "B"}], 2) == []
    assert catalog.validate_briefs([ok, {**ok, "title": "B", "brand": "Sony"}], 2) != []
    assert catalog.validate_briefs([ok, {**ok, "title": "a"}], 2) != []


def test_dedupe_drops_exact_and_near_duplicate_titles():
    briefs = [
        {"title": "Zorvik Pro Air Fryer 5 Quart", "subcategory": "air fryer"},
        {"title": "zorvik pro air fryer 5 quart", "subcategory": "toaster"},  # exact, other type
        {"title": "Zorvik Pro Air Fryer 5 Quart Black", "subcategory": "air fryer"},  # near, same type
        {"title": "Kelto Compact Toaster", "subcategory": "toaster"},
    ]
    kept, dropped = catalog.dedupe_briefs(briefs)
    assert [b["title"] for b in kept] == ["Zorvik Pro Air Fryer 5 Quart", "Kelto Compact Toaster"]
    assert len(dropped) == 2
