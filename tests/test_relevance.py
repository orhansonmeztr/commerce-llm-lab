import random

from commerce_llm_lab.data import relevance as rel


def make_products():
    products = []
    for cat in ("A", "B"):
        for sub in range(4):
            for i in range(10):
                products.append(
                    {
                        "product_id": f"{cat}{sub}{i}",
                        "category": cat,
                        "subcategory": f"{cat}-type{sub}",
                        "title": "t",
                        "brand": "b",
                        "price_usd": 10,
                        "attributes": {"k": "v"},
                    }
                )
    return products


def test_candidates_cover_own_type_and_negatives_from_both_scopes():
    products = make_products()
    chosen = rel.choose_candidates(random.Random(0), "A-type0", products)
    subs = [p["subcategory"] for p in chosen]
    assert subs.count("A-type0") == 10
    assert sum(1 for p in chosen if p["category"] == "A" and p["subcategory"] != "A-type0") == 5
    assert sum(1 for p in chosen if p["category"] == "B") == 5
    assert len({p["product_id"] for p in chosen}) == 20


def test_labels_must_cover_every_candidate_with_a_known_label():
    cands = [{"product_id": "X1"}, {"product_id": "X2"}]
    assert rel.validate_labels({"X1": "exact", "X2": "irrelevant"}, cands) == []
    assert rel.validate_labels({"X1": "exact"}, cands) != []
    assert rel.validate_labels({"X1": "exact", "X2": "great"}, cands) != []
    assert rel.validate_labels({"X1": "exact", "X2": "exact", "X3": "exact"}, cands) != []


def test_type_split_is_stratified_by_category_and_reproducible():
    types = [(cat, f"{cat}-t{i}") for cat in ("A", "B") for i in range(20)]
    split = rel.split_types(types, seed=1)
    assert split == rel.split_types(types, seed=1)
    for cat in ("A", "B"):
        counts = [v for (c, _), v in split.items() if c == cat]
        assert counts.count("test") == 2 and counts.count("val") == 2 and counts.count("train") == 16
