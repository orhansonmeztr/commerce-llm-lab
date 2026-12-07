"""Search queries with graded query-product relevance labels.

Queries are written per product type. Each query gets a fixed candidate set: the products of its own type,
some products of other types in the same category, and some from other categories. Every candidate set is
labeled twice by independent calls; only labels both calls agree on are kept.

Labels follow the usual e-commerce scheme:
- exact: the product matches the query, including every constraint the query states
- substitute: the product meets the same need but misses some stated constraint
- complement: the product does not meet the query but is typically bought or used with what it asks for
- irrelevant: none of the above
"""

from __future__ import annotations

import random
from typing import Any

LABELS = ("exact", "substitute", "complement", "irrelevant")

QUERY_TYPES = {
    "broad": "a short, generic query for this product type (2-4 words)",
    "attribute": "asks for one or two specific attributes (size, material, power, feature)",
    "use_case": "describes the shopper's situation or purpose instead of product specs",
    "budget": "includes a price limit or asks for something cheap or premium",
    "misspelled": "a realistic query with a typo or sloppy spelling",
}


def product_card(product: dict, max_attributes: int = 4) -> str:
    attrs = "; ".join(f"{k}: {v}" for k, v in list(product["attributes"].items())[:max_attributes])
    return f"{product['title']} | {product['brand']} | ${product['price_usd']} | {product['subcategory']} | {attrs}"


# --- Queries -------------------------------------------------------------------------------------------


def query_prompt(category: str, subcategory: str, products: list[dict]) -> str:
    cards = "\n".join(f"- {product_card(p)}" for p in products)
    types = "\n".join(f"{i + 1}. {t}: {d}" for i, (t, d) in enumerate(QUERY_TYPES.items()))
    return f"""You write search queries that shoppers type into an online store's search box.

Product type: {subcategory} (category "{category}")
Products of this type in the store:
{cards}

Write {len(QUERY_TYPES)} queries for this product type, one per kind, in this order:
{types}

Queries should be realistic and varied. A query should match some of the products above but usually not
all of them. Do not copy full product titles. Use no brand names.

Return only a JSON list of {len(QUERY_TYPES)} strings."""


def validate_queries(value: Any) -> list[str]:
    n = len(QUERY_TYPES)
    if not isinstance(value, list) or len(value) != n:
        return [f"expected a list of {n} strings"]
    if not all(isinstance(q, str) and 1 <= len(q.split()) <= 20 for q in value):
        return ["each query must be a string of 1-20 words"]
    if len({q.strip().lower() for q in value}) != n:
        return ["duplicate queries"]
    return []


# --- Candidates and labels -----------------------------------------------------------------------------


def choose_candidates(rng: random.Random, subcategory: str, products: list[dict], n_same_category: int = 5,
                      n_other: int = 5) -> list[dict]:  # fmt: skip
    """All products of the query's type, plus products of other types in the same and in other categories."""
    own = [p for p in products if p["subcategory"] == subcategory]
    category = own[0]["category"]
    same_cat = [p for p in products if p["category"] == category and p["subcategory"] != subcategory]
    other = [p for p in products if p["category"] != category]
    chosen = own + rng.sample(same_cat, min(n_same_category, len(same_cat)))
    chosen += rng.sample(other, min(n_other, len(other)))
    rng.shuffle(chosen)
    return chosen


def label_prompt(query: str, candidates: list[dict]) -> str:
    cards = "\n".join(f"[{p['product_id']}] {product_card(p)}" for p in candidates)
    return f"""Grade how well each product matches a shopper's search query in an online store.

Query: "{query}"

Labels:
- exact: the product matches the query, including every constraint the query states (type, attributes,
  price limit, purpose)
- substitute: the product meets the same need but misses at least one stated constraint
- complement: the product does not meet the query but is typically bought or used together with what the
  query asks for
- irrelevant: none of the above

Products:
{cards}

Judge only from the information shown. Return only JSON mapping every product id to one label, e.g.
{{"{candidates[0]["product_id"]}": "substitute", ...}}"""


def validate_labels(value: Any, candidates: list[dict]) -> list[str]:
    if not isinstance(value, dict):
        return ["expected an object mapping product ids to labels"]
    ids = {p["product_id"] for p in candidates}
    errors = []
    if missing := ids - set(value):
        errors.append(f"missing ids {sorted(missing)[:5]}")
    if extra := set(value) - ids:
        errors.append(f"unknown ids {sorted(extra)[:5]}")
    if bad := {v for v in value.values() if v not in LABELS}:
        errors.append(f"invalid labels {sorted(map(str, bad))[:5]}")
    return errors


def split_types(subcategories: list[tuple[str, str]], seed: int, fractions=(0.8, 0.1, 0.1)) -> dict:
    """Assign each product type to train/val/test, stratified by category, so similar queries never leak."""
    by_cat: dict[str, list[str]] = {}
    for cat, sub in subcategories:
        by_cat.setdefault(cat, []).append(sub)
    split = {}
    for cat, subs in sorted(by_cat.items()):
        subs = sorted(subs)
        random.Random(f"{seed}|relevance-split|{cat}").shuffle(subs)
        n_val = max(1, round(len(subs) * fractions[1]))
        n_test = max(1, round(len(subs) * fractions[2]))
        for i, sub in enumerate(subs):
            split[(cat, sub)] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split
