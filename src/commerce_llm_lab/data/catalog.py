"""Synthetic product catalog with reviews.

Generation has three steps: product types per category, product briefs per type, and a full product page
with reviews per brief. The code, not the model, decides the review count, the ratings, lengths, personas
and noise, so the distribution is controlled and reproducible from the seed.
"""

from __future__ import annotations

import random
import re
from typing import Any

PRICE_TIERS = ["budget", "budget", "budget", "mid-range", "mid-range", "mid-range", "mid-range", "premium"]
# Validation is looser than the requested ranges; models miss word counts by a few words.
MAX_SHORT_WORDS, MIN_LONG_WORDS = 60, 45
LENGTH_WORDS = {"short": "5-30 words", "medium": "30-90 words", "long": "90-200 words"}

# Real brands the model must not use. The catalog is fictional, and reviews must never be about real companies.
REAL_BRANDS = {
    "adidas", "amazon", "anker", "apple", "asus", "bose", "braun", "breville", "canon", "cuisinart", "dell",
    "dewalt", "dyson", "garmin", "google", "hasbro", "hp", "ikea", "jbl", "kitchenaid", "lego", "lenovo",
    "logitech", "loreal", "l'oreal", "makita", "mattel", "microsoft", "nike", "ninja", "nintendo", "olay",
    "oral-b", "panasonic", "philips", "puma", "purina", "razer", "samsung", "sennheiser", "sony", "the north face",
    "under armour", "vitamix", "whirlpool", "xiaomi", "yeti",
}  # fmt: skip


# --- Step 1: product types per category ---------------------------------------------------------------


def subcategory_prompt(category: str, n: int) -> str:
    return f"""You are building the catalog of a fictional general online store.
List {n} distinct, specific product types sold in the category "{category}".
Use concrete product types a shopper would search for (for example "air fryer", not "appliances").
The types must not overlap. Return only a JSON list of {n} strings."""


def validate_subcategories(value: Any, n: int) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        return ["expected a list of non-empty strings"]
    if len(value) != n:
        return [f"expected {n} items, got {len(value)}"]
    if len({v.strip().lower() for v in value}) != n:
        return ["duplicate product types"]
    return []


# --- Step 2: product briefs per product type ----------------------------------------------------------


def brief_prompt(category: str, subcategory: str, tiers: list[str]) -> str:
    lines = "\n".join(f"{i + 1}. {tier}" for i, tier in enumerate(tiers))
    return f"""You are building the catalog of a fictional online store.
Create {len(tiers)} distinct products of the type "{subcategory}" (category "{category}").
Product i must have the price tier given in this list:
{lines}

Rules:
- Every brand is invented and must not be a real company or a near-copy of one.
- Products differ in features, target user and price. Titles read like real store listings.
- price_usd is a realistic price for the tier.

Return only a JSON list of {len(tiers)} objects with keys "title", "brand", "price_usd" (number) and
"positioning" (one sentence: who it is for and what makes it different)."""


def validate_briefs(value: Any, n: int) -> list[str]:
    if not isinstance(value, list) or len(value) != n:
        return [f"expected a list of {n} objects"]
    errors = []
    for i, b in enumerate(value):
        if not isinstance(b, dict):
            errors.append(f"item {i} is not an object")
            continue
        for key in ("title", "brand", "positioning"):
            if not isinstance(b.get(key), str) or not b[key].strip():
                errors.append(f"item {i}: missing {key}")
        if not isinstance(b.get("price_usd"), (int, float)) or b["price_usd"] <= 0:
            errors.append(f"item {i}: bad price_usd")
        if isinstance(b.get("brand"), str) and is_real_brand(b["brand"]):
            errors.append(f"item {i}: real brand {b['brand']!r}")
    titles = [normalize(b.get("title", "")) for b in value if isinstance(b, dict)]
    if len(set(titles)) != len(titles):
        errors.append("duplicate titles")
    return errors


# --- Step 3: product page and reviews -----------------------------------------------------------------


def sample_review_specs(rng: random.Random, cfg: dict) -> tuple[str, list[dict]]:
    """Draw a latent quality level and one spec (rating, length, persona, noise) per review."""
    qualities = list(cfg["quality_weights"])
    quality = rng.choices(qualities, weights=[cfg["quality_weights"][q] for q in qualities])[0]
    lengths = list(cfg["length_weights"])
    low, high = cfg["count_range"]
    specs = []
    for _ in range(rng.randint(low, high)):
        rating = rng.choices([1, 2, 3, 4, 5], weights=cfg["rating_weights"][quality])[0]
        length = rng.choices(lengths, weights=[cfg["length_weights"][x] for x in lengths])[0]
        persona = rng.choice(cfg["personas"])
        if "terse" in persona:  # a terse reviewer cannot write a long review
            length = "short"
        noise = sorted(k for k, p in cfg["noise"].items() if rng.random() < p)
        specs.append({"rating": rating, "length": length, "persona": persona, "noise": noise})
    return quality, specs


NOISE_TEXT = {
    "typos": "has a few typos and casual punctuation",
    "off_topic": "is mostly about shipping, packaging or the seller rather than the product",
    "contradicts_listing": "claims something about a spec that disagrees with the product page "
    "(the reviewer measured or experienced something different)",
    "mentions_unlisted_detail": "mentions one concrete detail that is not on the product page",
}


def product_prompt(category: str, subcategory: str, brief: dict, specs: list[dict]) -> str:
    review_lines = []
    for i, s in enumerate(specs, 1):
        extra = "; ".join(NOISE_TEXT[n] for n in s["noise"])
        line = f"{i}. rating {s['rating']}, {LENGTH_WORDS[s['length']]}, reviewer: {s['persona']}"
        review_lines.append(line + (f"; the review {extra}" if extra else ""))
    reviews = "\n".join(review_lines)
    return f"""You are writing one product page and its customer reviews for a fictional online store.

Product type: {subcategory} (category "{category}")
Title: {brief["title"]}
Brand (invented): {brief["brand"]}
Price: {brief["price_usd"]} USD
Positioning: {brief["positioning"]}

Write:
1. "attributes": an object with 6-12 concrete specs (with units where it makes sense), consistent with the
   title and price.
2. "description": a store description of 80-150 words. It must not contradict the attributes.
3. "reviews": exactly {len(specs)} reviews, in this order, each matching its line below:
{reviews}

Reviews must sound like different real people: vary vocabulary, structure and focus. Do not start several
reviews the same way. Do not mention that the store or brand is fictional. Each review has "rating"
(the exact number given), "title" and "text".

Return only JSON with keys "title", "brand", "price_usd", "attributes", "description", "reviews"."""


def validate_product(value: Any, specs: list[dict]) -> list[str]:
    if not isinstance(value, dict):
        return ["expected an object"]
    errors = []
    attrs = value.get("attributes")
    if not isinstance(attrs, dict) or not 5 <= len(attrs) <= 15:
        errors.append("attributes must be an object with 5-15 entries")
    desc = value.get("description")
    if not isinstance(desc, str) or not 50 <= word_count(desc) <= 220:
        errors.append("description must be 50-220 words")
    reviews = value.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != len(specs):
        return errors + [f"expected {len(specs)} reviews"]
    for i, (review, spec) in enumerate(zip(reviews, specs)):
        if not isinstance(review, dict):
            errors.append(f"review {i}: not an object")
            continue
        if review.get("rating") != spec["rating"]:
            errors.append(f"review {i}: rating {review.get('rating')} != {spec['rating']}")
        text = review.get("text")
        if not isinstance(text, str) or not text.strip() or not isinstance(review.get("title"), str):
            errors.append(f"review {i}: missing title or text")
            continue
        words = word_count(text)
        if spec["length"] == "short" and words > MAX_SHORT_WORDS:
            errors.append(f"review {i}: short review has {words} words")
        if spec["length"] == "long" and words < MIN_LONG_WORDS:
            errors.append(f"review {i}: long review has {words} words")
    return errors


def build_product(product_id: str, category: str, subcategory: str, brief: dict, page: dict, quality: str,
                  specs: list[dict]) -> dict:  # fmt: skip
    return {
        "product_id": product_id,
        "category": category,
        "subcategory": subcategory,
        "title": brief["title"],
        "brand": brief["brand"],
        "price_usd": brief["price_usd"],
        "attributes": page["attributes"],
        "description": page["description"],
        "reviews": [
            {
                "review_id": f"{product_id}-R{j:02d}",
                "rating": r["rating"],
                "title": r["title"],
                "text": r["text"],
            }
            for j, r in enumerate(page["reviews"], 1)
        ],
        # Generation metadata for analysis only. It must never be shown to a model.
        "gen_meta": {"quality": quality, "review_specs": specs, "positioning": brief["positioning"]},
    }


# --- Filters ------------------------------------------------------------------------------------------


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def word_count(text: str) -> int:
    return len(text.split())


def is_real_brand(brand: str) -> bool:
    return normalize(brand) in {normalize(b) for b in REAL_BRANDS}


def jaccard(a: str, b: str) -> float:
    sa, sb = set(normalize(a).split()), set(normalize(b).split())
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def dedupe_briefs(briefs: list[dict], threshold: float = 0.8) -> tuple[list[dict], list[dict]]:
    """Drop briefs whose title repeats one seen before: exactly anywhere, or nearly within the same type."""
    kept, dropped, seen = [], [], set()
    for b in briefs:
        key = normalize(b["title"])
        same_type = [k for k in kept if k["subcategory"] == b["subcategory"]]
        if key in seen or any(jaccard(b["title"], k["title"]) >= threshold for k in same_type):
            dropped.append(b)
            continue
        seen.add(key)
        kept.append(b)
    return kept, dropped
