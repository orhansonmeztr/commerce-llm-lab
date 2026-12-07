"""Grounded product Q&A and review summaries, with a self-consistency check.

For each product, one annotation call writes questions of code-chosen types together with answers and
citations, plus a review summary. A second, independent call answers the same questions without seeing
the first answers. An item is kept only when both calls agree on answerability and their citations overlap.

Sources are shown to models in one fixed format (`format_sources`), which is also the input format for
fine-tuning. Citation ids are "listing" for the product page and review ids such as "P0001-R03".
"""

from __future__ import annotations

import random
import re
from typing import Any

LISTING_ID = "listing"

ANSWERABLE_RULE = (
    '"answerable" is true when the sources answer the question fully or partly; it is false only when the '
    "sources contain nothing relevant to the question."
)

QUESTION_TYPES = {
    "listing": 'answerable from the product listing alone (attributes or description); cite "listing"',
    "reviews": "answerable only from what reviewers report (experience, durability, real-world use); cite the "
    "review ids used",
    "mixed": 'needs both the listing and at least one review; cite "listing" and the review ids',
    "opinion": "asks what customers think overall about one aspect; the answer summarizes several reviews and "
    "cites them",
    "conflict": "about a point where a review disagrees with the listing; the answer states both sides and "
    'cites "listing" and the review',
    "unanswerable": "a realistic shopper question about a topic the sources say NOTHING about, not even "
    "indirectly (if the listing names a color, do not ask about colors); the answer says the information is "
    "not available",
}


def format_sources(product: dict) -> str:
    attrs = "\n".join(f"- {k}: {v}" for k, v in product["attributes"].items())
    reviews = "\n\n".join(
        f"[{r['review_id']}] Rating {r['rating']}/5. {r['title']}\n{r['text']}" for r in product["reviews"]
    )
    return f"""[{LISTING_ID}]
Title: {product["title"]}
Brand: {product["brand"]}
Price: {product["price_usd"]} USD
Category: {product["category"]} > {product["subcategory"]}
Attributes:
{attrs}
Description: {product["description"]}

Customer reviews:

{reviews}"""


def source_ids(product: dict) -> set[str]:
    return {LISTING_ID} | {r["review_id"] for r in product["reviews"]}


def choose_question_types(rng: random.Random, product: dict) -> list[str]:
    """Six question types per product. Conflict questions need a review that contradicts the listing."""
    has_conflict = any("contradicts_listing" in s["noise"] for s in product["gen_meta"]["review_specs"])
    types = ["listing", "reviews", "mixed", "unanswerable", "opinion"]
    types.append("conflict" if has_conflict else rng.choice(["listing", "unanswerable", "mixed"]))
    if len(product["reviews"]) < 3:  # too few reviews for an overall opinion
        types[types.index("opinion")] = "unanswerable"
    rng.shuffle(types)
    return types


# --- Annotation: questions, answers and a review summary ----------------------------------------------


def annotation_prompt(product: dict, types: list[str]) -> str:
    lines = "\n".join(f"{i + 1}. {t}: {QUESTION_TYPES[t]}" for i, t in enumerate(types))
    return f"""You create training data for a shopping assistant that answers ONLY from the sources below.

SOURCES
{format_sources(product)}

TASK 1. Write {len(types)} customer questions about this product, in this order, one per type:
{lines}

Questions sound like real shoppers: varied wording, sometimes informal, sometimes about their own situation.
Do not copy phrases from the sources into the question.

For each question write the ideal answer:
- Use only the sources. Never add outside knowledge or guesses.
- Be direct and helpful, 1-4 sentences. Say when reviewers disagree or when only one reviewer reports
  something.
- "citations" lists the source ids the answer relies on ("{LISTING_ID}" or review ids like
  "{product["reviews"][0]["review_id"]}").
- {ANSWERABLE_RULE}

TASK 2. Write a review summary for a shopper: 50-120 words, covering what reviewers like and dislike and how
consistent they are. Put a citation after each claim, like [{product["reviews"][0]["review_id"]}].

Return only JSON:
{{"qa": [{{"type": "...", "question": "...", "answerable": true, "answer": "...", "citations": ["..."]}}],
  "summary": "..."}}"""


def validate_annotation(value: Any, product: dict, types: list[str]) -> list[str]:
    if not isinstance(value, dict) or not isinstance(value.get("qa"), list):
        return ["expected an object with a qa list"]
    qa = value["qa"]
    if len(qa) != len(types):
        return [f"expected {len(types)} qa items, got {len(qa)}"]
    ids, errors = source_ids(product), []
    for i, (item, t) in enumerate(zip(qa, types)):
        errors += [f"qa {i}: {e}" for e in validate_answer(item, ids)]
        if not isinstance(item, dict):
            continue
        if item.get("type") != t:
            errors.append(f"qa {i}: type {item.get('type')!r} != {t!r}")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            errors.append(f"qa {i}: missing question")
        cites = set(item.get("citations") or [])
        reviews_cited = bool(cites - {LISTING_ID})
        if t == "unanswerable" and item.get("answerable") is not False:
            errors.append(f"qa {i}: unanswerable question marked answerable")
        if t != "unanswerable" and item.get("answerable") is not True:
            errors.append(f"qa {i}: {t} question marked unanswerable")
        if t == "listing" and LISTING_ID not in cites:
            errors.append(f"qa {i}: listing question does not cite the listing")
        if t in ("reviews", "opinion") and not reviews_cited:
            errors.append(f"qa {i}: {t} question cites no review")
        if t in ("mixed", "conflict") and not (LISTING_ID in cites and reviews_cited):
            errors.append(f"qa {i}: {t} question must cite the listing and a review")
    summary = value.get("summary")
    if not isinstance(summary, str) or not 30 <= len(summary.split()) <= 180:
        errors.append("summary must be 30-180 words")
    elif not any(f"[{r['review_id']}]" in summary for r in product["reviews"]):
        errors.append("summary has no review citation")
    elif unknown := [c for c in cited_in_text(summary) if c not in ids]:
        errors.append(f"summary cites unknown ids {unknown}")
    return errors


def validate_answer(item: Any, ids: set[str]) -> list[str]:
    """Checks shared by annotation answers and verification answers."""
    if not isinstance(item, dict):
        return ["not an object"]
    errors = []
    if not isinstance(item.get("answerable"), bool):
        errors.append("answerable must be true or false")
    if not isinstance(item.get("answer"), str) or not item["answer"].strip():
        errors.append("missing answer")
    cites = item.get("citations")
    if not isinstance(cites, list) or not all(isinstance(c, str) for c in cites):
        errors.append("citations must be a list of ids")
    else:
        if unknown := [c for c in cites if c not in ids]:
            errors.append(f"unknown citation ids {unknown}")
        if item.get("answerable") is True and not cites:
            errors.append("answerable answer without citations")
    return errors


def cited_in_text(text: str) -> list[str]:
    return re.findall(r"\[([A-Za-z0-9-]+)\]", text)


# --- Verification: an independent second answer -------------------------------------------------------


def verification_prompt(product: dict, questions: list[str]) -> str:
    numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    return f"""You are a shopping assistant. Answer each customer question using ONLY the sources below.
If the sources do not answer a question, say so. {ANSWERABLE_RULE}

SOURCES
{format_sources(product)}

QUESTIONS
{numbered}

For each question return "answerable" (true/false), "answer" (1-4 sentences) and "citations" (the source ids
the answer relies on: "{LISTING_ID}" or review ids).

Return only JSON: {{"answers": [{{"answerable": true, "answer": "...", "citations": ["..."]}}]}}
with exactly {len(questions)} answers, in the same order."""


def validate_verification(value: Any, product: dict, n: int) -> list[str]:
    if not isinstance(value, dict) or not isinstance(value.get("answers"), list):
        return ["expected an object with an answers list"]
    if len(value["answers"]) != n:
        return [f"expected {n} answers, got {len(value['answers'])}"]
    ids = source_ids(product)
    return [f"answer {i}: {e}" for i, a in enumerate(value["answers"]) for e in validate_answer(a, ids)]


def agrees(item: dict, check: dict) -> bool:
    """Both answers agree on answerability, and answerable ones share at least one citation."""
    if item["answerable"] != check["answerable"]:
        return False
    return not item["answerable"] or bool(set(item["citations"]) & set(check["citations"]))
