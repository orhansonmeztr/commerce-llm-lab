"""Prompt formats for the three tasks, shared by fine-tuning, baselines, evaluation and serving.

Every task is a chat: a fixed system prompt, a user message with the sources and the request, and the
assistant target. Q&A and relevance targets are JSON, so outputs can be parsed and scored automatically.
"""

from __future__ import annotations

import json
from typing import Any

from commerce_llm_lab.data.common import parse_json
from commerce_llm_lab.data.qa import format_sources
from commerce_llm_lab.data.relevance import LABELS, product_card

SYSTEM = (
    "You are the shopping assistant of an online store. Use only the sources you are given. "
    "Never invent facts. If the sources do not answer something, say so."
)

QA_INSTRUCTION = (
    'Answer the customer question from the sources. Return only JSON: {"answerable": true or false, '
    '"answer": "...", "citations": ["listing" and/or review ids]}. "answerable" is false only when the '
    "sources contain nothing relevant to the question."
)

SUMMARY_INSTRUCTION = (
    "Summarize the customer reviews for a shopper in 50-120 words: what reviewers like and dislike and how "
    "consistent they are. Put the review id in brackets after each claim, like [P0001-R03]."
)

RELEVANCE_INSTRUCTION = (
    "Grade how well the product matches the search query. Labels: exact (matches every stated constraint), "
    "substitute (same need, misses a stated constraint), complement (does not match but is used together "
    'with what the query asks for), irrelevant. Return only JSON: {"label": "..."}.'
)


def _chat(user: str, target: str | None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def qa_messages(product: dict, item: dict, with_target: bool = True) -> list[dict]:
    user = f"SOURCES\n{format_sources(product)}\n\nQUESTION\n{item['question']}\n\n{QA_INSTRUCTION}"
    target = {"answerable": item["answerable"], "answer": item["answer"], "citations": item["citations"]}
    return _chat(user, json.dumps(target, ensure_ascii=False) if with_target else None)


def summary_messages(product: dict, summary: str | None = None) -> list[dict]:
    user = f"SOURCES\n{format_sources(product)}\n\n{SUMMARY_INSTRUCTION}"
    return _chat(user, summary)


def relevance_messages(query: str, product: dict, label: str | None = None) -> list[dict]:
    user = f"QUERY\n{query}\n\nPRODUCT\n{product_card(product)}\n\n{RELEVANCE_INSTRUCTION}"
    return _chat(user, json.dumps({"label": label}) if label is not None else None)


def parse_qa(text: str) -> dict | None:
    """Parse a Q&A output; None when it is not valid JSON with the expected keys and types."""
    try:
        value: Any = parse_json(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("answerable"), bool):
        return None
    cites = value.get("citations")
    if not isinstance(value.get("answer"), str) or not isinstance(cites, list):
        return None
    return {
        "answerable": value["answerable"],
        "answer": value["answer"],
        "citations": [str(c) for c in cites],
    }


def parse_relevance(text: str) -> str | None:
    try:
        value: Any = parse_json(text)
    except (json.JSONDecodeError, ValueError):
        value = None
    if isinstance(value, dict) and value.get("label") in LABELS:
        return value["label"]
    words = text.strip().lower().split()  # tolerate a bare label
    return words[0].strip('".,') if words and words[0].strip('".,') in LABELS else None
