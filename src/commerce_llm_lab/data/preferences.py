"""Preference pairs for DPO: automatic checks plus a listwise ranking by an open-weight model.

Each prompt has several sampled candidates. Candidates that fail an automatic check (invalid JSON, empty
answer, invented citation ids, a wrong answerability decision, a malformed summary) score 0. The others are
scored together, in one call, by the preference labeler. The best candidate becomes "chosen" and the worst
"rejected", if the chosen one is good enough and the gap is large enough.
"""

from __future__ import annotations

import string
from typing import Any

from commerce_llm_lab.data.qa import cited_in_text, format_sources
from commerce_llm_lab.tasks import parse_qa

MIN_CHOSEN_SCORE = 4
MIN_MARGIN = 1


def check_qa(text: str, reference: dict, ids: set[str]) -> list[str]:
    parsed = parse_qa(text)
    if parsed is None:
        return ["invalid JSON"]
    problems = []
    if not parsed["answer"].strip():
        problems.append("empty answer")
    if unknown := [c for c in parsed["citations"] if c not in ids]:
        problems.append(f"invented citations {unknown}")
    if parsed["answerable"] != reference["answerable"]:
        problems.append("wrong answerability decision")
    if parsed["answerable"] and not parsed["citations"]:
        problems.append("answer without citations")
    return problems


def check_summary(text: str, ids: set[str]) -> list[str]:
    problems = []
    words = len(text.split())
    if not 30 <= words <= 180:
        problems.append(f"{words} words")
    cites = cited_in_text(text)
    if not cites:
        problems.append("no citations")
    if unknown := [c for c in cites if c not in ids]:
        problems.append(f"invented citations {unknown}")
    return problems


def _candidates_block(candidates: list[str]) -> str:
    return "\n\n".join(f"CANDIDATE {string.ascii_uppercase[i]}\n{c}" for i, c in enumerate(candidates))


def _schema(n: int, count_ratings: bool = False) -> str:
    # "problems" comes before "score", so the labeler states its reasons before it scores.
    letters = ", ".join(
        f'"{string.ascii_uppercase[i]}": {{"problems": "...", "score": 1-5}}' for i in range(n)
    )
    counts = '"rating_counts": {"5": n, "4": n, "3": n, "2": n, "1": n}, ' if count_ratings else ""
    return "{" + counts + letters + "}"


def qa_ranking_prompt(product: dict, question: str, candidates: list[str]) -> str:
    return f"""You compare answers of a shopping assistant that must answer ONLY from the sources.

SOURCES
{format_sources(product)}

CUSTOMER QUESTION
{question}

{_candidates_block(candidates)}

Score each candidate from 1 to 5. Check every claim against the sources:
- Any claim not in the sources, or a fact attributed to the wrong source (for example a listing fact
  presented as a reviewer's experience), is a serious problem.
- Each citation must point to a source that actually states what it is cited for.
- The answer should cover what matters for the question, including disagreement between sources, and be
  concise.
Give 5 only to a candidate with no problem at all. In "problems", name the concrete problems or write "none".

Return only JSON: {_schema(len(candidates))}"""


def summary_ranking_prompt(product: dict, candidates: list[str]) -> str:
    return f"""You compare review summaries written for shoppers. They must be faithful to the reviews.

SOURCES
{format_sources(product)}

{_candidates_block(candidates)}

Score each candidate from 1 to 5. First count the reviews per star rating and write the counts in
"rating_counts". Then check each candidate against the reviews:
- Every number in the summary (counts, how many reviewers said something) must match the reviews exactly.
- Words like "most", "several", "consistently" or "reviewers agree" need support from more than one
  review; a point made by one reviewer must be presented as one reviewer's view.
- Each bracketed review id must support the claim it follows.
- Main likes and dislikes are covered, in proportion to the reviews.
Give 5 only to a candidate with no problem at all. In "problems", name the concrete problems or write "none".

Return only JSON: {_schema(len(candidates), count_ratings=True)}"""


def validate_ranking(value: Any, n: int) -> list[str]:
    if not isinstance(value, dict):
        return ["expected an object"]
    errors = []
    for i in range(n):
        entry = value.get(string.ascii_uppercase[i])
        if not isinstance(entry, dict) or entry.get("score") not in (1, 2, 3, 4, 5):
            errors.append(f"candidate {string.ascii_uppercase[i]}: missing score 1-5")
    return errors


def pick_pair(scores: list[float]) -> tuple[int, int] | None:
    """Indices (chosen, rejected), or None when no candidate is good enough or the gap is too small."""
    best = max(range(len(scores)), key=lambda i: scores[i])
    worst = min(range(len(scores)), key=lambda i: scores[i])
    if scores[best] < MIN_CHOSEN_SCORE or scores[best] - scores[worst] < MIN_MARGIN:
        return None
    return best, worst
