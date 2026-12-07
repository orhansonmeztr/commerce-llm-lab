"""LLM-as-a-judge prompts and score parsing for Q&A answers and review summaries.

The judge sees the same sources the model saw. Every score is 1-5 with a short reason, so the scores can be
compared with a second rater (scripts/judge_agreement.py). The judge never sees which system wrote an answer.
"""

from __future__ import annotations

from typing import Any

from commerce_llm_lab.data.qa import format_sources

QA_CRITERIA = {
    "grounding": "Every factual claim in the answer is supported by the sources. 5 = all claims supported; "
    "1 = central claims are invented or contradict the sources.",
    "citation_support": "The cited source ids actually contain the information they are cited for, and the "
    "key sources are cited. 5 = all citations correct and sufficient; 1 = citations wrong or missing.",
    "answerability": "The answer correctly decides whether the sources answer the question: it answers when "
    "they do, and clearly says the information is not available when they do not. 5 = correct; 1 = wrong.",
    "completeness": "The answer covers what the sources say that matters for the question, including "
    "disagreement between reviewers or between a review and the listing. 5 = nothing important missing.",
    "conciseness": "The answer is direct and free of filler and repetition. 5 = concise and helpful.",
}

SUMMARY_CRITERIA = {
    "faithfulness": "Every claim in the summary is supported by the reviews. 5 = fully faithful.",
    "citation_support": "Each bracketed review id supports the claim it follows. 5 = all citations correct.",
    "coverage": "The summary covers the main likes and dislikes and how consistent reviewers are. "
    "5 = nothing important missing.",
    "balance": "Positive and negative points are represented in proportion to the reviews. 5 = balanced.",
}


def _criteria_text(criteria: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in criteria.items())


def _schema(criteria: dict) -> str:
    fields = ", ".join(f'"{k}": 1-5' for k in criteria)
    return f'{{{fields}, "reason": "one or two sentences on the main problems, or \\"none\\""}}'


def qa_judge_prompt(product: dict, question: str, answer_text: str) -> str:
    return f"""You are a strict evaluator of a shopping assistant that must answer ONLY from the given sources.

SOURCES
{format_sources(product)}

CUSTOMER QUESTION
{question}

ASSISTANT OUTPUT (JSON with "answerable", "answer" and "citations")
{answer_text}

Score the assistant output on each criterion from 1 to 5:
{_criteria_text(QA_CRITERIA)}

If the output is not valid JSON, give 1 on every criterion. If the "answer" text is empty, judge each criterion on what the output does provide (its "answerable" decision and citations), keeping in mind that an empty answer tells the customer nothing.
Return only JSON: {_schema(QA_CRITERIA)}"""


def summary_judge_prompt(product: dict, summary: str) -> str:
    return f"""You are a strict evaluator of review summaries written for shoppers.

SOURCES
{format_sources(product)}

SUMMARY TO EVALUATE
{summary}

Score the summary on each criterion from 1 to 5:
{_criteria_text(SUMMARY_CRITERIA)}

Return only JSON: {_schema(SUMMARY_CRITERIA)}"""


def validate_scores(value: Any, criteria: dict) -> list[str]:
    if not isinstance(value, dict):
        return ["expected an object"]
    errors = [f"{k} must be an integer 1-5" for k in criteria if value.get(k) not in (1, 2, 3, 4, 5)]
    if not isinstance(value.get("reason"), str):
        errors.append("missing reason")
    return errors


def mean_scores(rows: list[dict], criteria: dict) -> dict:
    """Mean of each criterion over judged rows, plus the share of perfect (all 5) outputs."""
    if not rows:
        return {}
    out = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in criteria}
    out["all_5_share"] = round(sum(all(r[k] == 5 for k in criteria) for r in rows) / len(rows), 3)
    out["n"] = len(rows)
    return out
