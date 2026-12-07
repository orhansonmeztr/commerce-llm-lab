"""Automatic metrics for model outputs on the Q&A and relevance tasks.

These metrics need no judge model: output format, answerability decisions, citations and relevance labels
are compared with the references. Answer quality itself is scored separately by an LLM judge.
"""

from __future__ import annotations

import math
from collections import Counter

from commerce_llm_lab.data.relevance import LABELS
from commerce_llm_lab.tasks import parse_qa, parse_relevance


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def qa_metrics(outputs: dict[str, str], references: dict[str, dict], source_ids: dict[str, set[str]]) -> dict:
    """outputs: id -> raw text; references: id -> Q&A item; source_ids: id -> valid citation ids."""
    n = len(references)
    parsed = {i: parse_qa(outputs.get(i, "")) for i in references}
    valid = {i: p for i, p in parsed.items() if p is not None}

    # Answerability: an unparseable output counts as wrong.
    correct = sum(1 for i, p in valid.items() if p["answerable"] == references[i]["answerable"])
    unans = [i for i, ref in references.items() if not ref["answerable"]]
    said_unans = [i for i, p in valid.items() if not p["answerable"]]
    true_refusals = sum(1 for i in said_unans if not references[i]["answerable"])
    refusal_p = true_refusals / len(said_unans) if said_unans else 0.0
    refusal_r = true_refusals / len(unans) if unans else 0.0

    # Citations, on items where reference and output both say answerable.
    tp = fp = fn = 0
    invented = total_cites = 0
    for i, p in valid.items():
        cites = set(p["citations"])
        total_cites += len(cites)
        invented += len(cites - source_ids[i])
        if references[i]["answerable"] and p["answerable"]:
            ref = set(references[i]["citations"])
            tp += len(cites & ref)
            fp += len(cites - ref)
            fn += len(ref - cites)
    cite_p = tp / (tp + fp) if tp + fp else 0.0
    cite_r = tp / (tp + fn) if tp + fn else 0.0

    by_type = Counter(ref["type"] for ref in references.values())
    type_acc = {
        t: round(
            sum(
                1
                for i, ref in references.items()
                if ref["type"] == t and i in valid and valid[i]["answerable"] == ref["answerable"]
            )
            / c,
            3,
        )
        for t, c in sorted(by_type.items())
    }
    return {
        "n": n,
        "json_valid": round(len(valid) / n, 3),
        "answerable_accuracy": round(correct / n, 3),
        "refusal_precision": round(refusal_p, 3),
        "refusal_recall": round(refusal_r, 3),
        "refusal_f1": round(_f1(refusal_p, refusal_r), 3),
        "citation_precision": round(cite_p, 3),
        "citation_recall": round(cite_r, 3),
        "citation_f1": round(_f1(cite_p, cite_r), 3),
        "invented_citation_rate": round(invented / total_cites, 3) if total_cites else 0.0,
        "empty_answer_rate": round(sum(1 for p in valid.values() if not p["answer"].strip()) / n, 3),
        "answerable_accuracy_by_type": type_acc,
    }


def relevance_metrics(outputs: dict[str, str], references: dict[str, str]) -> dict:
    """outputs: id -> raw text; references: id -> gold label."""
    n = len(references)
    pred = {i: parse_relevance(outputs.get(i, "")) for i in references}
    per_label = {}
    for label in LABELS:
        tp = sum(1 for i, g in references.items() if g == label and pred[i] == label)
        p_den = sum(1 for i in references if pred[i] == label)
        r_den = sum(1 for g in references.values() if g == label)
        p = tp / p_den if p_den else 0.0
        r = tp / r_den if r_den else 0.0
        per_label[label] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(_f1(p, r), 3),
                            "support": r_den}  # fmt: skip
    present = [lab for lab in LABELS if per_label[lab]["support"]]
    return {
        "n": n,
        "parse_rate": round(sum(p is not None for p in pred.values()) / n, 3),
        "accuracy": round(sum(pred[i] == g for i, g in references.items()) / n, 3),
        "macro_f1": round(sum(per_label[lab]["f1"] for lab in present) / len(present), 3) if present else 0.0,
        "per_label": per_label,
    }


# --- Agreement between two raters on a 1-5 scale -----------------------------------------------------


def _ranks(values: list[float]) -> list[float]:
    """Ranks starting at 1, with ties given their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else 0.0


def quadratic_weighted_kappa(a: list[int], b: list[int], levels: int = 5) -> float:
    """Cohen's kappa with quadratic weights for ordinal 1..levels scores."""
    n = len(a)
    observed = [[0.0] * levels for _ in range(levels)]
    for x, y in zip(a, b):
        observed[x - 1][y - 1] += 1
    hist_a = [sum(row) for row in observed]
    hist_b = [sum(observed[i][j] for i in range(levels)) for j in range(levels)]
    num = den = 0.0
    for i in range(levels):
        for j in range(levels):
            w = (i - j) ** 2 / (levels - 1) ** 2
            num += w * observed[i][j]
            den += w * hist_a[i] * hist_b[j] / n
    return 1 - num / den if den else 1.0


def rater_agreement(a: list[int], b: list[int]) -> dict:
    """Agreement between two raters who scored the same items from 1 to 5."""
    n = len(a)
    return {
        "n": n,
        "exact": round(sum(x == y for x, y in zip(a, b)) / n, 3),
        "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(a, b)) / n, 3),
        "spearman": round(spearman(a, b), 3),
        "qwk": round(quadratic_weighted_kappa(a, b), 3),
        "perfect_vs_not_agreement": round(sum((x == 5) == (y == 5) for x, y in zip(a, b)) / n, 3),
        "mean_a": round(sum(a) / n, 3),
        "mean_b": round(sum(b) / n, 3),
    }


# --- Ranking quality for graded relevance ------------------------------------------------------------

GAIN = {"exact": 3, "substitute": 2, "complement": 1, "irrelevant": 0}


def ndcg_at_k(scores: list[float], gains: list[float], k: int = 10) -> float:
    """nDCG@k of a ranking by `scores` against graded `gains` (ties keep input order)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    dcg = sum((2 ** gains[i] - 1) / math.log2(r + 2) for r, i in enumerate(order))
    ideal = sorted(gains, reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mean_ndcg(by_query: dict[str, list[tuple[float, str]]], k: int = 10) -> float:
    """by_query: query id -> [(predicted score, gold label)] for its candidates."""
    vals = [ndcg_at_k([s for s, _ in items], [GAIN[g] for _, g in items], k) for items in by_query.values()]
    return round(sum(vals) / len(vals), 4) if vals else 0.0
