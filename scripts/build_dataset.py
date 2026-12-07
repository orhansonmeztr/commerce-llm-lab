"""Build the final dataset splits from the generated catalog, Q&A, summaries and relevance pairs.

- Product types are split train/val/test (16/2/2 per category), the same assignment the relevance data
  was generated with. Products, Q&A items, summaries and relevance pairs all follow their product type, so
  no product, product type or query appears in two splits.
- Only verified Q&A items and relevance pairs whose two labels agree are kept.
- SFT chat examples (Q&A, summaries, relevance) are written for train and val. Irrelevant relevance pairs are
  capped per query, since they would otherwise dominate.

Writes <out_dir>/final/*.jsonl and data_stats.json (small, committed with the data card).
"""

import collections
import json
import random
import statistics
from pathlib import Path

import yaml

from commerce_llm_lab import tasks
from commerce_llm_lab.data.common import read_jsonl, write_jsonl
from commerce_llm_lab.data.relevance import split_types

SPLITS = ("train", "val", "test")
MAX_RELEVANT_PER_QUERY = 4
MAX_IRRELEVANT_PER_QUERY = 2


def split_products(products: list[dict], seed: int) -> dict[str, str]:
    types = sorted({(p["category"], p["subcategory"]) for p in products})
    by_type = split_types(types, seed)
    return {p["product_id"]: by_type[(p["category"], p["subcategory"])] for p in products}


def sft_examples(split_name, split, by_id, qa, summaries, pairs, seed):
    """Chat examples for one split, in a shuffled, reproducible order."""
    rows = []
    for q in qa:
        if split[q["product_id"]] == split_name:
            rows.append(
                {"task": "qa", "id": q["qa_id"], "messages": tasks.qa_messages(by_id[q["product_id"]], q)}
            )
    for x in summaries:
        if split[x["product_id"]] == split_name:
            messages = tasks.summary_messages(by_id[x["product_id"]], x["summary"])
            rows.append({"task": "summary", "id": x["product_id"], "messages": messages})
    by_query = collections.defaultdict(list)
    for p in pairs:
        if p["split"] == split_name:
            by_query[p["query_id"]].append(p)
    for qid, ps in sorted(by_query.items()):
        rng = random.Random(f"{seed}|sft-relevance|{qid}")
        relevant = [p for p in ps if p["label"] != "irrelevant"]
        irrelevant = [p for p in ps if p["label"] == "irrelevant"]
        chosen = rng.sample(relevant, min(MAX_RELEVANT_PER_QUERY, len(relevant)))
        chosen += rng.sample(irrelevant, min(MAX_IRRELEVANT_PER_QUERY, len(irrelevant)))
        for p in chosen:
            messages = tasks.relevance_messages(p["query"], by_id[p["product_id"]], p["label"])
            rows.append({"task": "relevance", "id": f"{qid}|{p['product_id']}", "messages": messages})
    random.Random(f"{seed}|sft-shuffle|{split_name}").shuffle(rows)
    return rows


def main():
    with open("configs/data.yaml") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["out_dir"])
    products = read_jsonl(root / "catalog" / "products.jsonl")
    qa = read_jsonl(root / "qa" / "qa.jsonl")
    summaries = read_jsonl(root / "qa" / "summaries.jsonl")
    pairs = read_jsonl(root / "relevance" / "pairs.jsonl")
    queries = read_jsonl(root / "relevance" / "queries.jsonl")

    split = split_products(products, cfg["seed"])
    out = root / "final"
    write_jsonl(out / "products.jsonl", ({**p, "split": split[p["product_id"]]} for p in products))
    kept_qa = [q for q in qa if q["verified"]]
    kept_pairs = [p for p in pairs if p["agreed"]]
    for s in SPLITS:
        write_jsonl(out / f"qa_{s}.jsonl", (q for q in kept_qa if split[q["product_id"]] == s))
        write_jsonl(out / f"summaries_{s}.jsonl", (x for x in summaries if split[x["product_id"]] == s))
        write_jsonl(out / f"relevance_{s}.jsonl", (p for p in kept_pairs if p["split"] == s))

    by_id = {p["product_id"]: p for p in products}
    sft_counts = {}
    for s in ("train", "val"):
        rows = sft_examples(s, split, by_id, kept_qa, summaries, kept_pairs, cfg["seed"])
        write_jsonl(out / f"sft_{s}.jsonl", rows)
        sft_counts[s] = dict(collections.Counter(r["task"] for r in rows))

    reviews = [r for p in products for r in p["reviews"]]
    stats = {
        "products": len(products),
        "products_per_split": dict(collections.Counter(split.values())),
        "categories": len({p["category"] for p in products}),
        "product_types": len({(p["category"], p["subcategory"]) for p in products}),
        "reviews": len(reviews),
        "reviews_per_product": {
            "mean": round(len(reviews) / len(products), 2),
            "min": min(len(p["reviews"]) for p in products),
            "max": max(len(p["reviews"]) for p in products),
        },
        "rating_distribution": dict(sorted(collections.Counter(r["rating"] for r in reviews).items())),
        "review_words_median": statistics.median(len(r["text"].split()) for r in reviews),
        "price_usd": {
            "min": min(p["price_usd"] for p in products),
            "median": statistics.median(p["price_usd"] for p in products),
            "max": max(p["price_usd"] for p in products),
        },
        "qa_items_generated": len(qa),
        "qa_items_verified": len(kept_qa),
        "qa_verified_rate_by_type": {
            t: round(sum(q["verified"] for q in qa if q["type"] == t) / n, 3)
            for t, n in sorted(collections.Counter(q["type"] for q in qa).items())
        },
        "qa_per_split": {s: sum(split[q["product_id"]] == s for q in kept_qa) for s in SPLITS},
        "qa_answerable_share": round(sum(q["answerable"] for q in kept_qa) / len(kept_qa), 3),
        "summaries": len(summaries),
        "relevance_queries": len(queries),
        "relevance_queries_per_split": dict(collections.Counter(q["split"] for q in queries)),
        "relevance_pairs_generated": len(pairs),
        "relevance_pairs_agreed": len(kept_pairs),
        "relevance_label_distribution": dict(collections.Counter(p["label"] for p in kept_pairs)),
        "sft_examples": sft_counts,
    }
    (out / "data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
