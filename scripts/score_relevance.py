"""Compare relevance approaches on the test split: ranking quality (nDCG@10 over each query's candidates)
and, where an approach predicts labels, accuracy and macro-F1. An LLM gives one of four labels, so many
candidates tie; nDCG is averaged over random orders of the tied candidates, so it does not depend on the
order of the input file.

Each input file has rows with "id" ("<query_id>|<product_id>") and either "score" (and optionally "label")
from an encoder, or "output" from an LLM, whose parsed label is mapped to a graded score.
Usage: python scripts/score_relevance.py name=path [name=path ...]
"""

import argparse
import collections
import json
import random
from pathlib import Path

import yaml

from commerce_llm_lab.data.common import read_jsonl
from commerce_llm_lab.metrics import GAIN, mean_ndcg, relevance_metrics
from commerce_llm_lab.tasks import parse_relevance

TIE_ORDERS = 100


def tie_averaged_ndcg(by_query: dict[str, list[tuple[float, str]]]) -> float:
    """Mean nDCG@10 over random orders of tied scores (the ranking sort is stable, so shuffling the input
    breaks ties at random). Without ties every order gives the same value."""
    vals = []
    for seed in range(TIE_ORDERS):
        rng = random.Random(seed)
        vals.append(mean_ndcg({q: rng.sample(items, len(items)) for q, items in by_query.items()}))
    return round(sum(vals) / len(vals), 4)


def main(args, cfg):
    gold = {f"{p['query_id']}|{p['product_id']}": p["label"]
            for p in read_jsonl(Path(cfg["out_dir"]) / "final" / "relevance_test.jsonl")}  # fmt: skip
    for spec in args.systems:
        name, path = spec.split("=", 1)
        rows = [r for r in read_jsonl(Path(path)) if r["id"] in gold]
        by_query = collections.defaultdict(list)
        labels = {}
        for r in rows:
            if "output" in r:
                label = parse_relevance(r["output"])
                score = GAIN.get(label, 0)
                labels[r["id"]] = r["output"]
            else:
                score = r["score"]
                if "label" in r:
                    labels[r["id"]] = json.dumps({"label": r["label"]})
            by_query[r["id"].split("|")[0]].append((score, gold[r["id"]]))
        result = {
            "system": name,
            "pairs": len(rows),
            "queries": len(by_query),
            "ndcg@10": tie_averaged_ndcg(by_query),
        }
        if labels:
            m = relevance_metrics(labels, {i: gold[i] for i in labels})
            result |= {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                       "f1_complement": m["per_label"]["complement"]["f1"]}  # fmt: skip
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("systems", nargs="+")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    main(parser.parse_args(), config)
