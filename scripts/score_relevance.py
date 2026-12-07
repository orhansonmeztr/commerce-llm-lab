"""Compare relevance approaches on the test split: ranking quality (nDCG@10 over each query's candidates)
and, where an approach predicts labels, accuracy and macro-F1.

Each input file has rows with "id" ("<query_id>|<product_id>") and either "score" (and optionally "label")
from an encoder, or "output" from an LLM, whose parsed label is mapped to a graded score.
Usage: python scripts/score_relevance.py name=path [name=path ...]
"""

import argparse
import collections
import json
from pathlib import Path

import yaml

from commerce_llm_lab.data.common import read_jsonl
from commerce_llm_lab.metrics import GAIN, mean_ndcg, relevance_metrics
from commerce_llm_lab.tasks import parse_relevance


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
            "ndcg@10": mean_ndcg(by_query),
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
