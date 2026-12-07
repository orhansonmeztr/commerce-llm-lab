"""Score model outputs on the Q&A or relevance evaluation set with the automatic metrics.

Usage: python scripts/score_outputs.py --task qa --split val outputs/a.jsonl outputs/b.jsonl
Each output file has rows {"id", "output"}. Only ids present in the output file are scored, so a sample
run is scored against the matching references. Prints one JSON line per file.
"""

import argparse
import json
from pathlib import Path

import yaml

from commerce_llm_lab.data.common import read_jsonl
from commerce_llm_lab.data.qa import source_ids
from commerce_llm_lab.metrics import qa_metrics, relevance_metrics


def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    if args.task == "qa":
        refs = {q["qa_id"]: q for q in read_jsonl(final / f"qa_{args.split}.jsonl")}
    else:
        refs = {f"{p['query_id']}|{p['product_id']}": p["label"]
                for p in read_jsonl(final / f"relevance_{args.split}.jsonl")}  # fmt: skip
    for path in args.outputs:
        outputs = {r["id"]: r["output"] for r in read_jsonl(Path(path))}
        sub = {i: refs[i] for i in outputs if i in refs}  # a file may hold rows of both tasks
        if args.task == "qa":
            ids = {i: source_ids(products[sub[i]["product_id"]]) for i in sub}
            metrics = qa_metrics(outputs, sub, ids)
        else:
            metrics = relevance_metrics(outputs, sub)
        print(json.dumps({"file": Path(path).name, **metrics}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["qa", "relevance"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("outputs", nargs="+")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    main(parser.parse_args(), config)
