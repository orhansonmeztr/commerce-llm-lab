"""Write model inputs (chat messages without the answer) for the Q&A, relevance and summary evaluation sets.

Rows are {"id", "messages"}. With --per-stratum N, a reproducible sample of N Q&A items per question type
and N relevance pairs per label is taken (for quick model comparisons); otherwise the whole split is used.
Outputs go to <out_dir>/eval/.
"""

import argparse
import collections
import random
from pathlib import Path

import yaml

from commerce_llm_lab import tasks
from commerce_llm_lab.data.common import read_jsonl, write_jsonl


def stratified(rows, key, n, seed):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = []
    for k, group in sorted(groups.items()):
        out += random.Random(f"{seed}|{k}").sample(group, min(n, len(group)))
    return out


def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    qa = read_jsonl(final / f"qa_{args.split}.jsonl")
    pairs = read_jsonl(final / f"relevance_{args.split}.jsonl")
    suffix = ""
    if args.per_stratum:
        qa = stratified(qa, "type", args.per_stratum, f"{cfg['seed']}|eval-qa")
        pairs = stratified(pairs, "label", args.per_stratum, f"{cfg['seed']}|eval-rel")
        suffix = f"_sample{args.per_stratum}"
    out = Path(cfg["out_dir"]) / "eval"
    n_qa = write_jsonl(
        out / f"qa_{args.split}{suffix}.jsonl",
        ({"id": q["qa_id"], "messages": tasks.qa_messages(products[q["product_id"]], q, with_target=False)}
         for q in qa),
    )  # fmt: skip
    n_rel = write_jsonl(
        out / f"relevance_{args.split}{suffix}.jsonl",
        ({"id": f"{p['query_id']}|{p['product_id']}",
          "messages": tasks.relevance_messages(p["query"], products[p["product_id"]])} for p in pairs),
    )  # fmt: skip
    summaries = read_jsonl(final / f"summaries_{args.split}.jsonl")
    if args.per_stratum:
        summaries = random.Random(f"{cfg['seed']}|eval-sum").sample(
            summaries, min(args.per_stratum, len(summaries))
        )
    n_sum = write_jsonl(
        out / f"summaries_{args.split}{suffix}.jsonl",
        (
            {"id": x["product_id"], "messages": tasks.summary_messages(products[x["product_id"]])}
            for x in summaries
        ),
    )
    print(f"wrote {n_qa} Q&A, {n_rel} relevance and {n_sum} summary inputs to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--per-stratum", type=int, default=0)
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    main(parser.parse_args(), config)
