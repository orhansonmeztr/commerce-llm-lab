"""Pick training prompts for preference optimization and write them as model inputs.

A reproducible sample of Q&A items (balanced over question types) and review-summary prompts from the
train split. Rows are {"id", "messages"} without the answer; Q&A ids look like "P0001-Q1", summary ids are
product ids. Output: <out_dir>/dpo/prompts.jsonl
"""

import argparse
import collections
import random
from pathlib import Path

import yaml

from commerce_llm_lab import tasks
from commerce_llm_lab.data.common import read_jsonl, write_jsonl


def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    by_type = collections.defaultdict(list)
    for q in read_jsonl(final / "qa_train.jsonl"):
        by_type[q["type"]].append(q)
    per_type = args.qa // len(by_type)
    rows = []
    for t, items in sorted(by_type.items()):
        for q in random.Random(f"{cfg['seed']}|dpo|{t}").sample(items, min(per_type, len(items))):
            rows.append(
                {
                    "id": q["qa_id"],
                    "messages": tasks.qa_messages(products[q["product_id"]], q, with_target=False),
                }
            )
    summaries = sorted(x["product_id"] for x in read_jsonl(final / "summaries_train.jsonl"))
    for pid in random.Random(f"{cfg['seed']}|dpo|summary").sample(
        summaries, min(args.summaries, len(summaries))
    ):
        rows.append({"id": pid, "messages": tasks.summary_messages(products[pid])})
    n = write_jsonl(Path(cfg["out_dir"]) / "dpo" / "prompts.jsonl", rows)
    print(f"wrote {n} prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", type=int, default=1500)
    parser.add_argument("--summaries", type=int, default=800)
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    main(parser.parse_args(), config)
