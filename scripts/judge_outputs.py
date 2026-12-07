"""Score model outputs with the LLM judge (the eval_judge role) on Q&A answers and review summaries.

Usage: python scripts/judge_outputs.py --split test --qa-per-type 100 runs/base/model_test.jsonl
Each output file has rows {"id", "output"}; Q&A ids look like "P0001-Q1", summary ids like "P0001".
Q&A items are a reproducible sample of N per question type, the same for every system, so systems are
compared on identical items. Judgments go to runs/judge/<file stem>.jsonl and a summary to
runs/judge/<file stem>.summary.json.
"""

import argparse
import asyncio
import collections
import json
import random
from pathlib import Path

import yaml

from commerce_llm_lab import judge
from commerce_llm_lab.data.common import chat_json, read_jsonl, write_jsonl
from commerce_llm_lab.llm import LLMClient

PARAMS = {"reasoning_effort": "low", "max_completion_tokens": 3000}


def qa_sample(qa: list[dict], per_type: int, seed: int) -> list[dict]:
    by_type = collections.defaultdict(list)
    for q in qa:
        by_type[q["type"]].append(q)
    out = []
    for t, items in sorted(by_type.items()):
        items = sorted(items, key=lambda q: q["qa_id"])
        out += random.Random(f"{seed}|judge|{t}").sample(items, min(per_type, len(items)))
    return out


async def judge_file(client, path: Path, products, qa_items, summary_ids, out_dir: Path):
    outputs = {r["id"]: r["output"] for r in read_jsonl(path)}

    async def one(kind, rid, prompt, criteria):
        try:
            scores = await chat_json(
                client,
                "eval_judge",
                prompt,
                lambda v: judge.validate_scores(v, criteria),
                salt=f"judge|{kind}|{rid}",
                max_attempts=3,
                tag=f"judge/{kind}",
                **PARAMS,
            )
        except Exception as exc:  # noqa: BLE001 - a failed judgment is recorded, not fatal
            return {"kind": kind, "id": rid, "error": repr(exc)}
        return {"kind": kind, "id": rid, **scores}

    jobs = []
    for q in qa_items:
        if q["qa_id"] in outputs:
            prompt = judge.qa_judge_prompt(products[q["product_id"]], q["question"], outputs[q["qa_id"]])
            jobs.append(one("qa", q["qa_id"], prompt, judge.QA_CRITERIA))
    for pid in summary_ids:
        if pid in outputs:
            prompt = judge.summary_judge_prompt(products[pid], outputs[pid])
            jobs.append(one("summary", pid, prompt, judge.SUMMARY_CRITERIA))
    rows = await asyncio.gather(*jobs)
    write_jsonl(out_dir / f"{path.stem}.jsonl", rows)
    ok = [r for r in rows if "error" not in r]
    type_of = {q["qa_id"]: q["type"] for q in qa_items}
    by_type = collections.defaultdict(list)
    for r in ok:
        if r["kind"] == "qa":
            by_type[type_of[r["id"]]].append(r)
    summary = {
        "file": path.name,
        "qa": judge.mean_scores([r for r in ok if r["kind"] == "qa"], judge.QA_CRITERIA),
        "qa_by_type": {t: judge.mean_scores(rs, judge.QA_CRITERIA) for t, rs in sorted(by_type.items())},
        "summary": judge.mean_scores([r for r in ok if r["kind"] == "summary"], judge.SUMMARY_CRITERIA),
        "failed": len(rows) - len(ok),
    }
    (out_dir / f"{path.stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


async def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    qa_items = qa_sample(read_jsonl(final / f"qa_{args.split}.jsonl"), args.qa_per_type, cfg["seed"])
    summary_ids = sorted(x["product_id"] for x in read_jsonl(final / f"summaries_{args.split}.jsonl"))
    summary_ids = summary_ids[: args.max_summaries]
    client = LLMClient.from_yaml()
    out_dir = Path(args.out_dir)
    for path in args.outputs:
        summary = await judge_file(client, Path(path), products, qa_items, summary_ids, out_dir)
        print(
            json.dumps(
                {
                    "file": summary["file"],
                    "qa": summary["qa"],
                    "summary": summary["summary"],
                    "failed": summary["failed"],
                }
            )
        )
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--qa-per-type", type=int, default=100)
    parser.add_argument("--max-summaries", type=int, default=200)
    parser.add_argument("--out-dir", default="runs/judge")
    parser.add_argument("outputs", nargs="+")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
