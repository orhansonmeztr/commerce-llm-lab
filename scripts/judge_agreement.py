"""Measure how well the LLM judge agrees with reference ratings of the same Q&A answers.

Inputs:
  --items    JSON list of {"item", "qa_id", "model"}: which model output each calibration item shows
  --ratings  directory of reference ratings, one JSON file per item with 1-5 scores per criterion
  --outputs  directory with the model output files the items were taken from (<model>.jsonl)
The judge scores each item's raw output; agreement is reported per shared criterion.
"""

import argparse
import asyncio
import json
from pathlib import Path

import yaml

from commerce_llm_lab import judge
from commerce_llm_lab.data.common import chat_json, read_jsonl, write_jsonl
from commerce_llm_lab.llm import LLMClient
from commerce_llm_lab.metrics import rater_agreement

CRITERIA = ["grounding", "citation_support", "answerability"]
PARAMS = {"reasoning_effort": "low", "max_completion_tokens": 3000}


async def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    qa = {q["qa_id"]: q for q in read_jsonl(final / f"qa_{args.split}.jsonl")}
    items = json.loads(Path(args.items).read_text())
    ratings = {p.stem: json.loads(p.read_text()) for p in Path(args.ratings).glob("*.json")}
    outputs = {}
    for model in {it["model"] for it in items}:
        outputs[model] = {r["id"]: r["output"] for r in read_jsonl(Path(args.outputs) / f"{model}.jsonl")}

    client = LLMClient.from_yaml()

    async def score(it):
        q = qa[it["qa_id"]]
        prompt = judge.qa_judge_prompt(
            products[q["product_id"]], q["question"], outputs[it["model"]][it["qa_id"]]
        )
        value = await chat_json(client, "eval_judge", prompt, lambda v: judge.validate_scores(v, judge.QA_CRITERIA),
                                salt=f"judge|calibration|{it['item']}", max_attempts=3, tag="judge/calibration",
                                **PARAMS)  # fmt: skip
        return {"item": it["item"], **value}

    judged = await asyncio.gather(*(score(it) for it in items if it["item"] in ratings))
    write_jsonl(Path(args.out), judged)

    report = {}
    for c in CRITERIA:
        report[c] = rater_agreement([j[c] for j in judged], [ratings[j["item"]][c] for j in judged])
    print(json.dumps(report, indent=2))
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", default="runs/calibration/items.json")
    parser.add_argument("--ratings", default="runs/calibration/db/ratings")
    parser.add_argument("--outputs", default="runs/bakeoff")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--out", default="runs/calibration/judge_scores.jsonl")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
