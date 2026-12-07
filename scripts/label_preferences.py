"""Turn sampled candidates into DPO preference pairs (automatic checks + listwise ranking by dpo_judge).

Input: candidate rows {"id", "outputs": [...]} for the prompts in <out_dir>/dpo/prompts.jsonl.
Output: <out_dir>/dpo/pairs.jsonl with {"id", "task", "prompt" (messages), "chosen", "rejected", scores}
and <out_dir>/dpo/labels.jsonl with every candidate's score and problems, for analysis.
"""

import argparse
import asyncio
import collections
import time
from pathlib import Path

import yaml

from commerce_llm_lab.data import preferences as pref
from commerce_llm_lab.data.common import chat_json, read_jsonl, write_jsonl
from commerce_llm_lab.data.qa import source_ids
from commerce_llm_lab.llm import LLMClient

# Thinking off: the labeler writes its counts and problems into the JSON before each score instead.
PARAMS = {"reasoning_effort": "none", "max_completion_tokens": 3000}


async def label_one(client, row, prompt_row, product, reference):
    is_qa = reference is not None
    ids = source_ids(product)
    seen, cands = set(), []
    for text in row["outputs"]:  # identical samples carry no preference signal
        if text not in seen:
            seen.add(text)
            cands.append(text)
    problems = [pref.check_qa(c, reference, ids) if is_qa else pref.check_summary(c, ids) for c in cands]
    passing = [i for i, p in enumerate(problems) if not p]
    scores = [0.0] * len(cands)
    notes = ["; ".join(p) for p in problems]
    if passing:
        texts = [cands[i] for i in passing]
        if is_qa:
            prompt = pref.qa_ranking_prompt(product, reference["question"], texts)
        else:
            prompt = pref.summary_ranking_prompt(product, texts)
        ranking = await chat_json(client, "dpo_judge", prompt, lambda v: pref.validate_ranking(v, len(texts)),
                                  salt=f"dpo-rank|{row['id']}", max_attempts=3, tag="dpo/rank", **PARAMS)  # fmt: skip
        for k, i in enumerate(passing):
            entry = ranking[chr(ord("A") + k)]
            scores[i] = float(entry["score"])
            notes[i] = str(entry.get("problems", ""))
    label = {"id": row["id"], "task": "qa" if is_qa else "summary", "candidates": cands, "scores": scores,
             "problems": notes}  # fmt: skip
    pair = pref.pick_pair(scores) if len(cands) > 1 else None
    if pair is None:
        return label, None
    c, r = pair
    return label, {
        "id": row["id"],
        "task": label["task"],
        "prompt": prompt_row["messages"],
        "chosen": cands[c],
        "rejected": cands[r],
        "chosen_score": scores[c],
        "rejected_score": scores[r],
    }


async def main(args, cfg):
    root = Path(cfg["out_dir"])
    products = {p["product_id"]: p for p in read_jsonl(root / "final" / "products.jsonl")}
    qa = {q["qa_id"]: q for q in read_jsonl(root / "final" / "qa_train.jsonl")}
    prompts = {r["id"]: r for r in read_jsonl(root / "dpo" / "prompts.jsonl")}
    rows = read_jsonl(Path(args.candidates))[: args.limit]
    client = LLMClient.from_yaml()
    labels, pairs, failures = [], [], []
    done, start = 0, time.perf_counter()

    async def run(row):
        nonlocal done
        ref = qa.get(row["id"])
        product = products[ref["product_id"] if ref else row["id"]]
        try:
            label, pair = await label_one(client, row, prompts[row["id"]], product, ref)
            labels.append(label)
            if pair:
                pairs.append(pair)
        except Exception as exc:  # noqa: BLE001 - a failed prompt is recorded, not fatal
            failures.append({"id": row["id"], "error": repr(exc)})
        done += 1
        if done % 100 == 0 or done == len(rows):
            print(f"  {done}/{len(rows)} in {time.perf_counter() - start:.0f}s", flush=True)

    await asyncio.gather(*(run(r) for r in rows))
    labels.sort(key=lambda x: x["id"])
    pairs.sort(key=lambda x: x["id"])
    out = Path(args.out_dir)
    write_jsonl(out / "labels.jsonl", labels)
    write_jsonl(out / "pairs.jsonl", pairs)
    write_jsonl(out / "label_failures.jsonl", failures)
    by_task = collections.Counter(p["task"] for p in pairs)
    print(
        f"Done: {len(labels)} prompts labeled, {len(pairs)} pairs {dict(by_task)}, {len(failures)} failures"
    )
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", default="data/generated/v1/dpo")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
