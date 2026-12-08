"""Pick the answers used to check the LLM judge against a second rater.

100 answers to the validation Q&A sample (the base-model bake-off inputs), balanced over question types
(16-17 each) and spread over nine base models in turn; a model whose output does not parse is skipped for
the next one. AI21-Jamba2-3B is left out, since most of its outputs are not valid JSON.
Writes runs/calibration/items.json, which scripts/rate_calibration.py and scripts/judge_agreement.py read.

Usage: python scripts/make_calibration_items.py [--outputs runs/bakeoff] [--n 100]
"""

import argparse
import collections
import json
import random
from pathlib import Path

import yaml

from commerce_llm_lab.data.common import read_jsonl
from commerce_llm_lab.tasks import parse_qa

MODELS = [
    "Qwen3-4B-Instruct-2507",
    "Qwen3.5-4B",
    "Qwen3.5-2B",
    "granite-4.2-3b",
    "Phi-4-mini-instruct",
    "gemma-4-E2B-it",
    "SmolLM3-3B",
    "Ministral-3-3B-Instruct-2512",
    "NVIDIA-Nemotron-3-Nano-4B-BF16",
]


def main(args, cfg):
    root = Path(cfg["out_dir"])
    qa = {q["qa_id"]: q for q in read_jsonl(root / "final" / "qa_val.jsonl")}
    sample_ids = [r["id"] for r in read_jsonl(root / "eval" / "qa_val_sample30.jsonl")]
    outputs = {
        m: {r["id"]: r["output"] for r in read_jsonl(Path(args.outputs) / f"{m}.jsonl")} for m in MODELS
    }
    rng = random.Random(f"{cfg['seed']}|calibration")

    by_type = collections.defaultdict(list)
    for i in sample_ids:
        by_type[qa[i]["type"]].append(i)
    types = sorted(by_type)
    base = args.n // len(types)
    quota = {t: base for t in types}
    for t in types[: args.n - base * len(types)]:
        quota[t] += 1

    items, k = [], 0
    for t in types:
        ids = by_type[t][:]
        rng.shuffle(ids)
        chosen = 0
        for i in ids:
            if chosen >= quota[t]:
                break
            for m in MODELS[k % len(MODELS) :] + MODELS[: k % len(MODELS)]:  # next model in turn
                parsed = parse_qa(outputs[m][i])
                if parsed is not None:
                    break
            if parsed is None:
                continue
            k += 1
            chosen += 1
            items.append({"qa_id": i, "type": t, "model": m, "answer": parsed})
    rng.shuffle(items)
    for n, it in enumerate(items, 1):
        it["item"] = f"{args.prefix}{n:03d}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, indent=1))
    print(len(items), dict(collections.Counter(it["type"] for it in items)))
    print(dict(collections.Counter(it["model"] for it in items)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="runs/bakeoff")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--prefix", default="t")
    parser.add_argument("--out", default="runs/calibration/items.json")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    main(parser.parse_args(), config)
