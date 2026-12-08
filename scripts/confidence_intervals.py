"""95% confidence intervals for the headline numbers.

- Automatic Q&A metrics (share of correct answerable/unanswerable decisions, refusal recall): Wilson intervals.
- Judge scores: a bootstrap interval for each system's mean, and a paired bootstrap interval for the
  difference between consecutive systems (base -> SFT -> SFT+DPO -> hosted), since all systems are judged
  on the same items.
- Simulated customers: a Wilson interval for task success.

Reads the committed files in results/ and the test references; writes results/confidence_intervals.json.
Usage: python scripts/confidence_intervals.py
"""

import gzip
import itertools
import json
import math
import random
from pathlib import Path

import yaml

from commerce_llm_lab.data.common import read_jsonl
from commerce_llm_lab.judge import QA_CRITERIA, SUMMARY_CRITERIA
from commerce_llm_lab.tasks import parse_qa

SYSTEMS = ["qwen3-4b-instruct-2507", "sft-qwen3-4b", "dpo-qwen3-4b", "gpt-5.6-sol"]
BOOTSTRAP = 4000


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"value": round(p, 3), "ci95": [round(centre - half, 3), round(centre + half, 3)], "n": n}


def bootstrap(values: list[float], seed: int) -> dict:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP))
    lo, hi = means[int(0.025 * BOOTSTRAP)], means[int(0.975 * BOOTSTRAP) - 1]
    return {"value": round(sum(values) / n, 3), "ci95": [round(lo, 3), round(hi, 3)], "n": n}


def main(cfg):
    final = Path(cfg["out_dir"]) / "final"
    refs = {q["qa_id"]: q for q in read_jsonl(final / "qa_test.jsonl")}
    report = {"automatic": {}, "judge": {}, "judge_differences": {}}

    for s in SYSTEMS:
        outputs = {r["id"]: r["output"] for r in read_gz(Path("results/outputs") / f"{s}_test.jsonl.gz")}
        parsed = {i: parse_qa(outputs.get(i, "")) for i in refs}
        correct = sum(p is not None and p["answerable"] == refs[i]["answerable"] for i, p in parsed.items())
        unans = [i for i in refs if not refs[i]["answerable"]]
        caught = sum(parsed[i] is not None and not parsed[i]["answerable"] for i in unans)
        report["automatic"][s] = {
            "answerable_accuracy": wilson(correct, len(refs)),
            "refusal_recall": wilson(caught, len(unans)),
        }

    judged = {}
    for s in SYSTEMS:
        rows = [r for r in read_gz(Path("results/judge") / f"{s}_test.jsonl.gz") if "error" not in r]
        judged[s] = {(r["kind"], r["id"]): r for r in rows}
    criteria = [("qa", c) for c in QA_CRITERIA] + [("summary", c) for c in SUMMARY_CRITERIA]
    for s in SYSTEMS:
        report["judge"][s] = {
            f"{kind}/{c}": bootstrap([r[c] for k, r in judged[s].items() if k[0] == kind], seed=1)
            for kind, c in criteria
        }
    for a, b in itertools.pairwise(SYSTEMS):
        diffs = {}
        for kind, c in criteria:
            keys = sorted(k for k in judged[a] if k[0] == kind and k in judged[b])
            diffs[f"{kind}/{c}"] = bootstrap([judged[b][k][c] - judged[a][k][c] for k in keys], seed=2)
        report["judge_differences"][f"{b} minus {a}"] = diffs

    sim = read_gz(Path("results/agent_conversations.jsonl.gz"))
    report["simulation_task_success"] = wilson(sum(r["success"] for r in sim), len(sim))

    Path("results/confidence_intervals.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["judge_differences"], indent=1))
    print(json.dumps(report["simulation_task_success"]))


if __name__ == "__main__":
    with open("configs/data.yaml") as f:
        main(yaml.safe_load(f))
