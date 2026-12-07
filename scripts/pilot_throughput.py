"""Measure throughput, token usage, cost and JSON validity of candidate models on a data-generation task.

Runs a task shaped like catalog generation (one product with 8 reviews, as JSON) on each generator setting,
and a short judge-style call on the evaluation judge. Prints a summary per setting and saves one sample
output per setting to runs/pilot_samples/ for manual quality review.

Usage: python scripts/pilot_throughput.py -n 16 Kimi-K2.6:none Kimi-K2.6:low
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from commerce_llm_lab.llm import LLMClient, usage_tokens

CATEGORIES = ["kitchen appliances", "running shoes", "headphones", "backpacks", "desk lamps", "yoga mats"]

GEN_PROMPT = """Create one fictional product for a fictional online store in the category "{category}".
Return only JSON with keys: "title", "brand", "price_usd", "attributes" (object), "description" (80-120 words),
"reviews" (list of 8 objects with "rating" 1-5, "title", "text" 20-120 words). Vary ratings, tone and length;
some reviews should mention concrete attributes, a few should be vague or off-topic. The brand must be invented."""

JUDGE_PROMPT = """You grade an answer to a customer question. Sources: the product has a 2-year warranty and \
weighs 1.2 kg. Question: "How heavy is it and is there a warranty?" Answer: "It weighs about 1.2 kg and \
comes with a 3-year warranty." Return JSON {"grounded": true|false, "score": 1-5, "reason": "..."}."""


async def run_setting(client, label, model, prompts, **params):
    start = time.perf_counter()

    async def one(i, prompt):
        t0 = time.perf_counter()
        res = await client.chat(
            model,
            [{"role": "user", "content": prompt}],
            cache_salt=f"pilot-{label}-{i}",
            tag="pilot",
            **params,
        )
        return res, time.perf_counter() - t0

    results = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
    wall = time.perf_counter() - start

    valid = 0
    for res, _ in results:
        try:
            json.loads(res.text.strip().removeprefix("```json").removesuffix("```"))
            valid += 1
        except json.JSONDecodeError:
            pass
    tokens = [usage_tokens(r.usage) for r, _ in results]
    latencies = [lat for _, lat in results]
    out_tokens = sum(t[1] for t in tokens)
    cost = sum(r.cost_usd for r, _ in results)
    n = len(results)
    print(
        f"{label:24s} n={n} wall={wall:6.1f}s latency_p50={statistics.median(latencies):5.1f}s "
        f"max={max(latencies):5.1f}s in/req={sum(t[0] for t in tokens) / n:6.0f} "
        f"out/req={out_tokens / n:6.0f} reasoning/req={sum(t[2] for t in tokens) / n:6.0f} "
        f"out_tok/s={out_tokens / wall:7.0f} cost/req=${cost / n:.4f} valid_json={valid}/{n} "
        f"cached={sum(r.cached for r, _ in results)}"
    )
    samples = Path("runs/pilot_samples")
    samples.mkdir(parents=True, exist_ok=True)
    (samples / f"{label.replace('/', '_')}.txt").write_text(results[0][0].text)


async def main(n: int, settings: list[str]):
    client = LLMClient.from_yaml()
    gen_prompts = [GEN_PROMPT.format(category=CATEGORIES[i % len(CATEGORIES)]) for i in range(n)]
    for setting in settings:
        model, _, effort = setting.partition(":")
        params = {"reasoning_effort": effort} if effort else {}
        await run_setting(client, setting, model, gen_prompts, max_completion_tokens=16000, **params)
    await run_setting(client, "eval_judge", "eval_judge", [JUDGE_PROMPT] * 4, max_completion_tokens=2000)
    print(f"ledger total: ${client.spent_usd:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=16, help="requests per generator setting")
    parser.add_argument("settings", nargs="+", help="model[:reasoning_effort], e.g. gpt-oss-120b:low")
    args = parser.parse_args()
    asyncio.run(main(args.n, args.settings))
