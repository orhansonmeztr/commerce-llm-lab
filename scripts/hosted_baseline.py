"""Run the hosted baseline model (the hosted_baseline role) on evaluation inputs.

Usage: python scripts/hosted_baseline.py data/generated/v1/eval/all_test.jsonl runs/hosted/gpt-5.6-sol_test.jsonl
Input rows are {"id", "messages"}; output rows are {"id", "output", "output_tokens"}, the same format as
the GPU generation job, so the same scoring scripts apply. Calls are cached like every other LLM call.
"""

import argparse
import asyncio
from pathlib import Path

from commerce_llm_lab.data.common import read_jsonl, write_jsonl
from commerce_llm_lab.llm import LLMClient

PARAMS = {"reasoning_effort": "low", "max_completion_tokens": 4000}


async def main(args):
    rows = read_jsonl(Path(args.input))[: args.limit]
    client = LLMClient.from_yaml()
    done = 0

    async def one(row):
        nonlocal done
        try:
            res = await client.chat("hosted_baseline", row["messages"], tag="baseline/hosted", **PARAMS)
            out = {
                "id": row["id"],
                "output": res.text,
                "output_tokens": res.usage.get("completion_tokens", 0),
            }
        except Exception as exc:  # noqa: BLE001 - a failed row is kept as an empty output and counted as wrong
            out = {"id": row["id"], "output": "", "output_tokens": 0, "error": repr(exc)}
        done += 1
        if done % 250 == 0 or done == len(rows):
            print(f"  {done}/{len(rows)}", flush=True)
        return out

    results = await asyncio.gather(*(one(r) for r in rows))
    write_jsonl(Path(args.output), results)
    print(f"Done: {len(results)} rows, {sum('error' in r for r in results)} errors")
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--limit", type=int, default=None)
    asyncio.run(main(parser.parse_args()))
