"""Generate grounded Q&A items and review summaries for every product, then verify each item.

Reads <out_dir>/catalog/products.jsonl and writes <out_dir>/qa/qa.jsonl (every item, with its verification
result) and <out_dir>/qa/summaries.jsonl. All LLM calls are cached.
"""

import argparse
import asyncio
import collections
import random
import time
from pathlib import Path

import yaml

from commerce_llm_lab.data import qa
from commerce_llm_lab.data.common import chat_json, read_jsonl, write_jsonl
from commerce_llm_lab.llm import LLMClient


async def process(client: LLMClient, product: dict, cfg: dict) -> tuple[list[dict], dict]:
    qcfg = cfg["qa"]
    pid = product["product_id"]
    types = qa.choose_question_types(random.Random(f"{cfg['seed']}|qa|{pid}"), product)
    ann = await chat_json(
        client, "generator", qa.annotation_prompt(product, types),
        lambda v: qa.validate_annotation(v, product, types),
        salt=f"qa-annotation|{pid}", max_attempts=qcfg["max_attempts"], tag="qa/annotation",
        **qcfg["annotation"],
    )  # fmt: skip
    questions = [item["question"] for item in ann["qa"]]
    ver = await chat_json(
        client, "generator", qa.verification_prompt(product, questions),
        lambda v: qa.validate_verification(v, product, len(questions)),
        salt=f"qa-verification|{pid}", max_attempts=qcfg["max_attempts"], tag="qa/verification",
        **qcfg["verification"],
    )  # fmt: skip
    rows = []
    for i, (item, check) in enumerate(zip(ann["qa"], ver["answers"]), 1):
        rows.append(
            {
                "qa_id": f"{pid}-Q{i}",
                "product_id": pid,
                "type": item["type"],
                "question": item["question"],
                "answerable": item["answerable"],
                "answer": item["answer"],
                "citations": item["citations"],
                "verified": qa.agrees(item, check),
                "check": check,
            }
        )
    return rows, {"product_id": pid, "summary": ann["summary"]}


async def main(args, cfg):
    out = Path(cfg["out_dir"])
    products = read_jsonl(Path(args.products) if args.products else out / "catalog" / "products.jsonl")
    products = products[: args.max_products]
    if args.out:
        out = Path(args.out)
    client = LLMClient.from_yaml()
    rows, summaries, failures = [], [], []
    done, start = 0, time.perf_counter()

    async def run(product):
        nonlocal done
        try:
            r, s = await process(client, product, cfg)
            rows.extend(r)
            summaries.append(s)
        except Exception as exc:  # noqa: BLE001 - one failed product must not stop the run; it is recorded
            failures.append({"product_id": product["product_id"], "error": repr(exc)})
        done += 1
        if done % 50 == 0 or done == len(products):
            print(f"  products: {done}/{len(products)} in {time.perf_counter() - start:.0f}s", flush=True)

    print(f"Q&A for {len(products)} products")
    await asyncio.gather(*(run(p) for p in products))

    rows.sort(key=lambda r: r["qa_id"])
    summaries.sort(key=lambda s: s["product_id"])
    write_jsonl(out / "qa" / "qa.jsonl", rows)
    write_jsonl(out / "qa" / "summaries.jsonl", summaries)
    write_jsonl(out / "qa" / "failures.jsonl", failures)

    by_type = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_type[r["type"]][0] += 1
        by_type[r["type"]][1] += r["verified"]
    print(f"Done: {len(rows)} Q&A items, {len(summaries)} summaries, {len(failures)} failed products")
    for t, (n, v) in sorted(by_type.items()):
        print(f"  {t:13s} {v}/{n} verified ({v / n:.0%})")
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-products", type=int, default=None)
    parser.add_argument("--products", help="products JSONL (default: the generated catalog)")
    parser.add_argument("--out", help="output root for a trial run (default: out_dir from the config)")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
