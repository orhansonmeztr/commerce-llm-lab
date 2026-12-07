"""Generate search queries and twice-labeled query-product relevance pairs.

Reads <out_dir>/catalog/products.jsonl and writes <out_dir>/relevance/queries.jsonl and pairs.jsonl.
Every product type is assigned to train/val/test; a query's candidates come only from product types in the
same split, so no product appears in two splits. A pair keeps both labels; `agreed` tells whether the two
independent labelings match.
"""

import argparse
import asyncio
import collections
import random
import time
from pathlib import Path

import yaml

from commerce_llm_lab.data import relevance as rel
from commerce_llm_lab.data.common import chat_json, read_jsonl, write_jsonl
from commerce_llm_lab.llm import LLMClient


async def process_type(client, cat, sub, products, all_products, split, cfg):
    rcfg = cfg["relevance"]
    queries = await chat_json(
        client, "generator", rel.query_prompt(cat, sub, products), rel.validate_queries,
        salt=f"rel-queries|{cat}|{sub}", max_attempts=rcfg["max_attempts"], tag="relevance/queries",
        **rcfg["queries"],
    )  # fmt: skip
    query_rows, pairs = [], []
    for qtype, query in zip(rel.QUERY_TYPES, queries):
        rng = random.Random(f"{cfg['seed']}|rel-candidates|{cat}|{sub}|{qtype}")
        candidates = rel.choose_candidates(rng, sub, all_products)
        labelings = await asyncio.gather(
            *(
                chat_json(
                    client, "generator", rel.label_prompt(query, candidates),
                    lambda v, c=candidates: rel.validate_labels(v, c),
                    salt=f"rel-labels|{cat}|{sub}|{qtype}|{k}", max_attempts=rcfg["max_attempts"],
                    tag="relevance/labels", **rcfg["labels"],
                )
                for k in ("a", "b")
            )
        )  # fmt: skip
        query_rows.append({"query": query, "query_type": qtype, "category": cat, "subcategory": sub,
                           "split": split})  # fmt: skip
        for p in candidates:
            a, b = labelings[0][p["product_id"]], labelings[1][p["product_id"]]
            pairs.append({"query": query, "query_type": qtype, "subcategory": sub, "split": split,
                          "product_id": p["product_id"], "label": a, "label_b": b, "agreed": a == b})  # fmt: skip
    return query_rows, pairs


async def main(args, cfg):
    out = Path(args.out or cfg["out_dir"])
    products = read_jsonl(
        Path(args.products) if args.products else Path(cfg["out_dir"]) / "catalog" / "products.jsonl"
    )
    groups = collections.defaultdict(list)
    for p in products:
        groups[(p["category"], p["subcategory"])].append(p)
    splits = rel.split_types(list(groups), cfg["seed"])
    keys = sorted(groups)[: args.max_types]
    client = LLMClient.from_yaml()
    queries, pairs, failures = [], [], []
    done, start = 0, time.perf_counter()

    async def run(key):
        nonlocal done
        try:
            pool = [p for p in products if splits[(p["category"], p["subcategory"])] == splits[key]]
            q, p = await process_type(client, *key, groups[key], pool, splits[key], cfg)
            queries.extend(q)
            pairs.extend(p)
        except Exception as exc:  # noqa: BLE001 - one failed product type must not stop the run; it is recorded
            failures.append({"category": key[0], "subcategory": key[1], "error": repr(exc)})
        done += 1
        if done % 20 == 0 or done == len(keys):
            print(f"  product types: {done}/{len(keys)} in {time.perf_counter() - start:.0f}s", flush=True)

    print(f"Relevance data for {len(keys)} product types")
    await asyncio.gather(*(run(k) for k in keys))

    queries.sort(
        key=lambda q: (q["category"], q["subcategory"], list(rel.QUERY_TYPES).index(q["query_type"]))
    )
    for i, q in enumerate(queries, 1):
        q["query_id"] = f"Q{i:04d}"
    qid = {(q["subcategory"], q["query_type"]): q["query_id"] for q in queries}
    for p in pairs:
        p["query_id"] = qid[(p["subcategory"], p["query_type"])]
    pairs.sort(key=lambda p: (p["query_id"], p["product_id"]))
    write_jsonl(out / "relevance" / "queries.jsonl", queries)
    write_jsonl(out / "relevance" / "pairs.jsonl", pairs)
    write_jsonl(out / "relevance" / "failures.jsonl", failures)

    agreed = [p for p in pairs if p["agreed"]]
    print(f"Done: {len(queries)} queries, {len(pairs)} pairs, {len(agreed)} agreed "
          f"({len(agreed) / max(1, len(pairs)):.0%}), {len(failures)} failed product types")  # fmt: skip
    print("  agreed label counts:", dict(collections.Counter(p["label"] for p in agreed)))
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-types", type=int, default=None)
    parser.add_argument("--products", help="products JSONL (default: the generated catalog)")
    parser.add_argument("--out", help="output root for a trial run (default: out_dir from the config)")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
