"""Generate the synthetic catalog: product types, product briefs, then product pages with reviews.

All LLM calls are cached, so re-running is free and resumes after a failure. Outputs (JSONL) go to
<out_dir>/catalog/. Use the --max-* flags for a small trial run.
"""

import argparse
import asyncio
import random
import time
from pathlib import Path

import yaml

from commerce_llm_lab.data import catalog
from commerce_llm_lab.data.common import chat_json, write_jsonl
from commerce_llm_lab.llm import LLMClient


async def gather_with_progress(label: str, coros: list) -> list:
    done, start, results = 0, time.perf_counter(), [None] * len(coros)

    async def run(i, coro):
        nonlocal done
        try:
            results[i] = await coro
        except Exception as exc:  # noqa: BLE001 - one failed item must not stop the run; it is recorded
            results[i] = exc
        done += 1
        if done % 50 == 0 or done == len(coros):
            print(f"  {label}: {done}/{len(coros)} in {time.perf_counter() - start:.0f}s", flush=True)

    await asyncio.gather(*(run(i, c) for i, c in enumerate(coros)))
    return results


async def main(args, cfg):
    gen = cfg["generation"]
    params = {
        "reasoning_effort": gen["reasoning_effort"],
        "max_completion_tokens": gen["max_completion_tokens"],
    }
    attempts = gen["max_attempts"]
    out = Path(cfg["out_dir"]) / "catalog"
    client = LLMClient.from_yaml()
    failures = []

    categories = cfg["categories"][: args.max_categories]
    n_sub = cfg["subcategories_per_category"]
    n_prod = cfg["products_per_subcategory"]

    # Step 1: product types per category.
    print(f"Step 1: product types for {len(categories)} categories")
    subs = await gather_with_progress(
        "types",
        [
            chat_json(
                client, "generator", catalog.subcategory_prompt(c, n_sub),
                lambda v: catalog.validate_subcategories(v, n_sub),
                salt=f"subcat|{c}", max_attempts=attempts, tag="catalog/types", **params,
            )
            for c in categories
        ],
    )  # fmt: skip
    pairs = []
    for c, s in zip(categories, subs):
        if isinstance(s, Exception):
            failures.append({"step": "types", "category": c, "error": repr(s)})
            continue
        pairs += [(c, sub.strip()) for sub in s[: args.max_subcategories]]
    write_jsonl(out / "subcategories.jsonl", ({"category": c, "subcategory": s} for c, s in pairs))

    # Step 2: product briefs per product type. The price tiers are shuffled per type, from the seed.
    print(f"Step 2: product briefs for {len(pairs)} product types")
    tier_lists = []
    for c, s in pairs:
        rng = random.Random(f"{cfg['seed']}|tiers|{c}|{s}")
        tiers = [catalog.PRICE_TIERS[i % len(catalog.PRICE_TIERS)] for i in range(n_prod)]
        rng.shuffle(tiers)
        tier_lists.append(tiers)
    brief_lists = await gather_with_progress(
        "briefs",
        [
            chat_json(
                client, "generator", catalog.brief_prompt(c, s, tiers),
                lambda v: catalog.validate_briefs(v, n_prod),
                salt=f"briefs|{c}|{s}", max_attempts=attempts, tag="catalog/briefs", **params,
            )
            for (c, s), tiers in zip(pairs, tier_lists)
        ],
    )  # fmt: skip
    briefs = []
    for (c, s), tiers, bl in zip(pairs, tier_lists, brief_lists):
        if isinstance(bl, Exception):
            failures.append({"step": "briefs", "category": c, "subcategory": s, "error": repr(bl)})
            continue
        for b, tier in list(zip(bl, tiers))[: args.max_products]:
            briefs.append({**b, "category": c, "subcategory": s, "tier": tier})
    briefs, dropped = catalog.dedupe_briefs(briefs)
    write_jsonl(out / "briefs.jsonl", briefs)
    print(f"  kept {len(briefs)} briefs, dropped {len(dropped)} duplicates")

    # Step 3: product page and reviews per brief. Review specs come from the seed, not from the model.
    print(f"Step 3: product pages and reviews for {len(briefs)} products")
    jobs = []
    for b in briefs:
        rng = random.Random(f"{cfg['seed']}|reviews|{b['category']}|{b['subcategory']}|{b['title']}")
        quality, specs = catalog.sample_review_specs(rng, cfg["reviews"])
        jobs.append((b, quality, specs))
    pages = await gather_with_progress(
        "products",
        [
            chat_json(
                client, "generator", catalog.product_prompt(b["category"], b["subcategory"], b, specs),
                lambda v, specs=specs: catalog.validate_product(v, specs),
                salt=f"product|{b['category']}|{b['subcategory']}|{b['title']}", max_attempts=attempts,
                tag="catalog/products", **params,
            )
            for b, _, specs in jobs
        ],
    )  # fmt: skip
    products = []
    for i, ((b, quality, specs), page) in enumerate(zip(jobs, pages)):
        pid = (
            f"P{i + 1:04d}"  # from the brief's position, so ids stay stable when a failed product is retried
        )
        if isinstance(page, Exception):
            failures.append({"step": "products", "product_id": pid, "title": b["title"], "error": repr(page)})
            continue
        products.append(catalog.build_product(pid, b["category"], b["subcategory"], b, page, quality, specs))
    write_jsonl(out / "products.jsonl", products)
    write_jsonl(out / "failures.jsonl", failures)

    n_reviews = sum(len(p["reviews"]) for p in products)
    print(f"Done: {len(products)} products, {n_reviews} reviews, {len(failures)} failures")
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-categories", type=int, default=None)
    parser.add_argument("--max-subcategories", type=int, default=None, help="per category")
    parser.add_argument("--max-products", type=int, default=None, help="per product type")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
