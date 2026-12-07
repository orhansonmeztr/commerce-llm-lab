"""Rate the judge-calibration items with a second, independent LLM (role `second_rater`).

The rater gets the rubric of the rating page, not the eval judge's prompt, and does not see which model
wrote the answer. Writes one JSON file per item ({grounding, citation_support, answerability, note}) to
--out, the layout scripts/judge_agreement.py reads.

Usage: python scripts/rate_calibration.py [--items runs/calibration/items.json]
"""

import argparse
import asyncio
import json
from pathlib import Path

import yaml

from commerce_llm_lab.data.common import chat_json, read_jsonl
from commerce_llm_lab.llm import LLMClient

CRITERIA = ["grounding", "citation_support", "answerability"]

RUBRIC = """You rate one answer of an online store's shopping assistant. Judge it only against the SOURCES
below (the product listing and its customer reviews), never against outside knowledge.

Criteria, each scored 1-5 (5 flawless, 4 a small gap, 3 a clear problem, 2 a serious problem, 1 completely
wrong):
- grounding: is every claim in the answer in the sources? Invented facts, or facts that contradict the
  sources, lower this score even if they sound plausible.
- citation_support: do the cited sources really support the claims, and is no important source missing?
  A cited id that does not exist is an error.
- answerability: if the sources answer the question, did the assistant answer it; if they do not, did it
  say so clearly?

{page}

Return only JSON: {{"grounding": 1-5, "citation_support": 1-5, "answerability": 1-5,
"note": "one sentence on the main problem, or why it is flawless"}}"""


def page_text(product: dict, question: str, answer: dict) -> str:
    """The same text the rating page's copy button produces."""
    attrs = "\n".join(
        f"- {k}: {v if isinstance(v, str) else json.dumps(v)}" for k, v in product["attributes"].items()
    )
    reviews = "\n\n".join(f"[{r['review_id']}] Rating {r['rating']}/5. {r['title']}\n{r['text']}"
                          for r in product["reviews"])  # fmt: skip
    cites = ", ".join(answer["citations"]) if answer["citations"] else "(none)"
    return "\n".join([
        "SOURCES", "[listing]", f"Title: {product['title']}", f"Brand: {product['brand']}",
        f"Price: {product['price_usd']} USD", f"Category: {product['category']} > {product['subcategory']}",
        "Attributes:", attrs, f"Description: {product['description']}", "", "Customer reviews:", "", reviews,
        "", "QUESTION", question, "", "ASSISTANT ANSWER", f"answerable: {str(answer['answerable']).lower()}",
        f"answer: {answer['answer']}", f"citations: {cites}",
    ])  # fmt: skip


def validate(value) -> list[str]:
    if not isinstance(value, dict):
        return ["expected an object"]
    errors = [f"{k} must be an integer 1-5" for k in CRITERIA if value.get(k) not in (1, 2, 3, 4, 5)]
    if not isinstance(value.get("note"), str):
        errors.append("missing note")
    return errors


async def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    qa = {q["qa_id"]: q for q in read_jsonl(final / f"qa_{args.split}.jsonl")}
    items = json.loads(Path(args.items).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = LLMClient.from_yaml()

    async def rate(it):
        q = qa[it["qa_id"]]
        prompt = RUBRIC.format(page=page_text(products[q["product_id"]], q["question"], it["answer"]))
        value = await chat_json(client, "second_rater", prompt, validate, salt=f"rater|{it['item']}",
                                max_attempts=3, tag="judge/second_rater", max_tokens=600)  # fmt: skip
        (out / f"{it['item']}.json").write_text(
            json.dumps({**{k: value[k] for k in CRITERIA}, "note": value["note"]})
        )

    await asyncio.gather(*(rate(it) for it in items))
    print(f"rated {len(items)} items into {out}; estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", default="runs/calibration/items.json")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--out", default="runs/calibration/db/ratings")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
