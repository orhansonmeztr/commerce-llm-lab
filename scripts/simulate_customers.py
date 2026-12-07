"""Evaluate the shopping assistant with simulated customers.

Each conversation has a hidden target product from the test split and one question from that product's
test Q&A items. The customer_sim model plays the customer: it describes the need without naming the
product, picks the target when the assistant shows it, asks the question and ends the conversation.
The assistant is the LangGraph agent with the deployed Modal backend. The eval_judge scores the final
answer. Results: runs/agent/conversations.jsonl and runs/agent/summary.json.
"""

import argparse
import asyncio
import collections
import json
import random
from pathlib import Path

import modal
import yaml

from commerce_llm_lab import agent, judge
from commerce_llm_lab.data.common import chat_json, read_jsonl, write_jsonl
from commerce_llm_lab.llm import LLMClient

CUSTOMER_PARAMS = {"reasoning_effort": "none", "max_completion_tokens": 300}
JUDGE_PARAMS = {"reasoning_effort": "low", "max_completion_tokens": 3000}
MAX_TURNS = 10

CUSTOMER_PROMPT = """You role-play a customer of an online store in a test of its shopping assistant.
Stay in character and write like a real shopper: short, natural messages.

What you want: a {subcategory}. Things you care about: {needs}. Budget: up to about ${budget}.
Never mention brand names or the exact product title.
The product you would recognize as right (secret, never reveal it): "{title}" by {brand}.

Plan:
1. Describe what you need in your own words.
2. When the assistant lists products: if the secret product is listed, say you're interested in it by its
   number. If it is not listed, ask for other options and describe your need differently. After three
   lists without it, pick the closest option by its number.
3. Once you have picked a product, ask this question in your own words: "{question}"
4. After the assistant answers, write a short closing message and end it with [DONE].

CONVERSATION SO FAR
{conversation}

Write only your next message."""


def pick_targets(products, qa_test, n, seed):
    by_cat = collections.defaultdict(list)
    for p in products.values():
        if p["product_id"] in qa_test:
            by_cat[p["category"]].append(p)
    rng = random.Random(f"{seed}|agent-sim")
    per_cat = max(1, n // len(by_cat))
    targets = []
    for cat, items in sorted(by_cat.items()):
        for p in rng.sample(sorted(items, key=lambda x: x["product_id"]), min(per_cat, len(items))):
            targets.append((p, rng.choice(qa_test[p["product_id"]])))
    return targets[:n]


async def run_conversation(client, graph, product, qa_item, idx):
    needs = "; ".join(f"{k}: {v}" for k, v in list(product["attributes"].items())[:3])
    state, done = {}, False
    for turn in range(MAX_TURNS):
        prompt = CUSTOMER_PROMPT.format(
            subcategory=product["subcategory"], needs=needs, budget=round(product["price_usd"] * 1.2),
            title=product["title"], brand=product["brand"], question=qa_item["question"],
            conversation=agent.transcript(state.get("history", [])) or "(the conversation has not started)",
        )  # fmt: skip
        res = await client.chat("customer_sim", [{"role": "user", "content": prompt}],
                                cache_salt=f"agent-sim|{idx}|{turn}", tag="agent/customer", **CUSTOMER_PARAMS)  # fmt: skip
        message = res.text.strip()
        done = "[DONE]" in message
        message = message.replace("[DONE]", "").strip()
        if done and not message:
            break
        state = await asyncio.to_thread(agent.take_turn, graph, state, message or "...")
        if done:
            break
    return state, done


async def evaluate(client, products, state, done, product, qa_item):
    trace = state.get("trace", [])
    shown = {pid for t in trace if t["tool"] == "search" for pid in t["results"]}
    answers = [t for t in trace if t["tool"] == "answer"]
    row = {
        "target": product["product_id"],
        "question_type": qa_item["type"],
        "reference_answerable": qa_item["answerable"],
        "customer_turns": sum(1 for m in state.get("history", []) if m["role"] == "customer"),
        "ended_by_customer": done,
        "searches": sum(1 for t in trace if t["tool"] == "search"),
        "target_shown": product["product_id"] in shown,
        "answered": bool(answers),
        "answered_target": bool(answers) and answers[-1]["product_id"] == product["product_id"],
        "history": state.get("history", []),
        "trace": trace,
    }
    if answers:
        last = answers[-1]
        prompt = judge.qa_judge_prompt(products[last["product_id"]], last["question"], last["raw"])
        try:
            scores = await chat_json(client, "eval_judge", prompt,
                                     lambda v: judge.validate_scores(v, judge.QA_CRITERIA),
                                     salt=f"judge|agent|{product['product_id']}", max_attempts=3,
                                     tag="judge/agent", **JUDGE_PARAMS)  # fmt: skip
            row["judge"] = scores
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            row["judge_error"] = repr(exc)
    j = row.get("judge", {})
    row["success"] = row["answered_target"] and j.get("grounding", 0) >= 4 and j.get("answerability", 0) >= 4
    return row


async def main(args, cfg):
    final = Path(cfg["out_dir"]) / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    qa_test = collections.defaultdict(list)
    for q in read_jsonl(final / "qa_test.jsonl"):
        qa_test[q["product_id"]].append(q)
    targets = pick_targets(products, qa_test, args.n, cfg["seed"])

    backend = modal.Cls.from_name("commerce-llm-lab-assistant", "Assistant")()
    graph = agent.build_graph(backend, agent.modal_call_tool)
    client = LLMClient.from_yaml()
    sem = asyncio.Semaphore(args.concurrency)

    async def one(idx, product, qa_item):
        async with sem:
            try:
                state, done = await run_conversation(client, graph, product, qa_item, idx)
                row = await evaluate(client, products, state, done, product, qa_item)
            except Exception as exc:  # noqa: BLE001 - a failed conversation is recorded
                row = {"target": product["product_id"], "error": repr(exc), "success": False}
            print(f"  {idx + 1}/{len(targets)} {product['product_id']} success={row['success']}", flush=True)
            return row

    rows = await asyncio.gather(*(one(i, p, q) for i, (p, q) in enumerate(targets)))
    out = Path(args.out_dir)
    write_jsonl(out / "conversations.jsonl", rows)
    ok = [r for r in rows if "error" not in r]
    judged = [r["judge"] for r in ok if "judge" in r]
    n = len(rows)
    summary = {
        "conversations": n,
        "errors": n - len(ok),
        "task_success": round(sum(r["success"] for r in rows) / n, 3),
        "target_shown": round(sum(r["target_shown"] for r in ok) / n, 3),
        "answered_target": round(sum(r["answered_target"] for r in ok) / n, 3),
        "ended_by_customer": round(sum(r["ended_by_customer"] for r in ok) / n, 3),
        "mean_customer_turns": round(sum(r["customer_turns"] for r in ok) / max(1, len(ok)), 2),
        "mean_searches": round(sum(r["searches"] for r in ok) / max(1, len(ok)), 2),
        "judge_final_answer": judge.mean_scores(judged, judge.QA_CRITERIA),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Estimated spend so far (ledger): ${client.spent_usd:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--out-dir", default="runs/agent")
    with open("configs/data.yaml") as f:
        config = yaml.safe_load(f)
    asyncio.run(main(parser.parse_args(), config))
