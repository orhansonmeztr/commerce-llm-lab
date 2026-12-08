"""Tool backend of the shopping assistant on Modal: product search, grounded Q&A and review summaries.

One GPU container holds the fine-tuned model (served with vLLM) and the two relevance encoders:
  search(query)            bi-encoder retrieval over the catalog, then cross-encoder reranking
  answer(product_id, q)    grounded Q&A as JSON with citations (fine-tuned model)
  summarize(product_id)    review summary with citations (fine-tuned model)
  route(conversation)      reads the latest customer turn and returns the intent as JSON

Deploy: modal deploy serve/assistant_backend.py   (the agent then looks it up by name)
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

VOL = "/vol"
MODEL = "runs/final/qwen3-4b-commerce-awq"
volume = modal.Volume.from_name("commerce-llm-lab")
app = modal.App("commerce-llm-lab-assistant")
image = (
    modal.Image.debian_slim(python_version="3.12")
    # The FlashInfer sampler JIT-compiles at startup and fails on this image's CUDA headers.
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .uv_pip_install("vllm==0.34.0", "pyyaml>=6.0")
    .add_local_python_source("commerce_llm_lab")
)

ROUTE_PROMPT = """You route messages in a shopping assistant. Read the conversation and the products the
assistant has shown, then classify the customer's LAST message.

PRODUCTS SHOWN (numbered as the customer saw them)
{shown}

CONVERSATION
{conversation}

Return only JSON with these keys:
- "intent": one of "search", "select", "question", "summary", "end"
- "query": the search query when the intent is search, otherwise null
- "max_price": the highest price in USD the customer will pay, or null if they gave none
- "product_number": number of the shown product the customer's LAST message is about (1, 2, ...), which
  may differ from the product of earlier messages, or null
- "question": the customer's question about that product, in their words, when the intent is question,
  otherwise null
Intents:
- search: the customer describes what they need or wants other options
- select: the customer picks one shown product without asking anything about it yet
- question: the customer asks something about one shown product
- summary: the customer asks what reviewers think overall about one shown product
- end: the customer is done"""


# One container: requests queue instead of starting more GPUs (the vLLM engine serves one call at a time).
@app.cls(image=image, gpu="L4", volumes={VOL: volume}, scaledown_window=600, timeout=3600, max_containers=1)
class Assistant:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        from vllm import LLM, SamplingParams

        from commerce_llm_lab.data.common import read_jsonl

        self.products = {p["product_id"]: p for p in read_jsonl(Path(VOL) / "data/final/products.jsonl")}
        self.ids = sorted(self.products)
        self.llm = LLM(model=str(Path(VOL) / MODEL), max_model_len=8192, gpu_memory_utilization=0.7)
        self.tokenizer = self.llm.get_tokenizer()
        self.greedy = SamplingParams(temperature=0.0, max_tokens=700)
        rel = Path(VOL) / "runs/relevance"
        self.bi_tok = AutoTokenizer.from_pretrained(str(rel / "bi-model"))
        self.bi = AutoModel.from_pretrained(str(rel / "bi-model")).cuda().eval()
        self.ce_tok = AutoTokenizer.from_pretrained(str(rel / "cross-model"))
        self.ce = AutoModelForSequenceClassification.from_pretrained(str(rel / "cross-model")).cuda().eval()
        with torch.no_grad():
            self.doc_emb = torch.cat([self._embed([self._card(self.products[i]) for i in self.ids[k : k + 256]])
                                      for k in range(0, len(self.ids), 256)])  # fmt: skip

    @staticmethod
    def _card(p: dict) -> str:
        attrs = "; ".join(f"{k}: {v}" for k, v in list(p["attributes"].items())[:4])
        return f"{p['title']} | {p['brand']} | ${p['price_usd']} | {p['subcategory']} | {attrs}"

    def _embed(self, texts: list[str]):
        import torch.nn.functional as F

        enc = self.bi_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(
            "cuda"
        )
        return F.normalize(self.bi(**enc).last_hidden_state[:, 0], dim=-1)

    def _generate(self, messages: list[dict]) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)  # fmt: skip
        return self.llm.generate([prompt], self.greedy, use_tqdm=False)[0].outputs[0].text

    @modal.method()
    def search(
        self, query: str, max_price: float | None = None, k: int = 3, candidates: int = 20
    ) -> list[dict]:
        import torch

        gains = torch.tensor([3.0, 2.0, 1.0, 0.0], device="cuda")  # exact, substitute, complement, irrelevant
        with torch.no_grad():
            sims = (self.doc_emb @ self._embed([query])[0]).float()
            if max_price:  # a stated budget is a hard filter, with 10% slack
                prices = torch.tensor([self.products[i]["price_usd"] for i in self.ids], device="cuda")
                sims = sims.masked_fill(prices > max_price * 1.1, float("-inf"))
            top = [i for i in sims.topk(candidates).indices.tolist() if sims[i] > float("-inf")]
            cards = [self._card(self.products[self.ids[i]]) for i in top]
            enc = self.ce_tok([query] * len(cards), cards, padding=True, truncation=True, max_length=256,
                              return_tensors="pt").to("cuda")  # fmt: skip
            scores = (self.ce(**enc).logits.float().softmax(-1) @ gains).tolist()
        ranked = sorted(zip(top, scores), key=lambda x: -x[1])[:k]
        out = []
        for i, score in ranked:
            p = self.products[self.ids[i]]
            out.append({"product_id": p["product_id"], "title": p["title"], "brand": p["brand"],
                        "price_usd": p["price_usd"], "subcategory": p["subcategory"],
                        "score": round(score, 3)})  # fmt: skip
        return out

    @modal.method()
    def answer(self, product_id: str, question: str) -> dict:
        from commerce_llm_lab import tasks

        item = {"question": question, "answerable": True, "answer": "", "citations": []}
        raw = self._generate(tasks.qa_messages(self.products[product_id], item, with_target=False))
        return {"raw": raw, "parsed": tasks.parse_qa(raw)}

    @modal.method()
    def summarize(self, product_id: str) -> str:
        from commerce_llm_lab import tasks

        return self._generate(tasks.summary_messages(self.products[product_id]))

    @modal.method()
    def route(self, conversation: str, shown: list[dict]) -> dict:
        from commerce_llm_lab.data.common import parse_json

        listing = "\n".join(
            f"{n}. {p['title']} ({p['brand']}, ${p['price_usd']})" for n, p in enumerate(shown, 1)
        )
        prompt = ROUTE_PROMPT.format(shown=listing or "(none yet)", conversation=conversation)
        raw = self._generate([{"role": "user", "content": prompt}])
        try:
            value = parse_json(raw)
        except (json.JSONDecodeError, ValueError):
            value = None
        return (
            value if isinstance(value, dict) else {"intent": "search", "query": conversation.splitlines()[-1]}
        )
