"""GPU jobs on Modal: batch generation with vLLM and LoRA fine-tuning with TRL.

Data, the Hugging Face cache and training outputs live on one Modal Volume ("commerce-llm-lab"):
  /vol/data/...      uploaded with `modal volume put commerce-llm-lab <local> data/...`
  /vol/hf/...        Hugging Face cache, so models are downloaded once
  /vol/runs/<name>/  adapters, checkpoints, logs and generations

Examples:
  modal run train/modal_app.py::generate_cli --model Qwen/Qwen3.5-2B --input data/eval/qa_val_sample.jsonl \
      --output runs/bakeoff/qwen3.5-2b.jsonl
  modal run train/modal_app.py::generate_many_cli --models Qwen/Qwen3.5-2B,Qwen/Qwen3-4B-Instruct-2507 \
      --input data/eval/qa_val_sample.jsonl --output-dir runs/bakeoff
  modal run train/modal_app.py::sft_cli --model Qwen/Qwen3-4B-Instruct-2507 --run-name sft-qwen3-4b
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "commerce-llm-lab"
VOL = "/vol"
GPU = os.environ.get("CLL_GPU", "H100")  # set CLL_GPU=L4 for cheap trial runs

volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
app = modal.App(APP_NAME)

base = modal.Image.debian_slim(python_version="3.12").env(
    {"HF_HOME": f"{VOL}/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"}
)
train_image = base.uv_pip_install(
    "torch==2.15.0",
    "transformers==5.23.0",
    "trl==1.18.2",
    "peft==0.22.0",
    "datasets==5.2.0",
    "accelerate==1.16.0",
    "hf_transfer",
)
vllm_image = base.uv_pip_install("vllm==0.34.0", "hf_transfer")


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


# --- Batch generation ---------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu=GPU, volumes={VOL: volume}, timeout=3 * 3600)
def generate(model: str, input_path: str, output_path: str, adapter: str | None = None,
             max_tokens: int = 1024, max_model_len: int = 8192, n: int = 1,
             temperature: float = 0.0) -> dict:  # fmt: skip
    """Generation for chat rows {"id", "messages"} (messages without the assistant turn).

    Greedy by default. With n > 1, n samples per row are drawn at `temperature`, and each output row
    carries an "outputs" list instead of a single "output".
    """
    import time

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = read_jsonl(Path(VOL) / input_path)
    llm = LLM(model=model, max_model_len=max_model_len, enable_lora=adapter is not None, max_lora_rank=64,
              gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 0, "video": 0})  # fmt: skip
    params = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                            max_tokens=max_tokens, seed=1234)  # fmt: skip
    lora = LoRARequest("adapter", 1, str(Path(VOL) / adapter)) if adapter else None
    start = time.perf_counter()
    # Render the chat template here with thinking off, the same way as in `sft`.
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for r in rows
    ]
    outputs = llm.generate(prompts, params, lora_request=lora)
    seconds = time.perf_counter() - start
    if n == 1:
        results = [
            {"id": r["id"], "output": o.outputs[0].text, "output_tokens": len(o.outputs[0].token_ids)}
            for r, o in zip(rows, outputs)
        ]
    else:
        results = [{"id": r["id"], "outputs": [c.text for c in o.outputs]} for r, o in zip(rows, outputs)]
    write_jsonl(Path(VOL) / output_path, results)
    volume.commit()
    return {"rows": len(rows), "seconds": round(seconds, 1), "output": output_path}


@app.local_entrypoint()
def generate_many_cli(models: str, input: str, output_dir: str, max_tokens: int = 1024):
    """Run the same inputs through several models in parallel, e.g. to compare base models."""
    names = [m.strip() for m in models.split(",") if m.strip()]
    jobs = [(m, input, f"{output_dir}/{m.split('/')[-1]}.jsonl", None, max_tokens) for m in names]
    for (model, *_), result in zip(jobs, generate.starmap(jobs, return_exceptions=True)):
        print(model, "->", result if not isinstance(result, Exception) else f"FAILED: {result!r}"[:500])


@app.local_entrypoint()
def generate_cli(model: str, input: str, output: str, adapter: str = "", max_tokens: int = 1024, n: int = 1,
                 temperature: float = 0.0):  # fmt: skip
    print(generate.remote(model, input, output, adapter or None, max_tokens, n=n, temperature=temperature))


# --- Merging an adapter into its base model ----------------------------------------------------------


@app.function(image=train_image, gpu=GPU, volumes={VOL: volume}, timeout=3600)
def merge(model: str, adapter: str, output: str) -> dict:
    """Fold a LoRA adapter into the base weights (bf16) and save a standalone model with its tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
    merged = PeftModel.from_pretrained(base, str(Path(VOL) / adapter)).merge_and_unload()
    out = Path(VOL) / output
    merged.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(model).save_pretrained(str(out))
    volume.commit()
    return {"output": output, "files": sorted(p.name for p in out.iterdir())}


@app.local_entrypoint()
def merge_cli(model: str, adapter: str, output: str):
    print(merge.remote(model, adapter, output))


# --- Supervised fine-tuning ---------------------------------------------------------------------------


# One retry: if the container is preempted, training resumes from the last checkpoint on the volume.
@app.function(image=train_image, gpu=GPU, volumes={VOL: volume}, timeout=8 * 3600,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))  # fmt: skip
def sft(model: str, run_name: str, train_path: str = "data/final/sft_train.jsonl",
        val_path: str = "data/final/sft_val.jsonl", epochs: float = 2.0, max_steps: int = -1,
        lr: float = 2e-4, lora_r: int = 32, max_length: int = 4096, batch_size: int = 4,
        grad_accum: int = 4, max_val: int = 300) -> dict:  # fmt: skip
    """LoRA SFT in bf16. Loss is on the assistant answer only (prompt/completion format)."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    out = Path(VOL) / "runs" / run_name
    tokenizer = AutoTokenizer.from_pretrained(model)

    def render(messages, add_generation_prompt):
        # Thinking is off, exactly as at inference time (vLLM is called with enable_thinking=False).
        return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False,
                                             add_generation_prompt=add_generation_prompt)  # fmt: skip

    def to_prompt_completion(rows):
        """Render the chat template here, so training and inference see the same text."""
        items = []
        for r in rows:
            prompt = render(r["messages"][:-1], add_generation_prompt=True)
            full = render(r["messages"], add_generation_prompt=False)
            if not full.startswith(prompt):
                raise ValueError(f"chat template of {model} does not extend the prompt: {r['id']}")
            items.append({"prompt": prompt, "completion": full[len(prompt) :]})
        return Dataset.from_list(items)

    train_ds = to_prompt_completion(read_jsonl(Path(VOL) / train_path))
    val_ds = to_prompt_completion(read_jsonl(Path(VOL) / val_path)[:max_val])

    class CommitVolume(TrainerCallback):
        """Persist checkpoints to the volume as soon as they are written."""

        def on_save(self, args, state, control, **kwargs):
            volume.commit()

    config = SFTConfig(
        output_dir=str(out),
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # a float below 1 is a fraction of all steps
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=max_length,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        report_to="none",
        seed=1234,
        model_init_kwargs={"dtype": torch.bfloat16},
    )
    # All linear layers of the language model. Vision/audio towers of multimodal checkpoints are excluded:
    # the tasks are text-only, and vLLM rejects adapters that touch those towers.
    peft_config = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules="all-linear",
                             exclude_modules=r".*(visual|vision|audio|multi_modal_projector|mm_projector).*",
                             task_type="CAUSAL_LM")  # fmt: skip
    trainer = SFTTrainer(model=model, args=config, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tokenizer, peft_config=peft_config,
                         callbacks=[CommitVolume()])  # fmt: skip
    resume = any(out.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(out / "final"))
    metrics = {**result.metrics, **trainer.evaluate()}
    (out / "final" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "final" / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def sft_cli(model: str, run_name: str, max_steps: int = -1, epochs: float = 2.0, batch_size: int = 4,
            grad_accum: int = 4, max_val: int = 300, train: str = "data/final/sft_train.jsonl",
            val: str = "data/final/sft_val.jsonl"):  # fmt: skip
    print(sft.remote(model, run_name, train_path=train, val_path=val, epochs=epochs, max_steps=max_steps,
                     batch_size=batch_size, grad_accum=grad_accum, max_val=max_val))  # fmt: skip


# --- Preference optimization (DPO) --------------------------------------------------------------------


@app.function(image=train_image, gpu=GPU, volumes={VOL: volume}, timeout=6 * 3600,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))  # fmt: skip
def dpo(model: str, run_name: str, pairs_path: str = "data/dpo/pairs.jsonl", epochs: float = 2.0,
        lr: float = 2e-5, beta: float = 0.1, lora_r: int = 32, max_length: int = 4096, batch_size: int = 2,
        grad_accum: int = 8, val_fraction: float = 0.05) -> dict:  # fmt: skip
    """LoRA DPO on top of a merged SFT model; the frozen merged model is the reference policy."""
    import random

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import DPOConfig, DPOTrainer

    out = Path(VOL) / "runs" / run_name
    model_path = str(Path(VOL) / model) if (Path(VOL) / model).exists() else model
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def render(messages, add_generation_prompt):
        return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False,
                                             add_generation_prompt=add_generation_prompt)  # fmt: skip

    def to_pairs(rows):
        items = []
        for r in rows:
            prompt = render(r["prompt"], add_generation_prompt=True)
            texts = []
            for answer in (r["chosen"], r["rejected"]):
                full = render(
                    r["prompt"] + [{"role": "assistant", "content": answer}], add_generation_prompt=False
                )
                if not full.startswith(prompt):
                    raise ValueError(f"chat template does not extend the prompt: {r['id']}")
                texts.append(full[len(prompt) :])
            items.append({"prompt": prompt, "chosen": texts[0], "rejected": texts[1]})
        return Dataset.from_list(items)

    rows = read_jsonl(Path(VOL) / pairs_path)
    random.Random(1234).shuffle(rows)
    n_val = max(1, int(len(rows) * val_fraction))
    train_ds, val_ds = to_pairs(rows[n_val:]), to_pairs(rows[:n_val])

    class CommitVolume(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            volume.commit()

    config = DPOConfig(
        output_dir=str(out),
        num_train_epochs=epochs,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        beta=beta,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=max_length,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        report_to="none",
        seed=1234,
        model_init_kwargs={"dtype": torch.bfloat16},
    )
    peft_config = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules="all-linear",
                             exclude_modules=r".*(visual|vision|audio|multi_modal_projector|mm_projector).*",
                             task_type="CAUSAL_LM")  # fmt: skip
    trainer = DPOTrainer(model=model_path, args=config, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tokenizer, peft_config=peft_config,
                         callbacks=[CommitVolume()])  # fmt: skip
    resume = any(out.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(out / "final"))
    metrics = {**result.metrics, **trainer.evaluate(), "train_pairs": len(train_ds), "val_pairs": len(val_ds)}
    (out / "final" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "final" / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def dpo_cli(model: str, run_name: str, pairs: str = "data/dpo/pairs.jsonl", epochs: float = 2.0, lr: float = 2e-5,
            beta: float = 0.1):  # fmt: skip
    print(dpo.remote(model, run_name, pairs_path=pairs, epochs=epochs, lr=lr, beta=beta))


# --- Relevance encoders --------------------------------------------------------------------------------

REL_LABELS = ["exact", "substitute", "complement", "irrelevant"]
REL_SIMILARITY = {"exact": 1.0, "substitute": 0.6, "complement": 0.3, "irrelevant": 0.0}
REL_GAIN = {"exact": 3.0, "substitute": 2.0, "complement": 1.0, "irrelevant": 0.0}


def _product_text(p: dict) -> str:
    attrs = "; ".join(f"{k}: {v}" for k, v in list(p["attributes"].items())[:4])
    return f"{p['title']} | {p['brand']} | ${p['price_usd']} | {p['subcategory']} | {attrs}"


@app.function(image=train_image, gpu=GPU, volumes={VOL: volume}, timeout=3 * 3600)
def relevance_encoder(kind: str, model: str, epochs: int = 2, lr: float = 2e-5, batch_size: int = 32,
                      max_length: int = 256) -> dict:  # fmt: skip
    """Train a bi-encoder (graded cosine similarity, CoSENT loss) or a 4-class cross-encoder on the
    agreed relevance pairs, then score the test pairs. Writes runs/relevance/<kind>_test.jsonl."""
    import random
    import time

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    final = Path(VOL) / "data" / "final"
    products = {p["product_id"]: p for p in read_jsonl(final / "products.jsonl")}
    train = read_jsonl(final / "relevance_train.jsonl")
    test = read_jsonl(final / "relevance_test.jsonl")
    tok = AutoTokenizer.from_pretrained(model)
    torch.manual_seed(1234)
    random.seed(1234)
    dev = "cuda"

    if kind == "bi":
        net = AutoModel.from_pretrained(model).to(dev)

        def embed(texts):
            enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(
                dev
            )
            out = net(**enc).last_hidden_state[:, 0]  # CLS pooling, as bge models are trained
            return F.normalize(out, dim=-1)

        def step_loss(batch):
            q = embed([b["query"] for b in batch])
            d = embed([_product_text(products[b["product_id"]]) for b in batch])
            sim = (q * d).sum(-1) * 20.0
            target = torch.tensor([REL_SIMILARITY[b["label"]] for b in batch], device=dev)
            diff = sim[None, :] - sim[:, None]  # CoSENT: pairs with higher target should score higher
            mask = (target[:, None] > target[None, :]).float()
            diff = diff - (1 - mask) * 1e12
            return torch.logsumexp(torch.cat([torch.zeros(1, device=dev), diff.flatten()]), dim=0)
    else:
        net = AutoModelForSequenceClassification.from_pretrained(
            model, num_labels=len(REL_LABELS), ignore_mismatched_sizes=True
        ).to(dev)

        def logits_for(batch):
            enc = tok([b["query"] for b in batch], [_product_text(products[b["product_id"]]) for b in batch],
                      padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(dev)  # fmt: skip
            return net(**enc).logits

        def step_loss(batch):
            target = torch.tensor([REL_LABELS.index(b["label"]) for b in batch], device=dev)
            return F.cross_entropy(logits_for(batch), target)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.1)
    net.train()
    losses = [0.0]  # epochs=0 scores the untrained model, as a zero-shot reference
    for _ in range(epochs):
        random.shuffle(train)
        for i in range(0, len(train), batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = step_loss(train[i : i + batch_size])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())

    net.eval()
    rows = []
    start = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(test), 128):
            batch = test[i : i + 128]
            if kind == "bi":
                q = embed([b["query"] for b in batch])
                d = embed([_product_text(products[b["product_id"]]) for b in batch])
                for b, s in zip(batch, (q * d).sum(-1).float().tolist()):
                    rows.append({"id": f"{b['query_id']}|{b['product_id']}", "score": s})
            else:
                probs = logits_for(batch).float().softmax(-1).tolist()
                for b, p in zip(batch, probs):
                    rows.append({"id": f"{b['query_id']}|{b['product_id']}",
                                 "score": sum(pk * REL_GAIN[lab] for pk, lab in zip(p, REL_LABELS)),
                                 "label": REL_LABELS[max(range(len(p)), key=lambda k: p[k])]})  # fmt: skip
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    name = kind if epochs > 0 else f"{kind}-zeroshot"
    write_jsonl(Path(VOL) / "runs" / "relevance" / f"{name}_test.jsonl", rows)
    if epochs > 0:  # keep the trained encoder for the shopping assistant
        net.save_pretrained(str(Path(VOL) / "runs" / "relevance" / f"{kind}-model"))
        tok.save_pretrained(str(Path(VOL) / "runs" / "relevance" / f"{kind}-model"))
    volume.commit()
    return {"kind": kind, "train_pairs": len(train), "test_pairs": len(rows), "final_loss": round(sum(losses[-50:]) / len(losses[-50:]), 4),
            "test_seconds": round(seconds, 2), "pairs_per_second": round(len(rows) / seconds, 1)}  # fmt: skip


@app.local_entrypoint()
def relevance_cli(kind: str, model: str, epochs: int = 2):
    print(relevance_encoder.remote(kind, model, epochs=epochs))


# --- Quantization and serving benchmark ----------------------------------------------------------------

# llm-compressor pins older torch/transformers than training uses, so it gets its own image.
quant_image = base.uv_pip_install(
    "torch==2.14.1", "transformers==5.21.0", "llmcompressor==0.15.0", "compressed-tensors==0.20.1",
    "datasets==5.2.0", "accelerate==1.16.0", "hf_transfer",
)  # fmt: skip


@app.function(image=quant_image, gpu=GPU, volumes={VOL: volume}, timeout=2 * 3600)
def quantize_awq(model: str, output: str, calibration_path: str = "data/final/sft_train.jsonl",
                 num_samples: int = 256, max_seq_length: int = 2048) -> dict:  # fmt: skip
    """4-bit weight quantization (AWQ, W4A16) calibrated on our own training conversations."""
    import random

    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.awq import AWQModifier
    from transformers import AutoTokenizer

    model_path = str(Path(VOL) / model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    rows = read_jsonl(Path(VOL) / calibration_path)
    random.Random(1234).shuffle(rows)
    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False)
             for r in rows[:num_samples]]  # fmt: skip
    ds = Dataset.from_list([{"text": t} for t in texts])
    recipe = [AWQModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
    out = Path(VOL) / output
    oneshot(model=model_path, dataset=ds, recipe=recipe, max_seq_length=max_seq_length,
            num_calibration_samples=len(texts), output_dir=str(out))  # fmt: skip
    tokenizer.save_pretrained(str(out))
    volume.commit()
    return {"output": output, "files": sorted(p.name for p in out.iterdir())}


@app.local_entrypoint()
def quantize_cli(model: str, output: str):
    print(quantize_awq.remote(model, output))


@app.function(image=vllm_image, gpu=GPU, volumes={VOL: volume}, timeout=2 * 3600)
def benchmark(model: str, name: str, input_path: str = "data/eval/qa_test.jsonl", max_tokens: int = 700,
              latency_requests: int = 50) -> dict:  # fmt: skip
    """Serve a model with vLLM and measure quality outputs, latency at concurrency 1, and batch throughput."""
    import statistics
    import time

    import torch
    from vllm import LLM, SamplingParams

    model_path = str(Path(VOL) / model) if (Path(VOL) / model).exists() else model
    weights_gb = sum(p.stat().st_size for p in Path(model_path).glob("*.safetensors")) / 1e9
    rows = read_jsonl(Path(VOL) / input_path)
    llm = LLM(model=model_path, max_model_len=8192, gpu_memory_utilization=0.9)
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for r in rows]  # fmt: skip
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    llm.generate(prompts[:8], params)  # warm-up

    latencies, tokens = [], []
    for p in prompts[:latency_requests]:  # one request at a time
        t0 = time.perf_counter()
        out = llm.generate([p], params, use_tqdm=False)[0]
        latencies.append(time.perf_counter() - t0)
        tokens.append(len(out.outputs[0].token_ids))

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    batch_s = time.perf_counter() - t0
    out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    write_jsonl(Path(VOL) / "runs" / "serve" / f"{name}_qa_test.jsonl",
                [{"id": r["id"], "output": o.outputs[0].text} for r, o in zip(rows, outputs)])  # fmt: skip
    volume.commit()
    q = sorted(latencies)
    return {
        "name": name,
        "gpu": torch.cuda.get_device_name(0),
        "weights_gb": round(weights_gb, 2),
        "latency_p50_s": round(statistics.median(q), 3),
        "latency_p95_s": round(q[int(0.95 * (len(q) - 1))], 3),
        "single_stream_tok_per_s": round(sum(tokens) / sum(latencies), 1),
        "batch_requests": len(prompts),
        "batch_req_per_s": round(len(prompts) / batch_s, 2),
        "batch_out_tok_per_s": round(out_tokens / batch_s, 1),
    }


@app.local_entrypoint()
def benchmark_cli(model: str, name: str):
    print(benchmark.remote(model, name))
