"""Serving benchmark on a local GPU, with the same measurements as `benchmark` in train/modal_app.py.

Usage: python scripts/benchmark_serving.py --model <model dir> --name awq --input qa_test.jsonl --out-dir out/
Needs vllm==0.34.0. Writes <name>_qa_test.jsonl ({"id", "output"} rows, for scripts/score_outputs.py)
and prints the benchmark summary as one JSON line.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--latency-requests", type=int, default=50)
    args = parser.parse_args()

    weights_gb = sum(p.stat().st_size for p in Path(args.model).glob("*.safetensors")) / 1e9
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines()]
    llm = LLM(model=args.model, max_model_len=8192, gpu_memory_utilization=0.9)
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for r in rows]  # fmt: skip
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    llm.generate(prompts[:8], params)  # warm-up

    latencies, tokens = [], []
    for p in prompts[: args.latency_requests]:  # one request at a time
        t0 = time.perf_counter()
        out = llm.generate([p], params, use_tqdm=False)[0]
        latencies.append(time.perf_counter() - t0)
        tokens.append(len(out.outputs[0].token_ids))

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    batch_s = time.perf_counter() - t0
    out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.name}_qa_test.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": r["id"], "output": o.outputs[0].text}, ensure_ascii=False) + "\n"
                     for r, o in zip(rows, outputs))  # fmt: skip
    q = sorted(latencies)
    print(json.dumps({
        "name": args.name,
        "gpu": torch.cuda.get_device_name(0),
        "weights_gb": round(weights_gb, 2),
        "latency_p50_s": round(statistics.median(q), 3),
        "latency_p95_s": round(q[int(0.95 * (len(q) - 1))], 3),
        "single_stream_tok_per_s": round(sum(tokens) / sum(latencies), 1),
        "batch_requests": len(prompts),
        "batch_req_per_s": round(len(prompts) / batch_s, 2),
        "batch_out_tok_per_s": round(out_tokens / batch_s, 1),
    }))  # fmt: skip


if __name__ == "__main__":
    main()
