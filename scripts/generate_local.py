"""Batch generation on a local GPU, with the same settings as `generate` in train/modal_app.py.

Usage: python scripts/generate_local.py --model Qwen/Qwen3-4B-Instruct-2507 --input in.jsonl --output out.jsonl
       [--adapter <LoRA dir>] [--max-tokens 700] [--n 4 --temperature 0.8]
Needs vllm==0.34.0. Input rows are {"id", "messages"}; output rows are {"id", "output", "output_tokens"},
or {"id", "outputs"} when n > 1.
"""

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line]
    llm = LLM(model=args.model, max_model_len=args.max_model_len, enable_lora=args.adapter is not None,
              max_lora_rank=64, gpu_memory_utilization=0.9,
              limit_mm_per_prompt={"image": 0, "video": 0})  # fmt: skip
    params = SamplingParams(n=args.n, temperature=args.temperature,
                            top_p=0.95 if args.temperature > 0 else 1.0, max_tokens=args.max_tokens,
                            seed=1234)  # fmt: skip
    lora = LoRARequest("adapter", 1, args.adapter) if args.adapter else None
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for r in rows]  # fmt: skip
    start = time.perf_counter()
    outputs = llm.generate(prompts, params, lora_request=lora)
    if args.n == 1:
        results = [{"id": r["id"], "output": o.outputs[0].text, "output_tokens": len(o.outputs[0].token_ids)}
                   for r, o in zip(rows, outputs)]  # fmt: skip
    else:
        results = [{"id": r["id"], "outputs": [c.text for c in o.outputs]} for r, o in zip(rows, outputs)]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    seconds = round(time.perf_counter() - start, 1)
    print(json.dumps({"rows": len(rows), "seconds": seconds, "output": args.output}))


if __name__ == "__main__":
    main()
