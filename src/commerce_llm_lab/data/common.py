"""Helpers shared by the data generation steps: JSON parsing, validated LLM calls and JSONL files."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from commerce_llm_lab.llm import LLMClient

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class GenerationFailed(RuntimeError):
    pass


def parse_json(text: str) -> Any:
    """Parse a JSON value from model output, tolerating code fences and text around the JSON."""
    text = _FENCE.sub("", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if not starts:
            raise
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start : end + 1])


async def chat_json(
    client: LLMClient,
    role: str,
    prompt: str,
    validate: Callable[[Any], list[str]],
    *,
    salt: str,
    max_attempts: int,
    tag: str,
    **params: Any,
) -> Any:
    """Ask for JSON and re-sample (with a new cache salt) until `validate` returns no errors."""
    errors: list[str] = []
    for attempt in range(max_attempts):
        result = await client.chat(
            role,
            [{"role": "user", "content": prompt}],
            cache_salt=f"{salt}#{attempt}",
            tag=tag,
            **params,
        )
        try:
            value = parse_json(result.text)
        except json.JSONDecodeError as exc:
            errors = [f"invalid JSON: {exc}"]
            continue
        errors = validate(value)
        if not errors:
            return value
    raise GenerationFailed(f"{salt}: {errors[:3]}")


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
