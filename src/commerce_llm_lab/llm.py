"""Provider-agnostic LLM client with an on-disk cache, a cost ledger and a spending cap.

Every request goes through an OpenAI-compatible chat completions API. Responses are cached on disk,
keyed by a hash of the model, its version, the messages and the parameters, so re-runs are free and
deterministic. Every uncached call is appended to a JSONL cost ledger.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# A transport sends one request to a named deployment of one provider and returns the raw response as a dict.
Transport = Callable[[str, dict], Awaitable[dict]]


class SpendingCapExceeded(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    usage: dict
    cost_usd: float
    cached: bool
    raw: dict


def cache_key(name: str, model_cfg: dict, messages: list[dict], params: dict, cache_salt: str | None) -> str:
    # Deployments of the same model and version are interchangeable, so they share cache entries.
    payload = {
        "model": name,
        "version": model_cfg.get("version"),
        "messages": messages,
        "params": params,
        "salt": cache_salt,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def usage_tokens(usage: dict) -> tuple[int, int, int]:
    """Return (prompt, completion, reasoning) tokens. Completion tokens include reasoning tokens."""
    reasoning = usage.get("reasoning_tokens") or (usage.get("completion_tokens_details") or {}).get(
        "reasoning_tokens", 0
    )
    return usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), reasoning or 0


def estimate_cost(model_cfg: dict, usage: dict) -> float:
    prompt, completion, _ = usage_tokens(usage)
    price = model_cfg["price_per_1m"]
    return (prompt * price["input"] + completion * price["output"]) / 1_000_000


def is_retryable(exc: Exception) -> bool:
    """Rate limits, timeouts, connection problems and server errors are retried; anything else is a bug."""
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in (408, 409, 429) or status >= 500
    return isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in (
        "APIConnectionError",
        "APITimeoutError",
    )


def retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    value = getattr(response, "headers", {}).get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def openai_transport(provider_cfg: dict) -> Transport:
    from openai import AsyncOpenAI

    base_url = os.environ[provider_cfg["base_url_env"]].rstrip("/") + "/" + provider_cfg["base_url_suffix"]
    api_key = os.environ[provider_cfg["api_key_env"]]
    headers = {provider_cfg["api_key_header"]: api_key} if provider_cfg.get("api_key_header") else None
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        default_headers=headers,
        max_retries=0,  # retries are handled by LLMClient, which can move to another deployment
        timeout=float(provider_cfg.get("timeout_s", 180)),
    )

    async def send(deployment: str, request: dict) -> dict:
        resp = await client.chat.completions.create(model=deployment, **request)
        return resp.model_dump()

    return send


class RateLimiter:
    """Client-side limit on requests and tokens per minute for one deployment (sliding 60 s window).

    A request is charged an estimated token count when it starts; `settle` replaces the estimate with the
    real usage once the response arrives.
    """

    WINDOW_S = 60.0

    def __init__(self, rpm: float | None, tpm: float | None, clock: Callable[[], float] = time.monotonic):
        self.rpm, self.tpm, self.clock = rpm, tpm, clock
        self.events: deque[list[float]] = deque()  # [start time, tokens]
        self._lock = asyncio.Lock()

    def wait_time(self, tokens: float) -> float:
        now = self.clock()
        while self.events and now - self.events[0][0] >= self.WINDOW_S:
            self.events.popleft()
        if not self.events:
            return 0.0
        over_rpm = self.rpm is not None and len(self.events) >= self.rpm
        over_tpm = self.tpm is not None and sum(e[1] for e in self.events) + tokens > self.tpm
        return self.events[0][0] + self.WINDOW_S - now if over_rpm or over_tpm else 0.0

    async def acquire(self, tokens: float) -> list[float]:
        async with self._lock:
            while (wait := self.wait_time(tokens)) > 0:
                await asyncio.sleep(wait)
            event = [self.clock(), tokens]
            self.events.append(event)
            return event

    @staticmethod
    def settle(event: list[float], tokens: float) -> None:
        event[1] = tokens


def estimate_request_tokens(request: dict, expected_output: float) -> float:
    return len(json.dumps(request["messages"])) / 4 + expected_output


class LLMClient:
    def __init__(self, config: dict, root: Path | str = ".", transports: dict[str, Transport] | None = None):
        self.config = config
        root = Path(root)
        self.cache_dir = root / config["cache_dir"]
        self.ledger_path = root / config["ledger_path"]
        self.spending_cap = float(config["spending_cap_usd"])
        self.max_retries = int(config.get("max_retries", 6))
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._next_deployment: dict[str, int] = {}
        self._mean_output: dict[
            tuple[str, str], float
        ] = {}  # running mean of output tokens per model and tag
        self._limiters: dict[tuple[str, str], RateLimiter] = {}
        self._transports = dict(transports or {})
        self.spent_usd = self._ledger_total()

    @classmethod
    def from_yaml(cls, path: Path | str = "configs/llm.yaml", root: Path | str = ".") -> LLMClient:
        from dotenv import load_dotenv

        load_dotenv(Path(root) / ".env")
        with open(path) as f:
            return cls(yaml.safe_load(f), root=root)

    def resolve(self, model_or_role: str) -> tuple[str, dict]:
        name = self.config["roles"].get(model_or_role, model_or_role)
        return name, self.config["models"][name]

    async def chat(
        self,
        model_or_role: str,
        messages: list[dict],
        *,
        cache_salt: str | None = None,
        tag: str = "",
        **params: Any,
    ) -> LLMResult:
        """Send a chat request, or return the cached response.

        `cache_salt` is part of the cache key but is not sent to the API. Use it to draw several
        independent samples for the same prompt (e.g. cache_salt="sample-3").
        """
        name, model_cfg = self.resolve(model_or_role)
        key = cache_key(name, model_cfg, messages, params, cache_salt)
        path = self.cache_dir / key[:2] / f"{key}.json"

        if path.exists():
            raw = json.loads(path.read_text())["response"]
            return self._result(name, model_cfg, raw, cached=True)

        if self.spent_usd >= self.spending_cap:
            raise SpendingCapExceeded(f"spent {self.spent_usd:.2f} USD, cap is {self.spending_cap:.2f} USD")

        if name not in self._semaphores:
            limit = model_cfg.get("max_concurrency", self.config.get("max_concurrency", 8))
            self._semaphores[name] = asyncio.Semaphore(int(limit))
        async with self._semaphores[name]:
            raw = await self._send_with_retries(name, model_cfg, {"messages": messages, **params}, tag)

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        record = {
            "model": name,
            "request": {"messages": messages, **params},
            "salt": cache_salt,
            "response": raw,
        }
        tmp.write_text(json.dumps(record, ensure_ascii=False))
        tmp.replace(path)

        result = self._result(name, model_cfg, raw, cached=False)
        self._log_cost(name, result, tag)
        return result

    async def _send_with_retries(self, name: str, model_cfg: dict, request: dict, tag: str = "") -> dict:
        """Send to the deployment that can take the request soonest, rotating on ties and on each retry.

        Each deployment's own rate limits (`rpm`, `tpm` in the config) are respected on the client side.
        The expected output length starts from the config and then follows the running mean of real output
        lengths for the same model and tag, so the limiter does not reserve far more tokens than are used.
        """
        deployments = model_cfg["deployments"]
        start = self._next_deployment.get(name, 0)
        self._next_deployment[name] = start + 1
        mean_key = (name, tag)
        expected = self._mean_output.get(mean_key, float(model_cfg.get("expected_output_tokens", 1000)))
        estimate = estimate_request_tokens(request, expected)
        for attempt in range(self.max_retries + 1):
            rotated = [deployments[(start + attempt + i) % len(deployments)] for i in range(len(deployments))]
            dep = min(rotated, key=lambda d: self._limiter(d).wait_time(estimate))
            limiter = self._limiter(dep)
            event = await limiter.acquire(estimate)
            try:
                raw = await self._transport(dep["provider"])(dep["name"], request)
            except Exception as exc:
                if not is_retryable(exc) or attempt == self.max_retries:
                    raise
                await asyncio.sleep(min(60, retry_after_seconds(exc) or 2**attempt))
                continue
            usage = raw.get("usage") or {}
            limiter.settle(
                event, usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) or estimate
            )
            if out := usage.get("completion_tokens"):
                self._mean_output[mean_key] = 0.9 * self._mean_output.get(mean_key, out) + 0.1 * out
            return raw
        raise AssertionError("unreachable")

    def _limiter(self, dep: dict) -> RateLimiter:
        key = (dep["provider"], dep["name"])
        if key not in self._limiters:
            self._limiters[key] = RateLimiter(dep.get("rpm"), dep.get("tpm"))
        return self._limiters[key]

    def _transport(self, provider: str) -> Transport:
        if provider not in self._transports:
            self._transports[provider] = openai_transport(self.config["providers"][provider])
        return self._transports[provider]

    def _result(self, name: str, model_cfg: dict, raw: dict, cached: bool) -> LLMResult:
        usage = raw.get("usage") or {}
        return LLMResult(
            text=raw["choices"][0]["message"]["content"] or "",
            model=name,
            usage=usage,
            cost_usd=0.0 if cached else estimate_cost(model_cfg, usage),
            cached=cached,
            raw=raw,
        )

    def _log_cost(self, name: str, result: LLMResult, tag: str) -> None:
        prompt, completion, reasoning = usage_tokens(result.usage)
        self.spent_usd += result.cost_usd
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": name,
            "tag": tag,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "reasoning_tokens": reasoning,
            "cost_usd": round(result.cost_usd, 6),
        }
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _ledger_total(self) -> float:
        if not self.ledger_path.exists():
            return 0.0
        with open(self.ledger_path) as f:
            return sum(json.loads(line)["cost_usd"] for line in f if line.strip())
