import json

import pytest

from commerce_llm_lab import llm
from commerce_llm_lab.llm import LLMClient, SpendingCapExceeded

CONFIG = {
    "providers": {"fake": {}},
    "models": {
        "small": {
            "deployments": [{"provider": "fake", "name": "dep-a"}, {"provider": "fake", "name": "dep-b"}],
            "version": "1",
            "price_per_1m": {"input": 1.0, "output": 2.0},
        }
    },
    "roles": {"generator": "small"},
    "cache_dir": "cache",
    "ledger_path": "runs/ledger.jsonl",
    "spending_cap_usd": 1.0,
    "max_concurrency": 4,
    "max_retries": 2,
}

USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 500,
    "completion_tokens_details": {"reasoning_tokens": 100},
}


class FakeTransport:
    def __init__(self, errors=()):
        self.calls = []
        self.deployments = []
        self.errors = list(errors)

    async def __call__(self, deployment, request):
        self.calls.append(request)
        self.deployments.append(deployment)
        if self.errors:
            raise self.errors.pop(0)
        text = f"answer {len(self.calls)}"
        return {"choices": [{"message": {"content": text}}], "usage": USAGE}


def make_client(tmp_path, transport, **overrides):
    return LLMClient({**CONFIG, **overrides}, root=tmp_path, transports={"fake": transport})


async def test_second_call_is_served_from_cache(tmp_path):
    transport = FakeTransport()
    client = make_client(tmp_path, transport)
    msgs = [{"role": "user", "content": "hi"}]

    first = await client.chat("generator", msgs, temperature=0.7)
    second = await client.chat("small", msgs, temperature=0.7)  # role and model name resolve the same

    assert len(transport.calls) == 1
    assert not first.cached and second.cached
    assert second.text == first.text
    assert second.cost_usd == 0.0


async def test_cache_survives_a_new_client(tmp_path):
    msgs = [{"role": "user", "content": "hi"}]
    await make_client(tmp_path, FakeTransport()).chat("generator", msgs)

    transport = FakeTransport()
    result = await make_client(tmp_path, transport).chat("generator", msgs)

    assert result.cached and transport.calls == []


async def test_params_and_salt_change_the_key_but_salt_is_not_sent(tmp_path):
    transport = FakeTransport()
    client = make_client(tmp_path, transport)
    msgs = [{"role": "user", "content": "hi"}]

    await client.chat("generator", msgs, temperature=0.7)
    await client.chat("generator", msgs, temperature=1.0)
    await client.chat("generator", msgs, temperature=1.0, cache_salt="sample-2")

    assert len(transport.calls) == 3
    assert all("cache_salt" not in call for call in transport.calls)


async def test_ledger_records_tokens_and_cost(tmp_path):
    client = make_client(tmp_path, FakeTransport())
    result = await client.chat("generator", [{"role": "user", "content": "hi"}], tag="pilot")

    expected = (1000 * 1.0 + 500 * 2.0) / 1_000_000
    assert result.cost_usd == pytest.approx(expected)
    entry = json.loads((tmp_path / "runs/ledger.jsonl").read_text().strip())
    assert entry["tag"] == "pilot"
    assert entry["reasoning_tokens"] == 100
    assert entry["cost_usd"] == pytest.approx(expected)


async def test_spending_cap_blocks_new_calls_but_not_cache_hits(tmp_path):
    client = make_client(tmp_path, FakeTransport(), spending_cap_usd=0.002)
    cached_msgs = [{"role": "user", "content": "a"}]
    await client.chat("generator", cached_msgs)  # costs 0.002, reaching the cap

    with pytest.raises(SpendingCapExceeded):
        await client.chat("generator", [{"role": "user", "content": "b"}])
    assert (await client.chat("generator", cached_msgs)).cached

    # The cap also holds for a new client that reads the existing ledger.
    with pytest.raises(SpendingCapExceeded):
        await make_client(tmp_path, FakeTransport(), spending_cap_usd=0.002).chat(
            "generator", [{"role": "user", "content": "b"}]
        )


class StatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


async def test_rate_limits_are_retried(tmp_path, monkeypatch):
    async def no_sleep(_):
        pass

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    transport = FakeTransport(errors=[StatusError(429), StatusError(503)])
    result = await make_client(tmp_path, transport).chat("generator", [{"role": "user", "content": "hi"}])

    assert result.text == "answer 3"


async def test_client_errors_and_bugs_are_not_retried(tmp_path):
    for error in (StatusError(400), KeyError("bug")):
        transport = FakeTransport(errors=[error])
        with pytest.raises(type(error)):
            await make_client(tmp_path, transport).chat("generator", [{"role": "user", "content": "hi"}])
        assert len(transport.calls) == 1


async def test_requests_are_spread_over_deployments(tmp_path):
    transport = FakeTransport()
    client = make_client(tmp_path, transport)
    for i in range(4):
        await client.chat("generator", [{"role": "user", "content": f"q{i}"}])

    assert transport.deployments == ["dep-a", "dep-b", "dep-a", "dep-b"]


async def test_a_retry_moves_to_the_next_deployment(tmp_path, monkeypatch):
    async def no_sleep(_):
        pass

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    transport = FakeTransport(errors=[StatusError(429)])
    await make_client(tmp_path, transport).chat("generator", [{"role": "user", "content": "hi"}])

    assert transport.deployments == ["dep-a", "dep-b"]


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_rate_limiter_enforces_requests_per_minute():
    clock = FakeClock()
    limiter = llm.RateLimiter(rpm=2, tpm=None, clock=clock)
    limiter.events.extend([[clock.now, 0], [clock.now + 5, 0]])
    clock.now += 10
    assert limiter.wait_time(1) == pytest.approx(50)  # the oldest request leaves the window at +60 s
    clock.now += 50
    assert limiter.wait_time(1) == 0


def test_rate_limiter_enforces_tokens_per_minute_and_settles_real_usage():
    clock = FakeClock()
    limiter = llm.RateLimiter(rpm=None, tpm=1000, clock=clock)
    event = [clock.now, 900]
    limiter.events.append(event)
    assert limiter.wait_time(200) == pytest.approx(60)
    llm.RateLimiter.settle(event, 500)  # real usage was lower than the estimate
    assert limiter.wait_time(200) == 0


async def test_requests_go_to_the_deployment_with_free_capacity(tmp_path):
    transport = FakeTransport()
    client = make_client(tmp_path, transport)
    busy = client._limiter({"provider": "fake", "name": "dep-a"})
    busy.rpm = 1
    busy.events.append([busy.clock(), 0])  # dep-a has used its one request for this minute

    for i in range(3):
        await client.chat("generator", [{"role": "user", "content": f"q{i}"}])

    assert transport.deployments == ["dep-b", "dep-b", "dep-b"]


async def test_output_estimate_follows_real_usage_per_tag(tmp_path):
    client = make_client(tmp_path, FakeTransport())  # the fake always returns 500 completion tokens
    for i in range(30):
        await client.chat("generator", [{"role": "user", "content": f"q{i}"}], tag="short")

    mean = client._mean_output[("small", "short")]
    assert 490 < mean < 510
    assert ("small", "other") not in client._mean_output
