# pyright: reportPrivateUsage=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportUnknownMemberType=false
"""The rate-limit auto-wait only sleeps through 429s from the Anthropic provider.

A 429 from any other provider (e.g. opencode-go "all upstream keys exhausted")
is not a Claude subscription window: sleeping on it blocks Hermes core's
fallback chain. ``_rl_wrap_call`` must re-raise it at once, without calling the
sleep handler.
"""

import pytest

import anthropic_billing_bypass as bp


class _Fake429(Exception):
    def __init__(self, msg="Error code: 429 - all upstream keys exhausted"):
        super().__init__(msg)
        self.status_code = 429


class _FakeAgent:
    def __init__(self, provider, fail_times):
        if provider is not None:
            self.provider = provider
        self.calls = 0
        self.fail_times = fail_times

    def _interruptible_api_call(self):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise _Fake429()
        return "ok"


@pytest.fixture
def sleeps(monkeypatch):
    """Record sleep-handler calls; each one 'waits' instantly and asks to retry."""
    seen = []

    def fake_sleep(agent, exc, attempt):
        seen.append((getattr(agent, "provider", None), attempt))
        return True

    monkeypatch.setattr(bp, "_rl_sleep_until_reset", fake_sleep)
    monkeypatch.setenv("HERMES_RL_AUTOWAIT", "1")
    return seen


def _wrapped(agent):
    return bp._rl_wrap_call(type(agent)._interruptible_api_call).__get__(agent)


@pytest.mark.parametrize("provider", ["opencode-go", "openrouter", None])
def test_non_anthropic_429_reraises_without_sleeping(sleeps, provider):
    agent = _FakeAgent(provider, fail_times=1)
    with pytest.raises(_Fake429):
        _wrapped(agent)()
    assert agent.calls == 1
    assert sleeps == []


def test_anthropic_429_goes_to_sleep_path_and_retries(sleeps):
    agent = _FakeAgent("anthropic", fail_times=1)
    assert _wrapped(agent)() == "ok"
    assert agent.calls == 2
    assert sleeps == [("anthropic", 1)]


def test_anthropic_429_reraises_when_sleep_handler_gives_up(sleeps, monkeypatch):
    monkeypatch.setattr(bp, "_rl_sleep_until_reset", lambda agent, exc, attempt: False)
    agent = _FakeAgent("anthropic", fail_times=5)
    with pytest.raises(_Fake429):
        _wrapped(agent)()
    assert agent.calls == 1
