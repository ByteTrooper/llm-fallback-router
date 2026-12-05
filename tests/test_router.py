import pytest

from llm_fallback_router import (
    AllProvidersFailed, CircuitBreaker, FatalProviderError, Provider,
    RetryableProviderError, Router,
)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def ok(text):
    return lambda prompt: f"{text}:{prompt}"


def boom(prompt):
    raise RetryableProviderError("503")


def mk(clock, *specs, threshold=2, cooldown=10):
    return [Provider(n, fn, CircuitBreaker(threshold, cooldown, clock)) for n, fn in specs]


def test_primary_used_when_healthy():
    c = Clock()
    r = Router(mk(c, ("a", ok("A")), ("b", ok("B"))), clock=c)
    res = r.complete("hi")
    assert res.provider == "a" and res.text == "A:hi"
    assert [x.outcome for x in res.attempts] == ["ok"]


def test_fails_over_on_retryable_error():
    c = Clock()
    r = Router(mk(c, ("a", boom), ("b", ok("B"))), clock=c)
    res = r.complete("x")
    assert res.provider == "b"
    assert [x.outcome for x in res.attempts] == ["error", "ok"]
    assert res.attempts[0].error == "503"


def test_fatal_error_is_not_failed_over():
    c = Clock()
    def bad(prompt):
        raise FatalProviderError("invalid request")
    called = []
    r = Router(mk(c, ("a", bad), ("b", lambda p: called.append(1) or "B")), clock=c)
    with pytest.raises(FatalProviderError):
        r.complete("x")
    assert called == []


def test_all_fail_reports_attempts():
    c = Clock()
    r = Router(mk(c, ("a", boom), ("b", boom)), clock=c)
    with pytest.raises(AllProvidersFailed) as e:
        r.complete("x")
    assert [a.provider for a in e.value.attempts] == ["a", "b"]
    assert e.value.reason == "all providers failed"


def test_breaker_opens_then_skips_provider():
    c = Clock()
    r = Router(mk(c, ("a", boom), ("b", ok("B")), threshold=2), clock=c)
    r.complete("1"); r.complete("2")
    assert r.states()["a"] == "open"
    res = r.complete("3")
    assert [x.outcome for x in res.attempts] == ["skipped_open", "ok"]


def test_half_open_trial_recovers():
    c = Clock()
    state = {"healthy": False}
    def flaky(prompt):
        if not state["healthy"]:
            raise RetryableProviderError("down")
        return "A"
    r = Router(mk(c, ("a", flaky), ("b", ok("B")), threshold=1, cooldown=10), clock=c)
    r.complete("x")
    assert r.states()["a"] == "open"
    c.t = 11
    assert r.states()["a"] == "half_open"
    state["healthy"] = True
    assert r.complete("x").provider == "a"
    assert r.states()["a"] == "closed"


def test_failed_trial_reopens_for_full_cooldown():
    c = Clock()
    r = Router(mk(c, ("a", boom), ("b", ok("B")), threshold=1, cooldown=10), clock=c)
    r.complete("x")
    c.t = 11
    r.complete("x")  # trial fails
    assert r.states()["a"] == "open"
    c.t = 15
    assert r.states()["a"] == "open"
    c.t = 22
    assert r.states()["a"] == "half_open"


def test_only_one_trial_in_half_open():
    b = CircuitBreaker(1, 5, Clock())
    b._clock.t = 0
    b.record_failure()
    b._clock.t = 6
    assert b.allow() is True
    assert b.allow() is False


def test_success_resets_failure_count():
    c = Clock()
    b = CircuitBreaker(2, 10, c)
    b.record_failure(); b.record_success(); b.record_failure()
    assert b.state == "closed"


def test_budget_skips_remaining_providers():
    c = Clock()
    def slow_fail(prompt):
        c.t += 2.0
        raise RetryableProviderError("timeout")
    r = Router(mk(c, ("a", slow_fail), ("b", ok("B"))), budget_s=1.5, clock=c)
    with pytest.raises(AllProvidersFailed) as e:
        r.complete("x")
    assert [a.outcome for a in e.value.attempts] == ["error", "skipped_budget"]
    assert e.value.reason == "budget exhausted"
    assert e.value.attempts[0].seconds == 2.0


def test_validation():
    with pytest.raises(ValueError):
        Router([])
    with pytest.raises(ValueError):
        Router([Provider("a", ok("A")), Provider("a", ok("B"))])
    with pytest.raises(ValueError):
        CircuitBreaker(0)
