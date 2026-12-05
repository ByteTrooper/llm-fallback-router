"""Ordered LLM provider failover with a per-provider circuit breaker.

A voice agent cannot wait for a slow or failing provider. This router tries
providers in priority order, skips ones whose breaker is open, stops when the
latency budget is spent, and reports every attempt.

The provider is any callable ``fn(prompt) -> str``. Raise
``RetryableProviderError`` for failures worth failing over on (timeout, 429,
5xx) and ``FatalProviderError`` for ones that every provider would repeat
(bad request, content policy): those are raised straight away.

No network code, no dependencies. The clock is injectable for tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional


class RetryableProviderError(Exception):
    """Failure that justifies trying the next provider."""


class FatalProviderError(Exception):
    """Failure that failing over will not fix. Raised to the caller immediately."""


class AllProvidersFailed(Exception):
    def __init__(self, attempts: List["Attempt"], reason: str):
        self.attempts = attempts
        self.reason = reason
        super().__init__(f"{reason}: " + ", ".join(f"{a.provider}={a.outcome}" for a in attempts))


@dataclass
class Attempt:
    provider: str
    outcome: str  # ok | error | skipped_open | skipped_budget
    seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class Result:
    text: str
    provider: str
    attempts: List[Attempt] = field(default_factory=list)


class CircuitBreaker:
    """closed -> open after ``failure_threshold`` consecutive failures.
    open -> half_open after ``cooldown_s``: one trial call is allowed.
    A success closes it, a failed trial re-opens it for another cooldown."""

    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        if failure_threshold < 1 or cooldown_s < 0:
            raise ValueError("failure_threshold must be >= 1 and cooldown_s >= 0")
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._trial_in_flight = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.cooldown_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        s = self.state
        if s == "closed":
            return True
        if s == "half_open" and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._trial_in_flight = False

    def record_failure(self) -> None:
        self._trial_in_flight = False
        self._failures += 1
        if self._opened_at is not None or self._failures >= self.failure_threshold:
            self._opened_at = self._clock()


@dataclass
class Provider:
    name: str
    fn: Callable[[str], str]
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)


class Router:
    def __init__(self, providers: List[Provider], budget_s: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic):
        if not providers:
            raise ValueError("need at least one provider")
        names = [p.name for p in providers]
        if len(set(names)) != len(names):
            raise ValueError("provider names must be unique")
        self.providers = providers
        self.budget_s = budget_s
        self._clock = clock

    def complete(self, prompt: str) -> Result:
        start = self._clock()
        attempts: List[Attempt] = []
        for p in self.providers:
            if self.budget_s is not None and self._clock() - start >= self.budget_s:
                attempts.append(Attempt(p.name, "skipped_budget"))
                continue
            if not p.breaker.allow():
                attempts.append(Attempt(p.name, "skipped_open"))
                continue
            t0 = self._clock()
            try:
                text = p.fn(prompt)
            except FatalProviderError:
                p.breaker._trial_in_flight = False
                raise
            except RetryableProviderError as e:
                p.breaker.record_failure()
                attempts.append(Attempt(p.name, "error", self._clock() - t0, str(e)))
                continue
            p.breaker.record_success()
            attempts.append(Attempt(p.name, "ok", self._clock() - t0))
            return Result(text, p.name, attempts)
        reason = "budget exhausted" if any(a.outcome == "skipped_budget" for a in attempts) else "all providers failed"
        raise AllProvidersFailed(attempts, reason)

    def states(self) -> dict:
        return {p.name: p.breaker.state for p in self.providers}
