# llm-fallback-router

Ordered LLM provider failover with a per-provider circuit breaker and a latency budget. Pure Python, no dependencies, no network code.

## Why

A voice agent has a hard latency ceiling. When the primary LLM provider times out or returns 5xx, you want the next provider tried right away, and you do not want to keep paying a 3 second timeout on a provider that is clearly down. This is a small, tested core for that logic.

## Behaviour

- Providers are tried in priority order.
- `RetryableProviderError` (timeout, 429, 5xx) moves on to the next provider.
- `FatalProviderError` (bad request, policy refusal) is raised straight away, since every provider would repeat it.
- Each provider has a breaker: closed, open after N consecutive failures, half-open after a cooldown with exactly one trial call. A good trial closes it, a failed trial re-opens it for a full cooldown.
- Optional latency budget: once spent, remaining providers are skipped and `AllProvidersFailed` says so.
- Every attempt (ok, error, skipped_open, skipped_budget) is returned or attached to the exception.

## Use

```python
from llm_fallback_router import Router, Provider, CircuitBreaker, RetryableProviderError

def primary(prompt):   # wrap your real client here and map its errors
    raise RetryableProviderError("503")

def backup(prompt):
    return "Sure, I can help with that."

router = Router(
    [Provider("primary", primary, CircuitBreaker(failure_threshold=3, cooldown_s=30)),
     Provider("backup", backup)],
    budget_s=2.0,
)
result = router.complete("Where is my order?")
print(result.provider, result.text, result.attempts)
```

## Run the tests

```
pip install pytest
pytest -q
```

Tests use a fake clock and fake providers, so they are fast and deterministic.

## Limits

- Synchronous only. No async API yet.
- The budget is checked between providers. It cannot interrupt a call that is already running, so give your real client its own timeout.
- Not thread-safe. Use one router per worker or add your own locking.
- Not tried against any real provider SDK. Mapping SDK errors to the two error classes is left to you.
- No streaming support: a provider that fails mid-stream is not handled.

All examples and tests use synthetic prompts.

License: MIT
