"""Escalation regressions from the Sol review of 37be3d6.

Ordinary provider input-size / context-length errors were swallowed inside
``_call_llm_for_summary`` and the route chain, turned into empty results,
counted against the circuit breaker, and ended in a lossy L3 summary before
the leaf rescue path (which retries a smaller chunk) ever saw them.
Cancellations also counted as route failures.
"""

from __future__ import annotations

import time

import pytest

import hermes_lcm.escalation as escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import (
    SummaryCircuitBreaker,
    SummaryInputTooLarge,
    is_input_too_large_error,
    summarize_with_escalation,
)


class _ContextLengthError(Exception):
    """Shaped like an OpenAI BadRequestError for context_length_exceeded."""

    status_code = 400
    code = "context_length_exceeded"


class _ServerError(Exception):
    status_code = 503


def _messages(count: int) -> list[dict]:
    out = []
    for index in range(count):
        out.append({
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"fact-{index} " + "token " * 30,
        })
    return out


@pytest.fixture
def engine(tmp_path):
    instance = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "esc.db"),
        leaf_chunk_tokens=1,
        summary_circuit_breaker_failure_threshold=1,
    ))
    instance._session_id = "esc-session"
    yield instance
    instance.shutdown()


@pytest.mark.parametrize(
    "exc",
    [
        _ContextLengthError("This model's maximum context length is 8192 tokens"),
        RuntimeError("Error code: 413 - request entity too large"),
        RuntimeError("prompt is too long: 210000 tokens > 200000 maximum"),
        RuntimeError("Input length 131393 exceeds the maximum allowed input length of 131040 tokens."),
    ],
)
def test_input_too_large_errors_are_recognised(exc):
    assert is_input_too_large_error(exc)


@pytest.mark.parametrize("exc", [_ServerError("upstream 503"), RuntimeError("401 invalid api key")])
def test_provider_failures_are_not_input_too_large(exc):
    assert not is_input_too_large_error(exc)


def test_call_llm_for_summary_raises_typed_input_error(monkeypatch):
    import sys
    import types

    def call_llm(**_kwargs):
        raise _ContextLengthError("maximum context length exceeded")

    module = types.ModuleType("agent.auxiliary_client")
    module.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", module)
    with pytest.raises(SummaryInputTooLarge):
        escalation._call_llm_for_summary("summarize", 100)


def test_input_too_large_does_not_trip_breaker_or_try_l2(monkeypatch):
    calls = []

    def fake(prompt, max_tokens, model="", timeout=None):
        calls.append(model)
        raise SummaryInputTooLarge("context length exceeded")

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    with pytest.raises(SummaryInputTooLarge) as info:
        summarize_with_escalation(
            "word " * 2000, 2000, 400, model="m", circuit_breaker=breaker,
            raise_input_too_large=True,
        )
    assert calls == ["m"]  # L1 only: L2 sends the same source
    assert info.value.fallback is not None and info.value.fallback[1] == 3
    assert breaker.allows("m")
    # Without the opt-in the caller still converges on L3.
    summary, level = summarize_with_escalation(
        "word " * 2000, 2000, 400, model="m", circuit_breaker=breaker,
    )
    assert level == 3 and summary
    assert breaker.allows("m")


def test_fallback_route_still_tried_after_input_too_large(monkeypatch):
    def fake(prompt, max_tokens, model="", timeout=None):
        if model == "small":
            raise SummaryInputTooLarge("context length exceeded")
        return "short summary"

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    summary, level = summarize_with_escalation(
        "word " * 2000, 2000, 400, model="small", fallback_models=["big"],
        circuit_breaker=breaker, raise_input_too_large=True,
    )
    assert (summary, level) == ("short summary", 1)
    assert breaker.allows("small")


def test_real_provider_failures_still_count(monkeypatch):
    def fake(prompt, max_tokens, model="", timeout=None):
        raise _ServerError("upstream 503")

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    breaker = SummaryCircuitBreaker(failure_threshold=2, cooldown_seconds=300)
    _summary, level = summarize_with_escalation("word " * 2000, 2000, 400, model="m", circuit_breaker=breaker)
    assert level == 3
    assert not breaker.allows("m")  # L1 + L2 failures


def _install_call_llm(monkeypatch, call_llm):
    import sys
    import types

    module = types.ModuleType("agent.auxiliary_client")
    module.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", module)


@pytest.mark.parametrize("named_like_host", [False, True])
def test_cancellation_is_not_a_route_failure(monkeypatch, named_like_host):
    """Through the real _call_llm_for_summary: no breaker failure, no fallback, no L2/L3."""
    import concurrent.futures

    if named_like_host:
        class _Cancelled(Exception):
            pass

        _Cancelled.__name__ = "AuxiliaryExplicitCancellation"
        error = _Cancelled("stream cancelled")
    else:
        error = concurrent.futures.CancelledError()
    routes = []

    def call_llm(**kwargs):
        routes.append(kwargs.get("model", ""))
        raise error

    _install_call_llm(monkeypatch, call_llm)
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    with pytest.raises(type(error)):
        summarize_with_escalation(
            "word " * 2000, 2000, 400, model="m1", fallback_models=["m2"],
            circuit_breaker=breaker,
        )
    assert routes == ["m1"], "a cancelled call must not fall through to other routes or L2"
    assert breaker.allows("m1") and breaker.allows("m2")
    assert breaker._failures == {}


def test_call_llm_for_summary_reraises_future_cancellation(monkeypatch):
    import concurrent.futures

    def call_llm(**_kwargs):
        raise concurrent.futures.CancelledError()

    _install_call_llm(monkeypatch, call_llm)
    with pytest.raises(concurrent.futures.CancelledError):
        escalation._call_llm_for_summary("summarize", 100)


def test_leaf_rescue_retries_smaller_chunk_on_context_error(engine, monkeypatch):
    prompts = []

    def fake(prompt, max_tokens, model="", timeout=None):
        text = str(prompt)
        prompts.append(text)
        if "fact-2 " in text:
            # The whole chunk is over the summary model's window.
            raise SummaryInputTooLarge("This model's maximum context length is 8192 tokens")
        return "summary of the oldest facts"

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    chunk = _messages(4)
    compacted, _source_tokens, summary, level, attempts = engine._summarize_leaf_chunk_with_rescue(chunk)
    assert level == 1, "context error must reach rescue, not become lossy L3"
    assert summary == "summary of the oldest facts"
    assert len(compacted) < len(chunk)
    assert attempts >= 2
    assert all("fact-2 " not in str(m["content"]) for m in compacted)
    assert engine._summary_circuit_breaker.allows(engine._config.summary_model)


def test_leaf_rescue_raw_provider_context_error(engine, monkeypatch):
    # A raw provider exception (not pre-typed) is classified in the chain.
    def fake(prompt, max_tokens, model="", timeout=None):
        if "fact-2 " in str(prompt):
            raise _ContextLengthError("maximum context length exceeded")
        return "ok summary"

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    _compacted, _tokens, summary, level, _attempts = engine._summarize_leaf_chunk_with_rescue(_messages(4))
    assert (summary, level) == ("ok summary", 1)
    assert engine._summary_circuit_breaker.allows(engine._config.summary_model)


def test_leaf_without_smaller_chunk_converges_on_l3(engine, monkeypatch):
    def fake(prompt, max_tokens, model="", timeout=None):
        raise SummaryInputTooLarge("maximum context length exceeded")

    monkeypatch.setattr(escalation, "_call_llm_for_summary", fake)
    _compacted, _tokens, summary, level, _attempts = engine._summarize_leaf_chunk_with_rescue(_messages(1))
    assert level == 3 and summary
    assert engine._summary_circuit_breaker.allows(engine._config.summary_model)


def test_breaker_counts_one_failure_per_concurrent_burst():
    breaker = SummaryCircuitBreaker(failure_threshold=2, cooldown_seconds=300)
    start = time.monotonic()
    # Six workers started together and all failed on the same provider blip.
    for offset in range(6):
        breaker.record_failure("m", now=start + 1 + offset * 0.01, started_at=start)
    assert breaker.allows("m")
    # A call started after that failure was counted is new evidence.
    breaker.record_failure("m", now=start + 5, started_at=start + 2)
    assert not breaker.allows("m", now=start + 5)


def test_breaker_without_start_time_counts_every_failure():
    breaker = SummaryCircuitBreaker(failure_threshold=2, cooldown_seconds=300)
    breaker.record_failure("m")
    breaker.record_failure("m")
    assert not breaker.allows("m")
