"""reserve_tokens_floor on its own must arm forced overflow recovery.

``_should_force_overflow_recovery`` returns False whenever no assembly cap is
configured; a non-zero reserve floor (with a known context window) must be
enough to produce that cap, so the overflow backstop actually fires.
"""

import hermes_lcm.engine as lcm_engine
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens


def _engine(tmp_path, **overrides):
    config = LCMConfig(
        database_path=str(tmp_path / "reserve.db"),
        context_threshold=0.85,
        fresh_tail_count=1,
        leaf_chunk_tokens=10,
        **overrides,
    )
    engine = LCMEngine(config=config)
    engine.on_session_start("reserve-session", platform="cli")
    engine.update_model(model="test-model", provider="openai", context_length=500_000)
    return engine


def _messages():
    return [
        {"role": "user", "content": "old question " + "q" * 400},
        {"role": "assistant", "content": "old answer " + "a" * 400},
        {"role": "user", "content": "latest"},
    ]


def test_no_reserve_floor_means_no_forced_recovery(tmp_path):
    engine = _engine(tmp_path)
    try:
        assert engine._effective_assembly_token_cap() is None
        assert engine._should_force_overflow_recovery(observed_tokens=499_000) is False
    finally:
        engine.shutdown()


def test_reserve_floor_alone_arms_forced_overflow_recovery(tmp_path):
    engine = _engine(tmp_path, reserve_tokens_floor=20_000)
    try:
        assert engine._effective_assembly_token_cap() == 480_000
        # threshold_tokens stays at the context threshold (425k < 480k cap).
        assert engine.threshold_tokens == 425_000
        assert engine._should_force_overflow_recovery(observed_tokens=479_999) is False
        assert engine._should_force_overflow_recovery(observed_tokens=480_000) is True
        assert engine.should_compress(485_000) is True
        assert engine.should_compress_preflight(_messages()) is False
    finally:
        engine.shutdown()


def test_reserve_floor_forced_recovery_summarizes_despite_threshold_gate(tmp_path, monkeypatch):
    engine = _engine(tmp_path, reserve_tokens_floor=20_000)
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs)
        return "summary\nExpand for details about: old", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    try:
        messages = _messages()
        # Host-observed request (system prompt + tools) reaches the reserve cap
        # even though the message bodies alone are tiny. At the cap the newest
        # turn still fits its budget, so the oversized-turn guard stays out.
        engine.compress(messages, current_tokens=480_000)
        assert calls, "forced overflow recovery must not be blocked"
        assert engine._dag.get_session_nodes("reserve-session")
    finally:
        engine.shutdown()


def test_reserve_floor_preflight_forces_recovery_for_oversized_messages(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "reserve-small.db"),
        fresh_tail_count=1,
        leaf_chunk_tokens=10,
        reserve_tokens_floor=900,
    )
    engine = LCMEngine(config=config)
    engine.on_session_start("reserve-small", platform="cli", context_length=1_000)
    try:
        messages = _messages()
        assert count_messages_tokens(messages) >= engine._effective_assembly_token_cap()
        assert engine.should_compress_preflight(messages) is True
    finally:
        engine.shutdown()


def test_reserve_floor_env_source(monkeypatch):
    monkeypatch.setenv("LCM_RESERVE_TOKENS_FLOOR", "20000")
    assert LCMConfig.from_env().reserve_tokens_floor == 20_000
