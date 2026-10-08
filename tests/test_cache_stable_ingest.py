"""Provider replay must retain previously sent user bytes below pressure."""

from copy import deepcopy

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import extract_externalized_ref, load_externalized_payload


@pytest.mark.parametrize("restart", [False, True])
def test_next_user_turn_preserves_cached_large_user_prefix(tmp_path, restart):
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        fresh_tail_count=16,
        leaf_chunk_tokens=8_000,
        large_output_externalization_enabled=True,
        large_output_externalization_threshold_chars=8_000,
        large_output_active_replay_stubbing_enabled=True,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine.on_session_start("cache-prefix-test", context_length=200_000)
    payload = "Keep this exact instruction and reference content. " * 200
    messages = [
        {"role": "system", "content": "stable system"},
        {"role": "user", "content": payload},
    ]
    try:
        assert engine.should_compress_preflight(messages) is False
        first_request = engine._cached_active_replay_messages(messages)
        assert first_request == messages
        if restart:
            engine.shutdown()
            engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
            engine.on_session_start("cache-prefix-test", context_length=200_000)
        messages.extend([
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Continue."},
        ])
        original = deepcopy(messages)
        requested = engine.should_compress_preflight(messages)
        next_request = (
            engine.compress(messages) if requested
            else engine._cached_active_replay_messages(messages)
        )
        assert next_request[:len(first_request)] == first_request
        assert requested is False
        assert messages == original
        assert engine.compression_count == 0
        stored_user = engine._store.get_session_messages("cache-prefix-test")[1]
        ref = extract_externalized_ref(stored_user["content"])
        assert ref is not None
        recovered = load_externalized_payload(ref, config=config, hermes_home=engine._hermes_home)
        assert recovered["content"] == payload
    finally:
        engine.shutdown()


def test_cache_writes_do_not_count_as_cache_hits(tmp_path):
    engine = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "cache-metrics.db")),
        hermes_home=str(tmp_path / "home"),
    )
    engine.on_session_start("cache-metrics-test", conversation_id="metrics-conversation")
    try:
        write_only = {"prompt_tokens": 1_000, "cache_read_tokens": 0, "cache_write_tokens": 1_000}
        engine.update_from_response(write_only)
        record = engine._store.read_compaction_telemetry(engine._conversation_id)
        assert record["cache_state"] == "cold"
        assert record["consecutive_cold_observations"] == 1
        assert not record.get("last_cache_hit_at")

        engine.update_from_response({**write_only, "cache_read_tokens": 500})
        hit_record = engine._store.read_compaction_telemetry(engine._conversation_id)
        assert hit_record["cache_state"] == "hot"
        hit_at = hit_record["last_cache_hit_at"]
        engine.update_from_response(write_only)
        record = engine._store.read_compaction_telemetry(engine._conversation_id)
        assert record["cache_state"] == "cold"
        assert record["consecutive_cold_observations"] == 1
        assert record["last_cache_hit_at"] == hit_at
    finally:
        engine.shutdown()
