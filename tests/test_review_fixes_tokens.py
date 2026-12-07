"""Token-estimate regressions from the Neon/Sol reviews of 37be3d6.

* Documents, files, audio and video were priced at the flat per-image cost
  (~1,500 tokens) whatever their size: a 300KB base64 PDF counted 1,504 tokens
  against ~100K in hermes-agent's estimator, delaying compaction to overflow.
* Literal canonical image JSON typed into a live text message was decoded and
  discounted as if it were an image part.
* ``_anthropic_content_blocks`` images were charged on top of content images,
  although Hermes sends the stashed blocks only when content has none.
* ``reasoning_content`` (replayed by Codex/thinking routes) was not counted.
"""

import base64
import random
import sys

import pytest

from hermes_lcm import tokens as tokens_mod
from hermes_lcm.message_content import normalize_content_value
from hermes_lcm.tokens import DEFAULT_MEDIA_PART_TOKENS, count_message_tokens, count_tokens


@pytest.fixture(autouse=True)
def _no_host_cost(monkeypatch):
    monkeypatch.delitem(sys.modules, "agent.image_token_cost", raising=False)
    monkeypatch.setattr(tokens_mod, "_host_image_cost_import_attempted", True)
    tokens_mod._content_tokens_cached.cache_clear()
    yield
    tokens_mod._content_tokens_cached.cache_clear()


def _b64(n_bytes: int) -> str:
    return base64.b64encode(random.Random(n_bytes).randbytes(n_bytes)).decode("ascii")


def _hermes_rough(part: dict) -> int:
    # hermes-agent model_metadata: non-image parts stay in the wire shadow and
    # are priced as text at ceil(UTF-8 bytes / 4).
    return (len(str(part).encode("utf-8")) + 3) // 4


_PDF = _b64(300_000)  # ~400K base64 chars


@pytest.mark.parametrize(
    "part",
    [
        {"type": "file", "file": {"filename": "r.pdf", "file_data": "data:application/pdf;base64," + _PDF}},
        {"type": "input_file", "filename": "r.pdf", "file_data": "data:application/pdf;base64," + _PDF},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF}},
        {"type": "input_audio", "input_audio": {"data": _PDF, "format": "wav"}},
        {"type": "audio", "data": _PDF, "mimeType": "audio/wav"},
        {"type": "video", "data": _PDF, "mimeType": "video/mp4"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + _PDF}},
    ],
    ids=["file", "input_file", "document", "input_audio", "audio", "video", "video_url"],
)
def test_large_non_image_part_is_sized_from_payload(part):
    msg = {"role": "user", "content": [{"type": "text", "text": "summarize this"}, part]}
    est = count_message_tokens(msg)
    # Before: 4 + text + 1,500 flat.
    assert est > 50 * DEFAULT_MEDIA_PART_TOKENS
    hermes = _hermes_rough(part)
    assert 0.9 * hermes <= est <= 1.1 * hermes + 50, (est, hermes)
    stored = {"role": "user", "content": normalize_content_value(msg["content"])}
    assert count_message_tokens(stored, stored=True) == est


def test_file_by_reference_stays_small():
    part = {"type": "input_file", "file_id": "file-abc123"}
    est = count_message_tokens({"role": "user", "content": [part]})
    assert est < 50


def test_externalized_file_placeholder_prices_original_length():
    # Ingest protection swaps the payload for a placeholder in lcm.db; the
    # payload is restored before the request, so the original size counts.
    placeholder = (
        "[Externalized LCM ingest payload: kind=ingest_payload; field=content-1-.file.file_data; "
        "chars=400028; bytes=400028; ref=x.json]"
    )
    msg = {"role": "user", "content": [{"type": "file", "file": {"file_data": placeholder}}]}
    assert count_message_tokens(msg) >= 400_028 // 4


def test_images_still_flat():
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _PDF}}
    est = count_message_tokens({"role": "user", "content": [part]})
    assert est == 4 + DEFAULT_MEDIA_PART_TOKENS


def test_literal_canonical_image_json_in_live_text_is_text():
    # A user pasting a request body: the provider receives this as text.
    pasted = normalize_content_value(
        [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(60_000)}}]
    )
    msg = {"role": "user", "content": pasted}
    assert count_message_tokens(msg) == 4 + count_tokens(pasted)
    assert count_message_tokens(msg) > 10_000


def test_anthropic_blocks_not_double_counted_with_content_images():
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(30_000)}}
    msg = {
        "role": "tool",
        "tool_call_id": "c",
        "content": [{"type": "text", "text": "shot"}, image],
        "_anthropic_content_blocks": [image],
    }
    content_only = {k: v for k, v in msg.items() if k != "_anthropic_content_blocks"}
    assert count_message_tokens(msg) == count_message_tokens(content_only)
    # Blocks alone (string content) are still charged.
    blocks_only = {**msg, "content": "shot"}
    assert count_message_tokens(blocks_only) == 4 + count_tokens("shot") + DEFAULT_MEDIA_PART_TOKENS


def test_reasoning_content_is_counted():
    reasoning = "step " * 4_000
    base = {"role": "assistant", "content": "answer"}
    assert count_message_tokens({**base, "reasoning_content": reasoning}) == (
        count_message_tokens(base) + count_tokens(reasoning)
    )


def test_reasoning_counted_once_when_promoted():
    reasoning = "think " * 2_000
    base = {"role": "assistant", "content": "answer"}
    both = {**base, "reasoning": reasoning, "reasoning_content": reasoning}
    assert count_message_tokens(both) == count_message_tokens(base) + count_tokens(reasoning)
    only_reasoning = {**base, "reasoning": reasoning}
    assert count_message_tokens(only_reasoning) == count_message_tokens(base) + count_tokens(reasoning)


def test_reasoning_details_is_unpriced_like_hermes():
    base = {"role": "assistant", "content": "answer"}
    msg = {**base, "reasoning_details": [{"type": "reasoning.encrypted", "data": "x" * 20_000}]}
    assert count_message_tokens(msg) == count_message_tokens(base)
