"""Tests for the foreground output parsing path.

The spec's only required test file. Covers:
- Streaming say-extraction yields incrementally.
- A clean structured response parses into the right payload.
- Plain-text / non-JSON output falls back to {"say": <text>}.
- A partial / truncated stream still produces a usable payload.
- History trimming preserves the system prompt and last N user turns.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from src.foreground import (
    FinalTurn,
    SayDelta,
    _extract_say_so_far,
    _final_parse,
    build_assistant_turn,
    build_system_note,
    build_user_turn,
    stream_turn,
    trim_history,
)


class TestSayExtractor:
    def test_returns_none_before_any_chars(self):
        assert _extract_say_so_far("") is None
        assert _extract_say_so_far("   ") is None

    def test_returns_none_when_buffer_does_not_start_with_brace(self):
        assert _extract_say_so_far("hello there") is None

    def test_extracts_partial_string(self):
        assert _extract_say_so_far('{"say": "hello wor') == "hello wor"

    def test_extracts_complete_string(self):
        assert _extract_say_so_far('{"say": "hello world"') == "hello world"

    def test_extracts_even_with_trailing_fields(self):
        buf = '{"say": "got it", "register_trigger": {"event":'
        assert _extract_say_so_far(buf) == "got it"

    def test_handles_unicode(self):
        assert _extract_say_so_far('{"say": "bonjour, ça va') == "bonjour, ça va"

    def test_tolerates_leading_whitespace(self):
        assert _extract_say_so_far('   \n{"say": "x') == "x"


class TestFinalParse:
    def test_plain_dict(self):
        out = _final_parse('{"say": "hi"}')
        assert out == {"say": "hi"}

    def test_complete_with_side_effects(self):
        raw = (
            '{"say": "got it", '
            '"register_trigger": {"type": "visual_watcher", '
            '"event": "new_person_in_frame", "say": "friend", "cooldown_seconds": 3}}'
        )
        out = _final_parse(raw)
        assert out["say"] == "got it"
        assert out["register_trigger"]["event"] == "new_person_in_frame"
        assert out["register_trigger"]["cooldown_seconds"] == 3

    def test_strips_markdown_fences(self):
        out = _final_parse('```json\n{"say": "wrapped"}\n```')
        assert out == {"say": "wrapped"}

    def test_falls_back_to_plain_text_on_total_failure(self):
        out = _final_parse("Just a plain sentence, no JSON at all.")
        assert out == {"say": "Just a plain sentence, no JSON at all."}

    def test_recovers_from_truncated_stream(self):
        # The model stopped mid-side-effect; we should still get `say`.
        out = _final_parse('{"say": "okay", "register_trigger": {"type"')
        assert out["say"] == "okay"

    def test_empty_input(self):
        out = _final_parse("")
        assert out == {"say": ""}

    def test_whitespace_only(self):
        out = _final_parse("   \n  ")
        assert out == {"say": ""}


class TestHistoryTrim:
    def _build(self, user_count: int) -> list[dict]:
        h: list[dict] = [{"role": "system", "content": "PROMPT"}]
        for i in range(user_count):
            h.append(build_user_turn(f"u{i}"))
            h.append(build_assistant_turn(f'{{"say": "a{i}"}}'))
        return h

    def test_keeps_system_prompt_and_window(self):
        h = self._build(30)
        trimmed = trim_history(h, max_turns=5)
        assert trimmed[0]["content"] == "PROMPT"
        # 5 user turns + interleaved assistant
        user_msgs = [m for m in trimmed if m["role"] == "user"]
        assert len(user_msgs) == 5
        assert user_msgs[-1]["content"] == "u29"
        assert user_msgs[0]["content"] == "u25"

    def test_short_history_unchanged(self):
        h = self._build(3)
        trimmed = trim_history(h, max_turns=20)
        assert trimmed == h

    def test_empty_history(self):
        assert trim_history([], max_turns=5) == []

    def test_no_system_head(self):
        # Defensive: histories without a leading system prompt should still trim.
        h = [build_user_turn(f"u{i}") for i in range(10)]
        trimmed = trim_history(h, max_turns=3)
        assert len(trimmed) == 3
        assert trimmed[-1]["content"] == "u9"


class TestMessageBuilders:
    def test_user_turn_shape(self):
        m = build_user_turn("hi")
        assert m == {"role": "user", "content": "hi"}

    def test_assistant_turn_shape(self):
        m = build_assistant_turn('{"say": "ok"}')
        assert m["role"] == "assistant"
        assert "say" in m["content"]

    def test_system_note_shape(self):
        m = build_system_note("SEARCH RESULT: foo")
        assert m["role"] == "system"
        assert m["content"].startswith("SEARCH RESULT")


# Sanity check that the chunk types are usable as a tagged union.
def test_chunk_dataclasses_distinguishable():
    d = SayDelta(kind="say_delta", text="hi")
    f = FinalTurn(kind="final", payload={"say": "hi"}, raw='{"say": "hi"}',
                  input_tokens=10, output_tokens=20)
    assert d.kind == "say_delta"
    assert f.kind == "final"
    assert isinstance(d, SayDelta) and not isinstance(d, FinalTurn)


# ----- streaming integration -----


def _build_sse(chunks: list[str], usage: dict | None = None) -> bytes:
    """Build a DeepInfra-style SSE response from a sequence of content chunks."""
    parts: list[bytes] = []
    for c in chunks:
        evt = {"id": "x", "choices": [{"delta": {"content": c}, "index": 0}]}
        parts.append(b"data: " + json.dumps(evt).encode())
    if usage:
        parts.append(b"data: " + json.dumps({"usage": usage, "choices": []}).encode())
    parts.append(b"data: [DONE]")
    return b"\n\n".join(parts) + b"\n\n"


async def _run_stream(chunks: list[str], usage: dict | None = None):
    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_build_sse(chunks, usage),
            headers={"content-type": "text/event-stream"},
        )
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(
        transport=transport,
        base_url="https://api.deepinfra.com/v1/openai",
        headers={"Authorization": "Bearer test"},
    )
    deltas: list[str] = []
    final: FinalTurn | None = None
    async for chunk in stream_turn(client, [build_user_turn("hi")]):
        if isinstance(chunk, SayDelta):
            deltas.append(chunk.text)
        else:
            assert final is None, "stream emitted more than one FinalTurn"
            final = chunk
    await client.aclose()
    return deltas, final


async def _test_streaming_emits_say_deltas_then_final_async():
    # Chunks crafted to land at sub-word boundaries.
    chunks = [
        '{"', "say", '": "Got ', "it. I", "'ll listen.",
        '", "register_trigger', '": {"type":', ' "visual_watcher",',
        ' "event": "new_person_in_frame",', ' "say": "friend",',
        ' "cooldown_seconds": 3}}',
    ]
    deltas, final = await _run_stream(chunks, usage={"prompt_tokens": 100, "completion_tokens": 30})
    assert "".join(deltas) == "Got it. I'll listen."
    assert final is not None
    assert final.payload["say"] == "Got it. I'll listen."
    assert final.payload["register_trigger"]["event"] == "new_person_in_frame"
    assert final.input_tokens == 100
    assert final.output_tokens == 30


def test_streaming_emits_say_deltas_then_final():
    asyncio.run(_test_streaming_emits_say_deltas_then_final_async())


async def _test_streaming_handles_plain_text_response_async():
    # Model ignores the JSON instruction and emits prose. Should still
    # produce a FinalTurn whose payload['say'] is the full text.
    chunks = ["The capital of ", "Bolivia is ", "Sucre."]
    deltas, final = await _run_stream(chunks)
    # No say-deltas (the buffer never started with '{').
    assert deltas == []
    assert final is not None
    assert final.payload == {"say": "The capital of Bolivia is Sucre."}


def test_streaming_handles_plain_text_response():
    asyncio.run(_test_streaming_handles_plain_text_response_async())


async def _test_streaming_recovers_from_truncated_object_async():
    # Stream stops mid-side-effect. We should still get the `say` text.
    chunks = ['{"say": "okay", "register_trigger": {"type"']
    deltas, final = await _run_stream(chunks)
    assert "".join(deltas) == "okay"
    assert final is not None
    assert final.payload["say"] == "okay"


def test_streaming_recovers_from_truncated_object():
    asyncio.run(_test_streaming_recovers_from_truncated_object_async())