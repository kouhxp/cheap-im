"""Foreground turn: DeepInfra Llama-3.1-8B-Instruct-Turbo, streamed.

The model is prompted (see prompts/foreground.txt) to emit a single JSON
object whose first field is `say`. We use `partial-json-parser` to extract
the value of `say` incrementally as the stream arrives, so TTS can begin
speaking before the full structured response lands.

Public API:

    async for chunk in stream_turn(client, messages):
        if chunk.kind == "say_delta":
            await tts.speak_async(chunk.text)
        elif chunk.kind == "final":
            apply_side_effects(chunk.payload)
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import httpx
from partial_json_parser import loads as partial_loads
from partial_json_parser.core.options import OBJ, STR

log = logging.getLogger(__name__)

DEEPINFRA_BASE = "https://api.deepinfra.com/v1/openai"
FOREGROUND_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

_PROMPT_PATH = Path(__file__).parent / "prompts" / "foreground.txt"


def load_system_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


@dataclass
class SayDelta:
    """A new chunk of `say` text became available. May be a sentence
    boundary or just the next few words."""

    kind: Literal["say_delta"]
    text: str


@dataclass
class FinalTurn:
    """The full response landed and was parsed."""

    kind: Literal["final"]
    payload: dict[str, Any]
    raw: str
    # Token counts from the response; None if the API didn't include them.
    input_tokens: int | None
    output_tokens: int | None


Chunk = SayDelta | FinalTurn


def build_deepinfra_client(api_key: str | None = None) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient pointed at DeepInfra's OpenAI-compat
    endpoint. The same client should be reused for foreground and
    background calls; the only difference is the `model` field in the
    request body.
    """
    key = api_key or os.environ.get("DEEPINFRA_API_KEY")
    if not key:
        raise RuntimeError(
            "DEEPINFRA_API_KEY not set. Copy .env.example to .env and fill it in."
        )
    return httpx.AsyncClient(
        base_url=DEEPINFRA_BASE,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0),
    )


async def stream_turn(
    client: httpx.AsyncClient,
    messages: list[dict[str, Any]],
    *,
    model: str = FOREGROUND_MODEL,
    temperature: float = 0.4,
    max_tokens: int = 400,
) -> AsyncIterator[Chunk]:
    """Stream a foreground turn from DeepInfra and yield SayDelta chunks
    followed by exactly one FinalTurn.

    The function is robust to JSON-output failures: if the model emits
    plain text instead of an object, the entire output is treated as
    `say` and wrapped into a payload of `{"say": <text>}`.
    """
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        # Request OpenAI-style JSON mode where available. DeepInfra honors
        # `response_format` for compatible models; if it doesn't, the model
        # still follows the system prompt and we still parse OK.
        "response_format": {"type": "json_object"},
    }

    buf = ""
    yielded_say = ""
    input_tokens: int | None = None
    output_tokens: int | None = None

    async with client.stream("POST", "/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line:
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                log.debug("skipping non-JSON SSE chunk: %r", data[:80])
                continue

            # Some DeepInfra responses include a final `usage` block on the
            # last SSE event before [DONE].
            if usage := event.get("usage"):
                input_tokens = usage.get("prompt_tokens")
                output_tokens = usage.get("completion_tokens")

            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if not piece:
                continue

            buf += piece
            new_say = _extract_say_so_far(buf)
            if new_say is not None and len(new_say) > len(yielded_say):
                delta_text = new_say[len(yielded_say):]
                yielded_say = new_say
                # Only yield once a sentence boundary or a comfortable
                # chunk size has been crossed, to avoid one-word TTS
                # invocations. The orchestrator decides the cadence; we
                # just give it raw deltas.
                yield SayDelta(kind="say_delta", text=delta_text)

    # End of stream. Try to parse the full thing as JSON; fall back to
    # plain text.
    payload = _final_parse(buf)
    if payload.get("say") and yielded_say and len(payload["say"]) > len(yielded_say):
        # The streaming say-extractor missed a trailing piece. Emit it.
        tail = payload["say"][len(yielded_say):]
        yield SayDelta(kind="say_delta", text=tail)

    yield FinalTurn(
        kind="final",
        payload=payload,
        raw=buf,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _extract_say_so_far(buf: str) -> str | None:
    """Return the current value of the `say` field as parsed from the
    partial buffer, or None if it's not yet present.

    Uses partial-json-parser with STR|OBJ allowed so that an unterminated
    string value still yields its prefix.
    """
    # The model is instructed to start with `{` and emit `say` first. But
    # DeepInfra sometimes prepends whitespace or includes a stray newline.
    trimmed = buf.lstrip()
    if not trimmed.startswith("{"):
        return None
    try:
        parsed = partial_loads(trimmed, STR | OBJ)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(parsed, dict):
        v = parsed.get("say")
        if isinstance(v, str):
            return v
    return None


# Tolerant of markdown code fences the model may emit despite instructions.
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _final_parse(buf: str) -> dict[str, Any]:
    """Parse the full assistant response as a structured payload.

    If parsing fails entirely, fall back to `{"say": <stripped raw text>}`
    so the speech path still works. This is the "JSON parsing failures
    will happen; fallback must be smooth" guarantee from the spec.
    """
    stripped = _FENCE_RE.sub("", buf).strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            # Try a permissive parse — model may have stopped mid-object.
            try:
                parsed = partial_loads(stripped, STR | OBJ)
                if isinstance(parsed, dict) and "say" in parsed:
                    return parsed
            except Exception:  # noqa: BLE001
                pass
        log.warning(
            "foreground: JSON parse failed, treating output as plain speech (%d chars)",
            len(stripped),
        )
        return {"say": stripped}
    return {"say": ""}


def build_user_turn(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def build_assistant_turn(raw_json: str) -> dict[str, Any]:
    """Echo back the assistant's last JSON output verbatim. The model is
    happier seeing its own format on the next turn than a paraphrase."""
    return {"role": "assistant", "content": raw_json}


def build_system_note(note: str) -> dict[str, Any]:
    """System notes are how the orchestrator injects completed-task
    results and triggers-table summaries between user turns."""
    return {"role": "system", "content": note}


def trim_history(
    history: list[dict[str, Any]],
    *,
    max_turns: int = 20,
) -> list[dict[str, Any]]:
    """Keep the system prompt (assumed at index 0) plus the last
    `max_turns` user/assistant turns. System notes injected between
    turns are preserved if they sit inside the kept window."""
    if not history:
        return history
    head = [history[0]] if history[0].get("role") == "system" else []
    tail = history[len(head):]
    # Count user turns from the end; keep everything from that point on.
    user_count = 0
    cut_at = 0
    for i in range(len(tail) - 1, -1, -1):
        if tail[i].get("role") == "user":
            user_count += 1
            if user_count >= max_turns:
                cut_at = i
                break
    return head + tail[cut_at:]
