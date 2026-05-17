"""Mode state for the orchestrator.

Two modes exist:

- `normal`: ASR via Kroko (sherpa-onnx), foreground LLM handles every
  user turn, barge-in cancels TTS.
- `translate`: ASR via Whisper-on-DeepInfra on phrase-sized audio
  chunks, each chunk translated to English and spoken via Piper. The
  foreground LLM is *not* invoked during translation. Barge-in is
  disabled — the assistant speaks English over the user's foreign
  speech, interpreter-style. The mode exits when Whisper detects a
  chunk as English AND that chunk landed on a full end-of-turn pause
  (>= vad_silence_ms); the English text is then routed to the
  foreground as a normal user turn.

This module used to host a `route_final_transcript` function that
dispatched ASR finals to either the foreground or a translate path.
That shape no longer fits: in translate mode the audio path itself
produces translation chunks (no "final" arrives from Kroko), so
routing happens directly in the orchestrator. What remains here is
the small piece of shared state both layers need to read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ModeName = Literal["normal", "translate"]


@dataclass
class ModeState:
    """Live mode + its parameters. Mutable; the orchestrator updates in place.

    `params` is reserved for future mode parameters. Translate mode
    currently takes no params (destination is always English).
    """

    name: ModeName = "normal"
    params: dict[str, Any] = field(default_factory=dict)
