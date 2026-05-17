"""Audio plumbing: Silero VAD + Kroko (sherpa-onnx) ASR + Piper TTS.

The orchestrator only sees the abstract `AudioIO` class. It receives events
on an asyncio.Queue:

    ("audio", "user_started_speaking", None)
    ("audio", "partial_transcript", str)
    ("audio", "user_finished_speaking", str)   # final transcript

and speaks through `await audio_io.speak(text)`. Speaking is cancellable
via `audio_io.cancel_speaking()`, which is how barge-in works: when VAD
detects new user speech mid-TTS, the orchestrator calls cancel and the
playback ends after the current Piper chunk.

Why Piper, not Chatterbox: Piper runs the VITS-style synthesizer as a
pure ONNX graph (via onnxruntime), no torch needed for TTS, and produces
audio at several times real-time on a single CPU core. Chatterbox is
higher fidelity but several times slower on the same hardware; for this
demo we'd rather spend that latency budget on time-to-first-token from
DeepInfra than on synthesis. Piper also streams natively: it yields
sub-sentence chunks of int16 PCM, which means barge-in interrupts at
chunk boundaries (~tens of ms) instead of sentence boundaries (~seconds).

Heavy model imports happen inside `AudioIO.start()`, not at module import
time, so the rest of the package stays unit-testable on machines without
torch/sherpa-onnx/piper/audio devices.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# Sampling rate everything in the ASR pipeline runs at. Silero, Kroko Zipformer
# transducers, and most CPU ASR pipelines default to 16k. Piper voices have
# their own sample rate (commonly 22050) which we read off the loaded voice
# at synthesis time -- we don't try to force a single rate end-to-end.
SAMPLE_RATE = 16_000
# Length of each microphone read in samples (~32 ms).
FRAME_SAMPLES = 512


@dataclass
class SpeechInfo:
    """Snapshot of a single TTS utterance after it ends (cleanly or
    cancelled). The orchestrator uses this to truncate the assistant
    turn in history to roughly what the user heard.

    `played_seconds` is computed from bytes actually written to the
    audio device (bytes / 2 / sample_rate, since Piper emits int16
    mono). `total_audio_seconds` is the full utterance's audio length
    if it had played to completion — we don't actually know this if
    we cancelled early, so it's None on cancel and equal to
    played_seconds on clean completion. The orchestrator's truncation
    formula uses played_seconds / estimated_total * word_count, with
    a wall-clock-based estimate of "total" when audio total is None.
    """

    text: str  # what we asked Piper to say
    cancelled: bool
    played_seconds: float  # audio actually emitted to the device
    total_audio_seconds: float | None  # None if cancelled before fully synthesized
    started_at: float  # monotonic time playback began


@dataclass
class AudioConfig:
    kroko_model_dir: str
    piper_model_path: str  # path to en_US-<voice>.onnx (.onnx.json must sit next to it)
    device: int | None = None  # sounddevice device index
    vad_silence_ms: int = 1400  # how long VAD stays "speaking off" before we end the turn
    vad_speech_threshold: float = 0.5  # silero output above this == speech
    # The half-duplex mic gate is gone (barge-in needs the mic open
    # through TTS). On speakers, the mic will pick up the assistant's
    # voice; the echo-suppression heuristic in _mic_loop drops ASR
    # finals that look like the text we were just speaking. Real fix
    # is AEC (speexdsp / WebRTC AEC3) — this is the cheap version.
    echo_similarity_threshold: float = 0.55  # 0..1; higher = stricter match required to drop
    piper_length_scale: float | None = None  # >1.0 slower, <1.0 faster; None = voice default
    piper_speaker_id: int | None = None  # for multi-speaker voices

    # ---- translate-mode settings (Whisper on DeepInfra) ----
    # Short pause that triggers a phrase-sized Whisper call mid-utterance.
    # Must be < vad_silence_ms; the difference between them is the window
    # in which an English chunk is considered an end-of-turn exit signal.
    # 600ms gives a comfortable inter-clause pause without triggering on
    # the tiny gaps inside a single phrase. Pushed higher than the
    # original 400ms because every cut is a round-trip to DeepInfra and
    # we'd rather have fewer, longer chunks than many short ones (less
    # rate-limit pressure, better LID accuracy).
    translate_phrase_pause_ms: int = 600
    # DeepInfra Whisper endpoint. Note: whisper-large-v3-turbo is NOT
    # trained for the translate task — it returns the source language
    # regardless of `task=translate`. We use whisper-large-v3 (the full
    # non-pruned model) which does speech translation properly. Per
    # OpenAI's own README: "the turbo model is not trained for translation
    # tasks. If you need to translate non-English speech into English,
    # use one of the multilingual models (tiny, base, small, medium,
    # large) instead of turbo."
    # https://github.com/openai/whisper#available-models-and-languages
    whisper_url: str = "https://api.deepinfra.com/v1/inference/openai/whisper-large-v3"
    # Minimum audio length to send to Whisper. Sub-second chunks have
    # poor LID accuracy AND poor translation quality (Whisper needs a
    # few seconds of context to do speech translation well). 2000ms is
    # the floor; chunks shorter than this on a phrase pause are
    # accumulated into the next chunk instead.
    translate_min_chunk_ms: int = 2000
    # Maximum concurrent in-flight Whisper POSTs. DeepInfra rate-limits
    # per-key on this endpoint (we observed 429s with 2 concurrent
    # requests). Setting this to 1 makes the mic loop serialise its
    # chunks: if a POST is in flight when the next cut comes, we hold
    # the audio in a "pending" buffer and prepend it to the next chunk.
    # The translation feels less granular but never drops chunks.
    translate_max_concurrent: int = 1


def config_from_env() -> AudioConfig:
    model_dir = os.environ.get("CHEAPIM_KROKO_MODEL_DIR")
    if not model_dir:
        raise RuntimeError(
            "CHEAPIM_KROKO_MODEL_DIR is not set. Download Banafo Kroko ASR "
            "weights (e.g. `hudaiapa88/sherpa-stt-onnx` -> `models/en/kroko_64l`) "
            "and point this variable at the folder containing encoder.int8.onnx, "
            "decoder.int8.onnx, joiner.int8.onnx, tokens.txt."
        )
    piper_path = os.environ.get("CHEAPIM_PIPER_MODEL_PATH")
    if not piper_path:
        raise RuntimeError(
            "CHEAPIM_PIPER_MODEL_PATH is not set. Download a Piper voice with "
            "`python -m piper.download_voices en_US-lessac-medium` and point "
            "this variable at the resulting .onnx file (the matching "
            ".onnx.json must sit next to it)."
        )
    dev_str = os.environ.get("CHEAPIM_AUDIO_DEVICE")
    device = int(dev_str) if dev_str else None
    length_scale_str = os.environ.get("CHEAPIM_PIPER_LENGTH_SCALE")
    speaker_id_str = os.environ.get("CHEAPIM_PIPER_SPEAKER_ID")
    return AudioConfig(
        kroko_model_dir=model_dir,
        piper_model_path=piper_path,
        device=device,
        piper_length_scale=float(length_scale_str) if length_scale_str else None,
        piper_speaker_id=int(speaker_id_str) if speaker_id_str else None,
    )


class AudioIO:
    """Microphone-and-speaker bundle.

    Construct, then `await start(loop_event_queue)`. The queue will receive
    audio events. To speak, `await speak(text)`; to interrupt, `cancel_speaking()`.
    Call `await stop()` on shutdown.
    """

    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self._event_queue: asyncio.Queue | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._mic_thread: threading.Thread | None = None
        self._mic_stop = threading.Event()
        self._tts_task: asyncio.Task | None = None
        self._tts_cancel = asyncio.Event()
        self._tts_playing = asyncio.Event()
        # Wall clock (monotonic) for when TTS last stopped playing.
        # Kept for legacy callers; the mic-gate that used it is gone.
        self._tts_last_stopped_at: float = 0.0
        # Tracking for barge-in: the orchestrator needs to know how
        # much of the current TTS utterance actually played, so it can
        # truncate the assistant turn in history to roughly what the
        # user heard. Updated by _stream_synthesize_and_play.
        self._speech_lock = threading.Lock()
        self._current_speech_text: str = ""
        self._current_speech_audio_seconds: float = 0.0  # bytes/2/sr cumulative
        # The most recent completed (or cancelled) utterance, frozen for
        # the orchestrator to read. Cleared each time speak() begins.
        self.last_speech_info: SpeechInfo | None = None
        # Rolling history of the last few assistant utterances, used by
        # the echo filter to recognize self-transcription on speakers.
        # Tiny; we only need enough to cover round-trip + reverb tail.
        self._recent_assistant_phrases: list[str] = []
        # Live reference to the currently-playing sounddevice stream, so
        # cancel_speaking() (called from the asyncio thread) can
        # abort() it immediately. Without this, cancel only takes
        # effect at the next iteration of the synth loop, which can
        # be ~hundreds of ms away because out_stream.write() blocks
        # on the device's ring buffer. Reading/writing this field
        # is guarded by _speech_lock so we don't race the synth thread
        # closing the stream out from under us.
        self._live_out_stream: Any = None
        # Translate-mode toggle. Read by the mic loop on every frame to
        # decide whether to feed Kroko (normal) or buffer for Whisper
        # (translate). threading.Event so the mic thread sees changes
        # without a lock. Toggled by set_translate_mode() from the
        # asyncio thread when the orchestrator enters/exits translate.
        self._translate_enabled = threading.Event()
        # httpx.AsyncClient for Whisper POSTs. We don't reuse the
        # DeepInfra client from background/foreground because they
        # speak to /v1/openai (OpenAI-compat chat) while Whisper lives
        # at /v1/inference. A separate client also means in-flight
        # Whisper POSTs can be cancelled without disturbing chat
        # streams. Built in start().
        self._whisper_client: Any = None
        # Monotonically increasing generation counter; bumped each time
        # translate mode is enabled. In-flight Whisper POSTs tagged with
        # an older generation discard their results, so flipping back
        # to normal mode can't produce stray translation_chunk events
        # for audio captured before the flip.
        self._translate_generation: int = 0
        self._translate_generation_lock = threading.Lock()
        # In-flight Whisper POST counter. Mic loop reads to decide
        # whether to dispatch the next chunk or hold it. Incremented on
        # POST dispatch (asyncio thread), decremented on POST completion
        # (asyncio thread). Read from the mic thread; an
        # asyncio.Semaphore would be the natural primitive but it can't
        # be polled non-blocking from a thread, so we use a plain
        # threading-safe int.
        self._whisper_inflight = 0
        self._whisper_inflight_lock = threading.Lock()
        # Translate-chunk sequence number. Incremented on every dispatch
        # to Whisper (case A or B). Used to retroactively promote a chunk
        # from eot=False to eot=True when the turn ends after a phrase
        # flush already drained the buffer. The mic loop sets
        # `_translate_eot_seq` = the seq of the chunk whose audio was the
        # last in the turn; each Whisper coroutine compares its own seq
        # against this value just before emitting and flips its eot flag
        # if they match. This replaces the old "emit a synthetic EOT
        # marker and have the orchestrator re-evaluate the previous
        # chunk" dance, which added one full vad_silence_ms (1400 ms) of
        # wait on top of Whisper's own latency before the exit could fire.
        # Lock-protected because both threads touch these fields.
        self._translate_seq_lock = threading.Lock()
        self._translate_dispatch_seq: int = 0
        self._translate_eot_seq: int = -1
        # Built lazily in start():
        self._vad = None
        self._recognizer = None
        self._piper = None  # piper.PiperVoice
        self._piper_syn_config = None  # piper.SynthesisConfig | None
        self._sd = None  # sounddevice

    # ---------- lifecycle ----------

    async def start(self, event_queue: asyncio.Queue) -> None:
        self._event_queue = event_queue
        self._loop = asyncio.get_running_loop()
        self._load_models()
        self._build_whisper_client()
        self._start_mic_thread()
        log.info(
            "AudioIO started (kroko: %s, piper: %s, whisper: %s)",
            self.cfg.kroko_model_dir,
            self.cfg.piper_model_path,
            self.cfg.whisper_url,
        )

    def _build_whisper_client(self) -> None:
        """Construct an httpx.AsyncClient for DeepInfra Whisper POSTs.

        Separate from the foreground/background client because Whisper
        sits on a different URL prefix and uses multipart form-data
        rather than JSON. The DEEPINFRA_API_KEY env var is the same.
        """
        import httpx  # local import; audio.py is importable without it
                      # via lazy model load, but the Whisper client is
                      # only built when start() runs (heavy-path entry).

        key = os.environ.get("DEEPINFRA_API_KEY")
        if not key:
            log.warning(
                "DEEPINFRA_API_KEY not set; translate mode will fail at "
                "first POST. Set it in .env to enable translation."
            )
        self._whisper_client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key or ''}"},
            # Generous read timeout: a 3s chunk typically returns in
            # under 1s, but DeepInfra cold starts can spike to ~5s.
            timeout=httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=10.0),
        )

    async def stop(self) -> None:
        self._mic_stop.set()
        if self._mic_thread is not None:
            self._mic_thread.join(timeout=2.0)
        self.cancel_speaking()
        if self._tts_task is not None:
            try:
                await self._tts_task
            except asyncio.CancelledError:
                pass
        if self._whisper_client is not None:
            try:
                await self._whisper_client.aclose()
            except Exception:  # noqa: BLE001
                log.debug("whisper client close failed", exc_info=True)
        log.info("AudioIO stopped")

    # ---------- model loading ----------

    def _load_models(self) -> None:
        # Imports are local to keep the module importable without these
        # heavy deps installed.
        import sounddevice as sd  # type: ignore
        import sherpa_onnx  # type: ignore
        import torch  # type: ignore

        self._sd = sd

        # Silero VAD via torch.hub (default; works on CPU). The standalone
        # `silero-vad` pip package exposes a slightly different surface;
        # the hub variant is the reliable one across versions.
        log.info("loading Silero VAD")
        model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        self._vad = model

        # Kroko ASR via sherpa-onnx OnlineRecognizer. The folder layout
        # matches the Banafo / hudaiapa88 sherpa-stt-onnx mirrors:
        #   encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt
        log.info("loading Kroko ASR from %s", self.cfg.kroko_model_dir)
        d = Path(self.cfg.kroko_model_dir)
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            num_threads=2,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20.0,
            decoding_method="modified_beam_search",
        )

        log.info("loading Piper voice from %s", self.cfg.piper_model_path)
        # piper-tts (the OHF-Voice piper1-gpl package) exposes PiperVoice
        # and SynthesisConfig at the top level.
        from piper import PiperVoice, SynthesisConfig  # type: ignore

        if not Path(self.cfg.piper_model_path).is_file():
            raise FileNotFoundError(
                f"Piper model not found at {self.cfg.piper_model_path}. "
                f"Download with `python -m piper.download_voices "
                f"en_US-lessac-medium` and point CHEAPIM_PIPER_MODEL_PATH "
                f"at the resulting .onnx file."
            )
        self._piper = PiperVoice.load(self.cfg.piper_model_path)
        if (
            self.cfg.piper_length_scale is not None
            or self.cfg.piper_speaker_id is not None
        ):
            kwargs: dict[str, Any] = {}
            if self.cfg.piper_length_scale is not None:
                kwargs["length_scale"] = self.cfg.piper_length_scale
            if self.cfg.piper_speaker_id is not None:
                kwargs["speaker_id"] = self.cfg.piper_speaker_id
            self._piper_syn_config = SynthesisConfig(**kwargs)

    # ---------- mic thread / VAD / ASR ----------

    def _start_mic_thread(self) -> None:
        t = threading.Thread(target=self._mic_loop, name="cheap-im-mic", daemon=True)
        t.start()
        self._mic_thread = t

    def _mic_loop(self) -> None:
        """Runs in a thread. Reads frames, runs VAD, feeds ASR, and emits
        events into the asyncio queue via run_coroutine_threadsafe.

        The mic stays open through TTS so the user can barge in. The
        cost is that on speakers, ASR sometimes transcribes the
        assistant's own voice. _looks_like_self_echo() filters those
        finals out before they reach the orchestrator.

        Translate-mode branch: when `_translate_enabled` is set, the
        same frame stream is buffered and chunked into Whisper POSTs
        instead of being fed to Kroko. The VAD output is used to drive
        chunking (short pause = phrase cut; long pause = end-of-turn).
        See `_translate_loop_step`.
        """
        assert self._sd is not None and self._recognizer is not None
        sd = self._sd
        stream = self._recognizer.create_stream()

        # Hysteresis state for VAD (normal mode): how many consecutive
        # silent frames before we declare end-of-turn.
        silence_frames_needed = max(1, self.cfg.vad_silence_ms // 32)
        is_speaking = False
        consec_silent = 0
        last_partial_emitted = ""

        # Translate-mode state. Lives across mode flips so that when we
        # re-enter translate mode they're zeroed by the toggle path.
        tl_state = _TranslateLoopState(
            phrase_silence_frames=max(1, self.cfg.translate_phrase_pause_ms // 32),
            turn_silence_frames=silence_frames_needed,
            min_chunk_frames=max(1, self.cfg.translate_min_chunk_ms // 32),
        )
        prev_translate_enabled = False

        log.info("mic loop: opening device=%s rate=%d", self.cfg.device, SAMPLE_RATE)
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            device=self.cfg.device,
        ) as in_stream:
            while not self._mic_stop.is_set():
                frame, _overflowed = in_stream.read(FRAME_SAMPLES)
                samples = frame[:, 0].astype(np.float32)
                speech_prob = self._vad_probability(samples)
                is_speech = speech_prob >= self.cfg.vad_speech_threshold

                translate_now = self._translate_enabled.is_set()

                # Detect mode transitions and clean state at the boundary.
                # On enter: reset Kroko, drop any partial transcript, zero
                # the translate buffer. On exit: zero the translate buffer
                # (any in-flight Whisper POSTs handle their own discard
                # via the generation counter).
                if translate_now != prev_translate_enabled:
                    if translate_now:
                        # Entering translate: drop normal-mode state so
                        # that whatever audio sherpa had accumulated
                        # while we were leaving normal mode doesn't
                        # surface as a stale final on exit.
                        self._recognizer.reset(stream)
                        last_partial_emitted = ""
                        is_speaking = False
                        consec_silent = 0
                    else:
                        # Exiting translate: zero the buffer and reset
                        # Kroko so the first normal-mode utterance after
                        # exit starts clean.
                        tl_state.reset()
                        self._recognizer.reset(stream)
                        last_partial_emitted = ""
                        is_speaking = False
                        consec_silent = 0
                    prev_translate_enabled = translate_now

                if translate_now:
                    self._translate_loop_step(samples, is_speech, tl_state)
                    continue

                # ---- normal mode below ----

                # Feed ASR continuously; sherpa handles silence fine.
                stream.accept_waveform(SAMPLE_RATE, samples.tolist())
                while self._recognizer.is_ready(stream):
                    self._recognizer.decode_stream(stream)

                if is_speech:
                    if not is_speaking:
                        is_speaking = True
                        consec_silent = 0
                        # Reset ASR state at the start of a user turn.
                        # The decoder has been chewing on whatever audio
                        # arrived during the preceding silence, and if
                        # TTS was playing, that includes the assistant's
                        # own voice bleeding from speakers into the mic
                        # at a level too low to trip VAD but plenty loud
                        # for sherpa to transcribe. Without this reset,
                        # the eventual final transcript is a concat of
                        # "assistant's recent words" + "user's barge-in",
                        # which (a) is wrong content for the foreground
                        # turn and (b) trips the echo filter into
                        # dropping the whole thing because most of its
                        # tokens match the assistant phrase. Resetting
                        # here also feeds the *current* frame fresh
                        # below on the next iteration's accept_waveform,
                        # so we only lose at most one 32 ms frame --
                        # well inside the VAD-onset slop we already eat.
                        self._recognizer.reset(stream)
                        last_partial_emitted = ""
                        # Emit start-of-speech immediately — the
                        # orchestrator uses this to cancel TTS for
                        # barge-in. Echo filtering only kicks in on
                        # *finals*, not starts, because deciding "is
                        # this echo?" reliably needs a full utterance
                        # to compare against. The cost: TTS gets
                        # cancelled even on echo. That's recoverable
                        # (the orchestrator just re-speaks); the
                        # alternative — gating starts on possible
                        # echo — would suppress real barge-in.
                        self._emit("user_started_speaking", None)
                    else:
                        consec_silent = 0
                    partial = self._recognizer.get_result(stream)
                    if partial and partial != last_partial_emitted:
                        last_partial_emitted = partial
                        self._emit("partial_transcript", partial)
                else:
                    if is_speaking:
                        consec_silent += 1
                        if consec_silent >= silence_frames_needed:
                            final = self._recognizer.get_result(stream)
                            self._recognizer.reset(stream)
                            is_speaking = False
                            consec_silent = 0
                            last_partial_emitted = ""
                            final = final.strip()
                            if final:
                                if self._looks_like_self_echo(final):
                                    log.info(
                                        "echo filter: dropping likely "
                                        "self-transcription: %r", final
                                    )
                                else:
                                    self._emit("user_finished_speaking", final)

    def _looks_like_self_echo(self, transcript: str) -> bool:
        """True if the ASR final is probably the assistant hearing itself.

        Heuristic: compare normalized token sets between the transcript
        and each recent assistant phrase. If the transcript's tokens
        are mostly contained in some recent phrase (Jaccard-like
        ratio above threshold), treat it as echo.

        Only consulted when TTS just played; for transcripts that
        arrive long after the last utterance, this returns False
        regardless of content.
        """
        # If we haven't spoken anything yet, or it's been a while,
        # can't possibly be self-echo. The 2.5s window covers playback
        # tail + a typical ASR final emission delay.
        import time as _time

        now = _time.monotonic()
        if not self._recent_assistant_phrases:
            return False
        if (now - self._tts_last_stopped_at) > 2.5 and not self._tts_playing.is_set():
            return False

        t_tokens = _normalize_tokens(transcript)
        if not t_tokens:
            return False
        for phrase in self._recent_assistant_phrases:
            p_tokens = _normalize_tokens(phrase)
            if not p_tokens:
                continue
            # How much of the transcript's content shows up in the
            # phrase? Asymmetric on purpose: we care whether the
            # transcript is a *subset* of recent assistant speech, not
            # the reverse. Short user utterances ("yes", "okay") can
            # accidentally match a long assistant turn; we guard with
            # a minimum-length check.
            overlap = len(t_tokens & p_tokens)
            ratio = overlap / max(1, len(t_tokens))
            if ratio >= self.cfg.echo_similarity_threshold and len(t_tokens) >= 2:
                return True
        return False

    # ---------- translate mode ----------

    def set_translate_mode(self, enabled: bool) -> None:
        """Toggle translate-mode capture in the mic loop. Called from
        the asyncio thread by the orchestrator when `set_mode` runs.

        On enable: bump the generation counter so any in-flight Whisper
        POSTs from a previous translate session (paranoia case) discard
        their results, and arm the buffer.

        On disable: bump the generation counter so Whisper POSTs queued
        before the disable also discard their results when they return.
        The mic-loop transition handler clears the buffer itself; we
        don't touch it here.

        Also clears `last_speech_info`. That field tracks the most
        recent TTS utterance for barge-in history truncation; it's not
        meaningful across a mode boundary (a translation chunk's
        played-seconds shouldn't be used to truncate a pre-translate
        foreground turn).
        """
        was_enabled = self._translate_enabled.is_set()
        if enabled == was_enabled:
            return
        with self._translate_generation_lock:
            self._translate_generation += 1
        # Reset seq tracking at the mode boundary. Without this, an old
        # _translate_eot_seq from a previous session could match the
        # first seq of a new session by coincidence (both start at 1
        # after reset) and prematurely fire exit. Generation guard
        # already discards stale Whisper results, but seq state lives
        # independently of generation, so reset it explicitly.
        with self._translate_seq_lock:
            self._translate_dispatch_seq = 0
            self._translate_eot_seq = -1
        self.last_speech_info = None
        if enabled:
            self._translate_enabled.set()
            log.info("translate mode: ENABLED (generation=%d)", self._translate_generation)
            # Cold-start mitigation. DeepInfra's first request to a
            # sleeping worker can take 5-15s while the model loads;
            # subsequent requests return in ~1-2s. Firing a tiny warmup
            # POST now (asynchronously) gets the worker hot before the
            # user's first real chunk arrives ~2-3s later (the time it
            # takes the assistant to say "Sure, go ahead" + the user to
            # start speaking). The warmup result is discarded.
            if self._loop is not None and self._whisper_client is not None:
                asyncio.run_coroutine_threadsafe(
                    self._whisper_warmup(),
                    self._loop,
                )
        else:
            self._translate_enabled.clear()
            log.info("translate mode: DISABLED (generation=%d)", self._translate_generation)

    async def _whisper_warmup(self) -> None:
        """Send a 250ms silence chunk to wake up DeepInfra's worker.

        Best-effort; failures are logged at debug and otherwise ignored.
        The response isn't surfaced as a translation_chunk — silence
        produces empty text anyway, and even if Whisper hallucinates,
        the generation counter on the warmup is the one we just bumped,
        so the result would still need to pass generation check at the
        time it returns (which it will, but the empty/silly text won't
        match the echo guard and might falsely surface). To avoid that
        possibility entirely, this method short-circuits before
        emitting.

        Counted in inflight so the mic loop sees it and doesn't pile a
        real chunk on top.
        """
        if self._whisper_client is None:
            return
        # 250ms of silence at 16k. Whisper will probably return empty text.
        silence = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
        with self._whisper_inflight_lock:
            self._whisper_inflight += 1
        try:
            audio_bytes, content_type, ext = _encode_audio_for_whisper(silence, SAMPLE_RATE)
            try:
                resp = await self._whisper_client.post(
                    self.cfg.whisper_url,
                    files={"audio": (f"warmup.{ext}", audio_bytes, content_type)},
                    data={"task": "translate"},
                )
                resp.raise_for_status()
                log.info("whisper warmup OK (status=%d)", resp.status_code)
            except Exception:  # noqa: BLE001
                log.debug("whisper warmup failed (non-fatal)", exc_info=True)
        finally:
            with self._whisper_inflight_lock:
                self._whisper_inflight -= 1

    def _current_translate_generation(self) -> int:
        with self._translate_generation_lock:
            return self._translate_generation

    def _translate_loop_step(
        self, samples: np.ndarray, is_speech: bool, st: "_TranslateLoopState"
    ) -> None:
        """One mic-frame's worth of work when translate mode is active.

        Accumulates samples into `st.buffer` and watches VAD:
        - On `translate_phrase_pause_ms` of silence after speech, cut a
          chunk and POST it to Whisper as a non-end-of-turn segment.
        - On `vad_silence_ms` of silence after speech, signal end-of-turn:
          either by flushing the remaining buffer with `is_end_of_turn=True`,
          OR (if a phrase flush already drained the buffer) by setting
          `_translate_eot_seq` to the most recently dispatched chunk's
          seq, so its Whisper coroutine promotes its own emit to eot=True
          before sending the translation_chunk event. The orchestrator
          uses the EOT signal to decide if the translation should exit
          translate mode.
        - Chunks shorter than `translate_min_chunk_ms` are merged into
          the next chunk; Whisper's language ID and translation quality
          on sub-second audio are both poor.

        Turn lifecycle:
        - `in_turn` becomes True on first speech frame, stays True across
          phrase flushes (those are mid-turn cuts), and becomes False
          only after EOT fires. This is the bug fix: previously the
          phrase flush reset speech state, which made the EOT silence
          counter restart from zero and never reach the threshold.
        - `eot_fired` blocks re-firing EOT during the post-turn silence
          that may stretch indefinitely before the user speaks again.

        Notes:
        - The buffer keeps PRE-speech silence too. Whisper benefits from
          a touch of leading silence for VAD/feature warmup, and the
          cost is trivial. We don't worry about pre-roll because frames
          are 32ms — at most a single buffer-flush worth of silence.
        - `_emit` from a background thread is safe via
          run_coroutine_threadsafe; the Whisper POST itself is scheduled
          onto the asyncio loop and runs there, not on the mic thread.
        """
        # Cache TTS-playing state once per frame; used to stamp the
        # buffer so the Whisper-side echo guard can run only when there
        # was actual potential for speaker bleed. Reading the
        # threading.Event from Python is cheap.
        tts_was_playing = self._tts_playing.is_set()

        if is_speech:
            # Speech resumes (or starts). A previous turn ended; this
            # frame opens a new one.
            if not st.in_turn:
                st.in_turn = True
                st.eot_fired = False
            st.consec_silent = 0
            st.buffer.append(samples)
            st.frames_in_buffer += 1
            st.speech_in_buffer = True
            if tts_was_playing:
                st.tts_active_in_buffer = True
            return

        # Silence frame below this point.
        if not st.in_turn:
            # Either no speech yet, or we're in the gap after EOT fired
            # and before the next utterance starts. Either way, keep a
            # bounded leading-silence buffer for Whisper warmup, and
            # don't increment any turn counters.
            st.buffer.append(samples)
            st.frames_in_buffer += 1
            if tts_was_playing:
                st.tts_active_in_buffer = True
            if len(st.buffer) > 30:
                st.buffer.pop(0)
                st.frames_in_buffer -= 1
            return

        # In-turn silence: keep accumulating audio into the buffer and
        # tick the silence counter. The silence is the gap between the
        # last spoken word and either (a) more speech, (b) a phrase
        # boundary, or (c) end-of-turn.
        st.buffer.append(samples)
        st.frames_in_buffer += 1
        st.consec_silent += 1
        if tts_was_playing:
            st.tts_active_in_buffer = True

        # End-of-turn check runs first. Once it fires we don't re-enter
        # any cut logic this turn.
        if st.consec_silent >= st.turn_silence_frames and not st.eot_fired:
            st.eot_fired = True
            if st.speech_in_buffer:
                # The buffer has actual speech (the whole utterance, or
                # the tail after a phrase flush that landed mid-utterance).
                # Send to Whisper with eot=True; the orchestrator will see
                # the translation + EOT and apply exit logic.
                self._flush_translate_chunk(st, is_end_of_turn=True)
            else:
                # Buffer is only post-phrase-flush silence. There's no
                # audio worth sending — but the most recent dispatched
                # chunk IS the last audio of the turn. Promote it: the
                # Whisper coroutine for that seq number (whether still
                # in flight or already returned and waiting for us to
                # decide) will see _translate_eot_seq == its own seq
                # and emit with is_end_of_turn=True. No second event,
                # no orchestrator-side re-evaluation, no extra latency.
                st.clear_buffer()
                with self._translate_seq_lock:
                    self._translate_eot_seq = self._translate_dispatch_seq
                    promoted = self._translate_eot_seq
                log.info(
                    "translate: EOT silence reached, promoting chunk seq=%d to eot",
                    promoted,
                )
            st.in_turn = False
            return

        # Phrase-pause check.
        if st.consec_silent >= st.phrase_silence_frames:
            # Only cut if the chunk is long enough to be worth Whisper's
            # time. Short cuts get rolled into the eventual EOT flush.
            if st.frames_in_buffer < st.min_chunk_frames:
                return
            # Concurrency cap: if a Whisper POST is already in flight,
            # don't cut — keep accumulating. The user keeps talking,
            # the chunk gets bigger, the round-trip overhead amortizes.
            with self._whisper_inflight_lock:
                in_flight = self._whisper_inflight
            if in_flight >= self.cfg.translate_max_concurrent:
                return
            # Crucially we do NOT reset in_turn or consec_silent here.
            # The phrase flush sends a partial; the silence counter
            # continues to climb so EOT can still fire after.
            self._flush_translate_chunk(st, is_end_of_turn=False)

    def _flush_translate_chunk(
        self, st: "_TranslateLoopState", *, is_end_of_turn: bool
    ) -> None:
        """Concatenate the buffer into one PCM array and dispatch to
        Whisper, then clear the buffer (NOT the turn state — turn-level
        fields like `in_turn` and `consec_silent` are managed by the
        caller).

        Empty buffers are no-ops.
        """
        if not st.buffer:
            return
        pcm = np.concatenate(st.buffer)
        audio_seconds = len(pcm) / SAMPLE_RATE
        generation = self._current_translate_generation()
        # Snapshot the TTS-overlap flag before clearing the buffer; the
        # Whisper coroutine uses it to decide whether to apply the echo
        # guard. Without this, every chunk would always run the guard
        # and suppress legitimate exit phrases that happen to share
        # tokens with recent TTS.
        tts_overlapped = st.tts_active_in_buffer
        # Assign this chunk a sequence number. The mic loop later sets
        # `_translate_eot_seq` to this value if it turns out (after the
        # phrase-pause flush) that no more speech followed — promoting
        # the chunk to eot=True even though it was dispatched with
        # eot=False. The coroutine reads both seqs at emit time.
        with self._translate_seq_lock:
            self._translate_dispatch_seq += 1
            my_seq = self._translate_dispatch_seq
        st.clear_buffer()

        assert self._loop is not None
        asyncio.run_coroutine_threadsafe(
            self._whisper_translate(
                pcm, audio_seconds=audio_seconds,
                is_end_of_turn=is_end_of_turn, generation=generation,
                tts_overlapped=tts_overlapped, seq=my_seq,
            ),
            self._loop,
        )

    async def _whisper_translate(
        self,
        pcm: np.ndarray,
        *,
        audio_seconds: float,
        is_end_of_turn: bool,
        generation: int,
        tts_overlapped: bool,
        seq: int,
    ) -> None:
        """POST one PCM chunk to DeepInfra's Whisper endpoint and emit a
        `translation_chunk` event.

        - `task=translate` makes Whisper emit English regardless of
          source language. Note: requires whisper-large-v3 (NOT turbo)
          — the turbo variant was fine-tuned without translation data
          and ignores the task flag. See `whisper_url` doc.
        - We pass no `language` hint; auto-detection is what tells us
          whether the user has switched to English (the exit signal).
        - FLAC-encoded upload. WAV at 16k mono int16 is 32 KB/s; FLAC
          gets that to ~12-15 KB/s with no quality loss. Smaller uploads
          = lower upload latency on slow uplinks.
        - Concurrency: the caller decides whether to dispatch this
          coroutine at all (per `translate_max_concurrent`). We track
          inflight here so the mic-loop's check sees the correct count.
        - Discards results if translate mode was toggled off (or
          re-toggled) while this POST was in flight: the generation
          counter no longer matches.
        - Echo guard: if the detected language is English AND the
          translated text looks like our own recent TTS, don't emit —
          this is speaker bleed-through, not the user exiting translate
          mode. The guard only runs when `tts_overlapped=True` (TTS was
          actually playing while this chunk was being captured); on a
          chunk captured during pure silence-from-TTS, the user's audio
          cannot physically be self-echo even if the words happen to
          match what we said a moment ago.
        """
        if self._whisper_client is None:
            log.warning("whisper client not ready; dropping translate chunk")
            return

        # Inflight bookkeeping. Bump on entry, decrement on exit (via
        # the finally block). The mic loop reads this counter to decide
        # whether to flush a phrase chunk. End-of-turn chunks bypass
        # the check, so the counter can briefly exceed translate_max_concurrent
        # — that's OK, the cap is a soft target.
        with self._whisper_inflight_lock:
            self._whisper_inflight += 1
        try:
            audio_bytes, content_type, ext = _encode_audio_for_whisper(pcm, SAMPLE_RATE)
            try:
                resp = await self._whisper_client.post(
                    self.cfg.whisper_url,
                    files={"audio": (f"chunk.{ext}", audio_bytes, content_type)},
                    # `task=translate` is the speech-translation task
                    # (output in English regardless of source language).
                    # `response_format=json` ensures we get the structured
                    # response with `language` field for LID; the default
                    # text format would only return the transcription.
                    data={"task": "translate"},
                )
                resp.raise_for_status()
                body = resp.json()
            except Exception:  # noqa: BLE001
                log.exception("whisper POST failed; dropping chunk")
                return

            # Check generation AFTER the await — translate mode may have
            # been toggled off while we were waiting. Acting on a stale
            # result would push translations into normal-mode flow.
            if generation != self._current_translate_generation():
                log.debug(
                    "discarding stale whisper result (generation %d != current %d)",
                    generation, self._current_translate_generation(),
                )
                return

            text = (body.get("text") or "").strip()
            detected = (body.get("language") or "").lower()
            if not text:
                # Whisper sometimes returns empty for very quiet chunks.
                # Don't surface as an event; nothing to speak, no language
                # signal worth acting on.
                return

            # Echo guard. Gated on tts_overlapped: if no TTS was playing
            # during the capture window, the audio is the user's voice
            # only and cannot be self-echo no matter how much its tokens
            # match recent assistant speech. Previously the guard ran
            # unconditionally, which suppressed the user's exit phrase
            # whenever the assistant had just spoken similar English
            # (e.g., translating "merci" to "Thank you." then the user
            # says "thank you" to exit — chunks look identical).
            if tts_overlapped and detected == "en" and self._looks_like_self_echo(text):
                log.info(
                    "translate echo guard: dropping likely self-transcription "
                    "(eot=%s): %r", is_end_of_turn, text,
                )
                return

            # Retroactive EOT promotion. If the mic loop saw a full
            # vad_silence_ms of silence after this chunk's audio ended,
            # it set _translate_eot_seq to our seq. That means this
            # chunk was the last audio of the turn, even though it was
            # dispatched on a phrase pause with eot=False. Promote it
            # so the orchestrator can fire the exit immediately on this
            # event, with no waiting for a separate marker. The previous
            # design emitted a synthetic "EOT marker" event later, after
            # an extra 1400ms wait; we cut that latency entirely.
            with self._translate_seq_lock:
                if not is_end_of_turn and seq == self._translate_eot_seq:
                    is_end_of_turn = True
                    log.info(
                        "translate: chunk seq=%d promoted to eot at emit time",
                        seq,
                    )

            self._emit(
                "translation_chunk",
                {
                    "text": text,
                    "detected_language": detected,
                    "is_end_of_turn": is_end_of_turn,
                    "audio_seconds": audio_seconds,
                },
            )
        finally:
            # Decrement inflight whether the POST succeeded, failed, or
            # was discarded by generation check. The mic loop is waiting
            # on this counter to dispatch the next chunk.
            with self._whisper_inflight_lock:
                self._whisper_inflight -= 1

    def _vad_probability(self, samples: np.ndarray) -> float:
        """Run a single frame through Silero. Silero expects 16 kHz mono
        float32 in [-1, 1] of length 512."""
        assert self._vad is not None
        import torch  # type: ignore

        # silero_vad accepts a 1D tensor of exactly 512 samples at 16k.
        # If the frame is short (start/end of stream), pad with zeros.
        if samples.shape[0] < FRAME_SAMPLES:
            pad = np.zeros(FRAME_SAMPLES - samples.shape[0], dtype=np.float32)
            samples = np.concatenate([samples, pad])
        elif samples.shape[0] > FRAME_SAMPLES:
            samples = samples[:FRAME_SAMPLES]
        t = torch.from_numpy(samples)
        with torch.no_grad():
            prob = float(self._vad(t, SAMPLE_RATE).item())
        return prob

    def _emit(self, name: str, payload: Any) -> None:
        assert self._loop is not None and self._event_queue is not None
        # Cross-thread emit via the running loop.
        asyncio.run_coroutine_threadsafe(
            self._event_queue.put(("audio", name, payload)), self._loop
        )

    # ---------- TTS ----------

    async def speak(self, text: str) -> None:
        """Speak `text` synchronously (waits until finished or cancelled).

        Piper natively streams sub-sentence audio chunks. We synthesize
        one chunk at a time on a worker thread and play each chunk
        through sounddevice. The mic is *not* gated during playback;
        if the orchestrator calls cancel_speaking() (because VAD said
        the user is talking), the audio is aborted and last_speech_info
        records how much actually played.
        """
        import time as _time

        text = text.strip()
        if not text:
            return

        # Reset per-utterance state and stash the text both for the
        # echo filter and for orchestrator post-mortem.
        with self._speech_lock:
            self._current_speech_text = text
            self._current_speech_audio_seconds = 0.0
        self.last_speech_info = None
        # Pre-register the phrase as "recently spoken" so an early
        # barge-in echo (mic catches the first words) can still match.
        self._remember_phrase(text)

        started_at = _time.monotonic()
        self._tts_cancel.clear()
        self._tts_playing.set()
        try:
            await asyncio.to_thread(self._stream_synthesize_and_play, text)
        finally:
            self._tts_playing.clear()
            self._tts_last_stopped_at = _time.monotonic()
            cancelled = self._tts_cancel.is_set()
            with self._speech_lock:
                played = self._current_speech_audio_seconds
            self.last_speech_info = SpeechInfo(
                text=text,
                cancelled=cancelled,
                played_seconds=played,
                # If we cancelled, we don't know the full audio length
                # (we never finished synthesizing). If we didn't, the
                # cumulative chunk total IS the full length.
                total_audio_seconds=None if cancelled else played,
                started_at=started_at,
            )

    def _remember_phrase(self, text: str) -> None:
        """Keep a small rolling window of recent assistant utterances
        for the echo filter to compare against. ~5 entries is enough
        to cover a fast back-and-forth without bloating set operations.
        """
        self._recent_assistant_phrases.append(text)
        if len(self._recent_assistant_phrases) > 5:
            self._recent_assistant_phrases.pop(0)

    def _stream_synthesize_and_play(self, text: str) -> None:
        """Blocking TTS + playback. Runs in a worker thread.

        Pulls AudioChunk objects out of `voice.synthesize(text)` and
        writes them to a single sounddevice OutputStream opened at the
        voice's sample rate. Between chunks we honor `_tts_cancel`,
        and we accumulate played-audio duration (bytes/2/sr per chunk,
        since Piper emits int16 mono) into _current_speech_audio_seconds
        so speak()'s finally clause can report it.
        """
        assert self._piper is not None and self._sd is not None
        sd = self._sd

        kwargs: dict[str, Any] = {}
        if self._piper_syn_config is not None:
            kwargs["syn_config"] = self._piper_syn_config

        # Get the iterator first so we know the audio format from the
        # first chunk. Piper voices vary in sample rate (16k for some
        # low-quality, 22.05k for medium, 22.05k for high), so we don't
        # hardcode it. We open the OutputStream lazily on the first chunk.
        chunks = self._piper.synthesize(text, **kwargs)
        out_stream = None
        sample_rate: int | None = None
        try:
            for chunk in chunks:
                if self._tts_cancel.is_set():
                    log.info("speak: cancelled mid-utterance")
                    return
                if out_stream is None:
                    sample_rate = int(chunk.sample_rate)
                    out_stream = sd.RawOutputStream(
                        samplerate=sample_rate,
                        channels=chunk.sample_channels,
                        # Piper emits little-endian int16 PCM regardless
                        # of the voice; sample_width is 2 bytes.
                        dtype="int16",
                    )
                    out_stream.start()
                    # Publish so cancel_speaking() can abort it from
                    # the asyncio thread without waiting for the next
                    # for-loop iteration. write() below is what blocks
                    # for hundreds of ms; without this, "cancel" was
                    # really "cancel after the current write returns".
                    with self._speech_lock:
                        self._live_out_stream = out_stream
                # `audio_int16_bytes` is the format documented in
                # piper1-gpl's Python API. Write straight to the stream;
                # blocks until the audio engine has accepted the bytes.
                pcm = chunk.audio_int16_bytes
                try:
                    out_stream.write(pcm)
                except Exception:
                    # If cancel aborted the stream from another thread,
                    # write() may raise. Treat as a clean cancel.
                    if self._tts_cancel.is_set():
                        log.info("speak: cancelled (write raised after abort)")
                        return
                    raise
                # int16 mono = 2 bytes/sample. Account this chunk
                # *after* writing — if cancel hits during write, we
                # have a slight overcount (we don't know how much the
                # device actually emitted), but writes are short, so
                # the overcount is bounded by one chunk (~25-100ms).
                if sample_rate:
                    with self._speech_lock:
                        self._current_speech_audio_seconds += (
                            len(pcm) / 2 / sample_rate
                        )
        finally:
            with self._speech_lock:
                self._live_out_stream = None
            if out_stream is not None:
                try:
                    # Drain anything still queued so we don't truncate
                    # the last few ms of the utterance. On cancel,
                    # cancel_speaking() already aborted the stream;
                    # stop() on an already-aborted stream is a no-op.
                    if not self._tts_cancel.is_set():
                        out_stream.stop()
                except Exception:  # noqa: BLE001
                    log.debug("output stream stop failed", exc_info=True)
                try:
                    out_stream.close()
                except Exception:  # noqa: BLE001
                    log.debug("output stream close failed", exc_info=True)

    def cancel_speaking(self) -> None:
        """Stop TTS *now* — abort the audio device's queued buffer and
        signal the synth loop to exit. Called from the asyncio thread
        when VAD detects the user starting to talk over us.

        Without the abort(), cancel takes effect only after the synth
        thread returns from its current out_stream.write() call,
        which blocks on the audio device's ring buffer (hundreds of
        ms). abort() flushes the device buffer immediately.
        """
        if not self._tts_playing.is_set():
            return
        self._tts_cancel.set()
        with self._speech_lock:
            stream = self._live_out_stream
        if stream is not None:
            try:
                stream.abort()
            except Exception:  # noqa: BLE001
                log.debug("out_stream.abort() failed", exc_info=True)

    @property
    def is_speaking(self) -> bool:
        return self._tts_playing.is_set()


# ---------- module-level helpers ----------

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _normalize_tokens(text: str) -> set[str]:
    """Lowercase + tokenize for the echo-similarity check. Returns a set
    (not a list) because we want set-overlap semantics; "the the the"
    matching one occurrence of "the" is correct here.
    """
    return set(_TOKEN_RE.findall(text.lower()))


@dataclass
class _TranslateLoopState:
    """Per-mic-loop state for the translate path.

    All counts are in 32ms frames so the mic loop doesn't have to do
    sample-rate arithmetic on every iteration. Buffer is a list of
    per-frame float32 arrays (not concatenated) — appending is O(1) and
    we only pay the np.concatenate cost on chunk flush.

    Turn lifecycle:
    - `in_turn` flips to True on the first speech frame after a quiet
      period, and stays True across mid-turn phrase flushes.
    - On EOT (silence ≥ turn_silence_frames since the last speech frame),
      `eot_fired` latches True and `in_turn` flips back to False. The
      next speech frame opens a new turn.

    The previous version reset `had_speech` to False on every phrase
    flush, which made the silence counter never reach EOT — the user
    could not exit translate mode.
    """

    phrase_silence_frames: int
    turn_silence_frames: int
    min_chunk_frames: int
    buffer: list[np.ndarray] = field(default_factory=list)
    frames_in_buffer: int = 0
    in_turn: bool = False
    eot_fired: bool = False
    consec_silent: int = 0
    # True if any speech frame has been added to the buffer since the
    # last clear. Used by the EOT path to decide between (a) flushing
    # the buffer with eot=True to Whisper, or (b) emitting an EOT
    # marker because the buffer is pure post-flush silence and would
    # waste a POST on nothing.
    speech_in_buffer: bool = False
    # True if any frame in the current buffer was captured while
    # assistant TTS was actively playing. Used by the echo guard: if
    # TTS was NOT playing during capture, the chunk cannot be self-echo
    # (no speaker bleed possible), so the guard is bypassed. This stops
    # the guard from suppressing the user's exit phrase when the
    # assistant happened to speak similar English moments earlier but
    # is now silent. Cleared on `clear_buffer()` along with the audio.
    tts_active_in_buffer: bool = False

    def reset(self) -> None:
        """Full reset, used when translate mode is toggled off."""
        self.buffer = []
        self.frames_in_buffer = 0
        self.in_turn = False
        self.eot_fired = False
        self.consec_silent = 0
        self.speech_in_buffer = False
        self.tts_active_in_buffer = False

    def clear_buffer(self) -> None:
        """Drop the audio buffer after a flush. Does NOT touch turn-level
        state — `in_turn` and `consec_silent` continue tracking the same
        utterance across mid-turn phrase flushes, so the EOT silence
        counter keeps climbing after a partial cut.
        """
        self.buffer = []
        self.frames_in_buffer = 0
        self.speech_in_buffer = False
        self.tts_active_in_buffer = False


def _encode_audio_for_whisper(
    samples: np.ndarray, sample_rate: int
) -> tuple[bytes, str, str]:
    """Encode float32 mono [-1, 1] PCM for upload to Whisper.

    Returns (bytes, content_type, file_extension). Prefers FLAC (~2-3x
    smaller than WAV at the same sample rate, lossless, supported by
    Whisper's preprocessor). Falls back to WAV if `soundfile` isn't
    available — both DeepInfra and OpenAI accept both formats.

    Why this matters for latency: upload time dominates small-chunk
    POSTs over slow uplinks. WAV at 16k mono int16 is 32 KB/s of audio;
    a 3s chunk is ~96 KB. FLAC gets that to ~30-40 KB. On a 1 Mbit/s
    uplink, that's the difference between ~750ms and ~280ms of pure
    upload — meaningful when total round-trip is ~1-2s.
    """
    clipped = np.clip(samples, -1.0, 1.0)
    pcm_i16 = (clipped * 32767.0).astype(np.int16)

    try:
        import soundfile as sf  # type: ignore
    except ImportError:
        # Fallback path: WAV via stdlib.
        return _float32_to_wav_bytes_internal(pcm_i16, sample_rate), "audio/wav", "wav"

    import io

    buf = io.BytesIO()
    # FLAC writer expects either int16 or int32; we already have int16.
    # `format='FLAC'` is case-sensitive on some libsndfile versions, so
    # we pass it explicitly rather than relying on filename inference.
    sf.write(buf, pcm_i16, sample_rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), "audio/flac", "flac"


def _float32_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Public WAV encoder, kept for any external callers/tests. Internal
    code paths use `_encode_audio_for_whisper` which auto-selects FLAC."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm_i16 = (clipped * 32767.0).astype(np.int16)
    return _float32_to_wav_bytes_internal(pcm_i16, sample_rate)


def _float32_to_wav_bytes_internal(pcm_i16: np.ndarray, sample_rate: int) -> bytes:
    """Encode already-int16-quantized PCM as a WAV byte string.
    Uses the stdlib `wave` module — adds ~44 bytes of header, no
    external deps."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())
    return buf.getvalue()