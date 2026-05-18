"""Audio plumbing: WebRTC AEC3 + Silero VAD + Kroko (sherpa-onnx) ASR + Piper TTS.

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

Echo cancellation: on speakers, the mic picks up our own TTS, which VAD
hears as user speech and the orchestrator interprets as barge-in (it
cancels the very turn the assistant is in the middle of saying). The
old half-duplex mic gate killed barge-in entirely; the old echo-
similarity post-filter only catches finals and runs too late to prevent
TTS cancellation. The real fix is acoustic echo cancellation. We use
WebRTC AEC3 via `livekit.rtc.AudioProcessingModule`: the TTS playback
path tees its int16 PCM into a 16kHz reference ring buffer; the mic
loop, on every 10ms block, calls `process_reverse_stream(ref)` then
`process_stream(mic)` before VAD/ASR see anything. The token-overlap
post-filter is kept as a backstop for residual echo that slips through
(double-talk, severe delay misestimate). If livekit.rtc isn't
installed, AEC silently degrades to no-op and the post-filter does
what it can.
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

# Hot-path monotonic clock. Imported here so the mic-loop AEC gate
# doesn't re-import `time` 100x/sec.
from time import monotonic as _aec_now  # noqa: E402

# Sampling rate everything in the ASR pipeline runs at. Silero, Kroko Zipformer
# transducers, and most CPU ASR pipelines default to 16k. Piper voices have
# their own sample rate (commonly 22050) which we read off the loaded voice
# at synthesis time -- we don't try to force a single rate end-to-end. For
# AEC we resample the Piper PCM down to SAMPLE_RATE so the near-end and
# far-end streams agree (AEC3 requires matching rates).
SAMPLE_RATE = 16_000
# WebRTC APM mandates exactly 10 ms blocks. At 16 kHz that's 160 samples.
# We drive the audio device at this block size so that every mic read maps
# 1:1 to an AEC call; no internal reframing needed for the AEC path.
AEC_BLOCK_SAMPLES = 160  # 10 ms at SAMPLE_RATE
# Silero VAD wants exactly 512 samples per call at 16 kHz (~32 ms). We
# accumulate AEC-cleaned 10 ms blocks into a 512-sample window and run
# VAD whenever the window is full. The translate-mode loop step also
# consumes audio in 512-sample windows, so its 32 ms-based frame
# counters keep working unchanged across the AEC refactor.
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
    # through TTS). The primary defence against the mic picking up our
    # own TTS is now WebRTC AEC3 (see `aec_*` settings below). The
    # echo-similarity post-filter remains as a backstop: it drops ASR
    # finals whose token set looks like recent assistant speech, which
    # catches whatever residual the AEC misses (notably during the
    # first ~second of TTS while the adaptive filter is converging,
    # and on configurations where the speaker-mic delay differs
    # significantly from `aec_stream_delay_ms`).
    echo_similarity_threshold: float = 0.55  # 0..1; higher = stricter match required to drop
    piper_length_scale: float | None = None  # >1.0 slower, <1.0 faster; None = voice default
    piper_speaker_id: int | None = None  # for multi-speaker voices

    # ---- AEC (WebRTC AEC3 via livekit.rtc.AudioProcessingModule) ----
    # Master toggle. If livekit.rtc isn't installed at start() time we
    # log a warning and run as if this were False regardless.
    aec_enabled: bool = True
    # Render-to-capture delay in ms. Per the WebRTC AEC3 contract:
    #   delay = (t_render - t_analyze) + (t_process - t_capture)
    # where t_analyze is when we hand a frame to process_reverse_stream
    # and t_render is when its first sample is actually emitted by the
    # speaker; t_capture is when the mic recorded a sample and t_process
    # is when we hand it to process_stream.
    #
    # In this codebase, both teeing points are tight by construction:
    # the TTS playback thread pushes reference into the ref buffer
    # immediately after PortAudio's RawOutputStream.write() returns
    # (write blocks until PortAudio has accepted the bytes into its
    # output ring), and the mic thread calls process_reverse_stream
    # one block before process_stream on every iteration. So the
    # remaining delay is the PortAudio output buffer drain time plus
    # the acoustic speaker->mic flight time plus the PortAudio input
    # buffer fill time. On built-in laptop hardware that totals
    # roughly 30-80ms; on wired USB headsets, similar; on Bluetooth
    # output it can exceed 200ms and AEC3 will struggle regardless.
    #
    # 60ms is a reasonable single default for the common case
    # (built-in or wired USB I/O). AEC3 adapts ±60ms or so from this
    # internally, so 60 ± 60ms covers most realistic setups. If echo
    # persists into long utterances, raise this (Bluetooth output,
    # high system load). If legitimate user speech is getting clipped
    # mid-word during TTS, lower it. Override via CHEAPIM_AEC_DELAY_MS.
    aec_stream_delay_ms: int = 60
    # WebRTC's other audio enhancements. NS denoises the mic; AGC
    # normalises mic loudness; HPF rolls off DC and rumble.
    #
    # NS is OFF by default. It seemed harmless until AEC actually
    # started working, at which point it became destructive: during
    # double-talk (user speaks while TTS plays), AEC3 leaves a small
    # echo residual mixed with the user's voice, and NS treats that
    # mix as "noisy" and broadband-suppresses it. The user's voice
    # gets attenuated along with the residual, leaving Kroko near
    # silence and ruining transcription. NS is designed for
    # stationary noise (HVAC, fan hum), not for use alongside an
    # active AEC where the "noise" is correlated with a reference
    # signal. Leave NS off; if your environment has bad stationary
    # noise, address it at the mic-source level instead.
    aec_noise_suppression: bool = False
    aec_high_pass_filter: bool = True
    aec_auto_gain_control: bool = False  # off by default: Kroko handles dynamics fine,
                                         # and AGC can pump-up speaker bleed during silent
                                         # stretches in a way that defeats AEC.
    # Barge-in suppression window at TTS start. AEC3's adaptive
    # filter needs some double-talk-free reference audio to converge
    # to a useful cancellation; before that, echo bleeds through and
    # falsely trips VAD as user speech. The orchestrator reads
    # `audio.tts_elapsed_seconds()` and ignores `user_started_speaking`
    # while elapsed < this threshold. With consumer-driven reference
    # timing (see _push_aec_reference / _pop_aec_reference) AEC3
    # typically converges in 100-300ms, so 400ms is a comfortable
    # margin while still allowing fast barge-in ("wait, stop").
    # Raise if you see the assistant self-bargeing on the first
    # words of long utterances. Set to 0 to disable.
    aec_convergence_ms: int = 400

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
    # AEC overrides. Disabling via env is the escape hatch for
    # debugging or for headphone-only deployments where echo doesn't
    # exist and the AEC tail could slightly hurt ASR.
    aec_enabled = os.environ.get("CHEAPIM_AEC_ENABLED", "1") not in ("0", "false", "False")
    aec_delay_str = os.environ.get("CHEAPIM_AEC_DELAY_MS")
    aec_delay = int(aec_delay_str) if aec_delay_str else 60
    return AudioConfig(
        kroko_model_dir=model_dir,
        piper_model_path=piper_path,
        device=device,
        piper_length_scale=float(length_scale_str) if length_scale_str else None,
        piper_speaker_id=int(speaker_id_str) if speaker_id_str else None,
        aec_enabled=aec_enabled,
        aec_stream_delay_ms=aec_delay,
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
        # Monotonic timestamp of when the current speak() began
        # playback (started_at line at the top of speak()). 0.0 when
        # not speaking. Live counterpart of last_speech_info.started_at
        # (which only exists post-utterance). The orchestrator reads
        # `tts_elapsed_seconds()` off this to suppress barge-in during
        # AEC's convergence window — AEC3's adaptive filter needs ~0.5-2s
        # of double-talk-free reference before it can subtract echo
        # accurately, and self-barge during that window otherwise
        # cancels every reply within its first second.
        self._tts_started_at: float = 0.0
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
        # ---- AEC state ----
        # livekit.rtc.AudioProcessingModule, configured for AEC3.
        # None when AEC is disabled or livekit.rtc isn't installed
        # (in which case the mic loop bypasses AEC entirely).
        self._apm: Any = None
        # Far-end reference buffer: a flat bytearray of int16-LE PCM
        # at SAMPLE_RATE (16kHz mono), already resampled from the
        # Piper voice's native rate. The TTS playback thread appends
        # to this buffer AFTER its blocking RawOutputStream.write()
        # returns -- at that point PortAudio has accepted the bytes
        # into its output ring, so "the bytes are going to play very
        # soon" is the closest software-visible proxy for t_render.
        # The mic thread drains exactly AEC_BLOCK_SAMPLES*2 bytes per
        # 10ms tick, in lockstep with process_reverse_stream() calls.
        #
        # Why a flat bytearray and not a deque of pre-chunked blocks?
        # AEC3 requires that t_analyze (the moment we call
        # process_reverse_stream for a block) tracks t_render
        # (when that block plays) by a roughly constant offset.
        # A producer-pushed deque breaks this: Piper synthesizes
        # faster than real-time and bursts whole chunks at once, so
        # the deque-pop-rate decoupled t_analyze from t_render and
        # the filter never converged. With a consumer-drained flat
        # buffer the mic thread's wall-clock PortAudio read cadence
        # sets the rate, and t_render - t_analyze is bounded by the
        # PortAudio output buffer drain time -- a small near-constant
        # value that aec_stream_delay_ms can compensate for.
        self._aec_ref_pcm: bytearray = bytearray()
        self._aec_ref_lock = threading.Lock()
        # Cap on buffered reference: ~500ms. If the mic thread stalls
        # (GIL contention, system overload) the producer would
        # otherwise grow this unboundedly. When we hit the cap we
        # drop oldest bytes -- a stalled mic thread means whatever
        # reference is sitting at the front of the buffer corresponds
        # to audio that already played, so its echo has already
        # passed through process_stream un-cancelled and there's
        # nothing AEC can do with it anymore. Dropping oldest lets
        # us re-converge on fresh playback when the mic thread
        # catches up.
        self._aec_ref_cap_bytes: int = SAMPLE_RATE * 2 // 2  # 500ms
        # Resampler for Piper output -> SAMPLE_RATE. Built lazily on
        # the first speak() call once we know the voice's native rate.
        # Reset (and rebuilt) if the voice's sample rate ever changes.
        self._aec_ref_resampler: Any = None
        self._aec_ref_resampler_in_rate: int = 0
        # Cached classes (set when APM builds). None when AEC is off.
        self._aec_AudioFrame: Any = None
        self._aec_AudioResampler: Any = None
        self._aec_AudioResamplerQuality: Any = None
        # Mic-clipping detector state. Counters reset every 5-second
        # window; `_clip_warned` latches once we've warned (we don't
        # spam — one warning per process lifetime is plenty).
        self._clip_count: int = 0
        self._clip_window_samples: int = 0
        self._clip_warned: bool = False

    # ---------- lifecycle ----------

    async def start(self, event_queue: asyncio.Queue) -> None:
        self._event_queue = event_queue
        self._loop = asyncio.get_running_loop()
        self._load_models()
        self._build_apm()
        self._build_whisper_client()
        self._start_mic_thread()
        log.info(
            "AudioIO started (kroko: %s, piper: %s, whisper: %s, aec: %s)",
            self.cfg.kroko_model_dir,
            self.cfg.piper_model_path,
            self.cfg.whisper_url,
            "on" if self._apm is not None else "off",
        )

    def _build_apm(self) -> None:
        """Construct the WebRTC AudioProcessingModule for echo cancellation.

        Soft-fails to None if `livekit.rtc` isn't installed or if
        construction raises -- AEC degrades to no-op rather than
        taking down the audio path. The mic loop checks `self._apm is
        not None` per iteration.
        """
        if not self.cfg.aec_enabled:
            log.info("AEC: disabled by config")
            return
        try:
            from livekit import rtc as _lkrtc  # type: ignore
        except ImportError:
            log.warning(
                "AEC: livekit.rtc not installed; running without echo "
                "cancellation. `pip install livekit` to enable. "
                "(On speakers, TTS will sometimes self-barge.)"
            )
            return
        try:
            apm = _lkrtc.AudioProcessingModule(
                echo_cancellation=True,
                noise_suppression=self.cfg.aec_noise_suppression,
                high_pass_filter=self.cfg.aec_high_pass_filter,
                auto_gain_control=self.cfg.aec_auto_gain_control,
            )
            apm.set_stream_delay_ms(self.cfg.aec_stream_delay_ms)
        except Exception:  # noqa: BLE001
            log.exception("AEC: APM construction failed; continuing without AEC")
            return
        self._apm = apm
        # Stash the AudioFrame class so the mic / reference paths
        # don't re-import on every block.
        self._aec_AudioFrame = _lkrtc.AudioFrame
        # And the AudioResampler class (None means scipy fallback /
        # error; built lazily once we know the Piper rate).
        self._aec_AudioResampler = getattr(_lkrtc, "AudioResampler", None)
        self._aec_AudioResamplerQuality = getattr(_lkrtc, "AudioResamplerQuality", None)
        log.info(
            "AEC: ready (impl=%s, delay=%dms, ns=%s, hpf=%s, agc=%s)",
            type(apm).__name__,
            self.cfg.aec_stream_delay_ms,
            self.cfg.aec_noise_suppression,
            self.cfg.aec_high_pass_filter,
            self.cfg.aec_auto_gain_control,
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
        """Runs in a thread. Reads frames, runs AEC, runs VAD, feeds
        ASR, and emits events into the asyncio queue via
        run_coroutine_threadsafe.

        The mic stays open through TTS so the user can barge in. To
        keep barge-in detection from firing on the assistant's own
        voice coming back through the speakers, every 10 ms mic block
        is passed through WebRTC AEC3 first, with the matching TTS
        playback block as the far-end reference. After AEC, the
        cleaned block is appended to a 512-sample sliding window;
        whenever the window fills, Silero VAD + Kroko (normal mode)
        or the translate-loop step (translate mode) run on the full
        512-sample frame — exactly as before. The 32 ms cadence into
        VAD/ASR/translate is preserved, which keeps all downstream
        timing (VAD silence counters, translate phrase-pause frames,
        Kroko's endpointer) unchanged.

        If AEC is unavailable (no livekit.rtc, or build failed), the
        cleaning step is a no-op and behaviour falls back to the old
        token-overlap post-filter on finals.

        Translate-mode branch: same as before, except the 512-sample
        frame fed to `_translate_loop_step` is AEC-cleaned.
        """
        assert self._sd is not None and self._recognizer is not None
        sd = self._sd
        stream = self._recognizer.create_stream()

        # Hysteresis state for VAD (normal mode): how many consecutive
        # silent frames before we declare end-of-turn. Counted in
        # 32 ms windows (the unit we feed VAD), independent of the
        # 10 ms AEC block size.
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

        # 512-sample (32 ms) accumulator. AEC-cleaned 10 ms blocks are
        # concatenated here; we slice off 512-sample windows for VAD
        # whenever the accumulator is long enough. Worst case after
        # one device read: 512 + 160 - 1 = 671 samples carried.
        vad_accum = np.zeros(0, dtype=np.float32)

        log.info(
            "mic loop: opening device=%s rate=%d block=%d (AEC %s)",
            self.cfg.device, SAMPLE_RATE, AEC_BLOCK_SAMPLES,
            "on" if self._apm is not None else "off",
        )
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            # 10 ms blocks so each mic read is one AEC quantum. The
            # original 32 ms (512-sample) block worked fine for VAD
            # but doesn't divide WebRTC APM's mandatory 10 ms frame
            # size, so we'd otherwise need a reframing buffer.
            blocksize=AEC_BLOCK_SAMPLES,
            device=self.cfg.device,
        ) as in_stream:
            while not self._mic_stop.is_set():
                frame, _overflowed = in_stream.read(AEC_BLOCK_SAMPLES)
                block = frame[:, 0].astype(np.float32)

                # ---- Clip detection ----
                # If mic gain is too high in the OS audio settings, the
                # signal hits ±1.0 and clips. Clipped audio is
                # unrecoverably distorted: ASR misrecognizes everything,
                # VAD over-triggers, and no amount of downstream
                # processing can restore the original. We can't fix
                # this from code (it's a system mixer setting), but we
                # can detect it and tell the user. One-shot so it
                # doesn't spam.
                if not self._clip_warned:
                    self._clip_count += int(
                        np.sum(np.abs(block) > 0.99)
                    )
                    self._clip_window_samples += AEC_BLOCK_SAMPLES
                    if self._clip_window_samples >= SAMPLE_RATE * 5:
                        # 5-second window. >0.5% clipped samples is
                        # audible distortion. 1 in 200 samples at the
                        # ceiling is roughly the level where speech
                        # becomes noticeably scratchy.
                        ratio = self._clip_count / self._clip_window_samples
                        if ratio > 0.005:
                            log.warning(
                                "MIC INPUT IS CLIPPING: %.1f%% of samples "
                                "at digital ceiling over last 5s. Lower "
                                "your microphone input volume in system "
                                "audio settings (Linux: alsamixer / "
                                "pavucontrol, macOS: System Settings > "
                                "Sound > Input, Windows: Sound Settings > "
                                "Input device properties). Transcription "
                                "will be poor until this is fixed.",
                                ratio * 100.0,
                            )
                            self._clip_warned = True
                        # Reset window whether we warned or not.
                        self._clip_count = 0
                        self._clip_window_samples = 0

                # ---- AEC ----
                # Only run AEC when echo is actually possible -- TTS
                # is currently playing, or its tail is still draining
                # out of PortAudio's output buffer (~80-200ms after
                # _tts_playing.clear()). At all other times the mic
                # has nothing to cancel against, and running AEC
                # adds nothing but spectral distortion and a 2-6 dB
                # broadband loss that wrecks Kroko's transcription.
                # WebRTC AEC3 is not designed to be a no-op on
                # user-only speech; it processes every block,
                # high-pass filters, and applies subtle residual
                # suppression based on its internal noise estimate
                # -- harmless for a Zoom call, fatal for a downstream
                # ASR trained on clean speech.
                #
                # Gate: TTS playing OR within 200ms of TTS stopping.
                # The 200ms covers the device output buffer drain and
                # any room reverb tail. After that, the speaker is
                # silent and the mic signal is pure user audio.
                aec_window = (
                    self._tts_playing.is_set()
                    or (self._tts_last_stopped_at > 0
                        and (_aec_now() - self._tts_last_stopped_at) < 0.2)
                )
                if self._apm is not None and aec_window:
                    block = self._run_aec_on_block(block)
                vad_accum = np.concatenate([vad_accum, block])

                # Drain as many full 512-sample windows as we have.
                # Almost always 0 or 1 per iteration (every ~3.2 mic
                # reads fills one VAD window).
                while vad_accum.shape[0] >= FRAME_SAMPLES:
                    samples = vad_accum[:FRAME_SAMPLES]
                    vad_accum = vad_accum[FRAME_SAMPLES:]

                    speech_prob = self._vad_probability(samples)
                    is_speech = speech_prob >= self.cfg.vad_speech_threshold
                    translate_now = self._translate_enabled.is_set()

                    # Mode transitions: reset Kroko + clear VAD/translate
                    # state at the boundary so a stale partial from the
                    # outgoing mode can't surface in the incoming one.
                    if translate_now != prev_translate_enabled:
                        if not translate_now:
                            tl_state.reset()
                        self._recognizer.reset(stream)
                        last_partial_emitted = ""
                        is_speaking = False
                        consec_silent = 0
                        prev_translate_enabled = translate_now

                    if translate_now:
                        self._translate_loop_step(samples, is_speech, tl_state)
                        continue

                    # ---- normal mode ----
                    # Feed ASR continuously; sherpa handles silence fine.
                    stream.accept_waveform(SAMPLE_RATE, samples.tolist())
                    while self._recognizer.is_ready(stream):
                        self._recognizer.decode_stream(stream)

                    if is_speech:
                        if not is_speaking:
                            is_speaking = True
                            consec_silent = 0
                            # Reset ASR state at the start of a user
                            # turn. Even with AEC active, the decoder
                            # may have been chewing on residual TTS
                            # bleed from the preceding silence (AEC's
                            # first ~100ms of every utterance isn't
                            # fully converged, and double-talk leaves
                            # some breakthrough). Without this reset,
                            # the final could be a concat of "residual
                            # assistant words" + "user's barge-in".
                            # With AEC the residual is much smaller
                            # than before, but the reset still costs
                            # at most one 32 ms frame so we keep it.
                            self._recognizer.reset(stream)
                            last_partial_emitted = ""
                            # Emit start-of-speech immediately. With
                            # AEC enabled, speaker bleed is suppressed
                            # at the sample level before VAD sees it,
                            # so this event firing actually means a
                            # human is talking (instead of "VAD heard
                            # something that might be us"). The token-
                            # overlap filter on finals is kept as a
                            # safety net for residual echo during AEC
                            # convergence and double-talk.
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
                                            "self-transcription "
                                            "(post-AEC residual): %r",
                                            final,
                                        )
                                    else:
                                        self._emit("user_finished_speaking", final)

    def _run_aec_on_block(self, block: np.ndarray) -> np.ndarray:
        """Run one 10 ms float32 mic block through AEC. Returns the
        cleaned block, same shape/dtype.

        Drains 320 bytes (160 int16 samples = 10ms @ SAMPLE_RATE)
        from the flat reference buffer. If the buffer is short
        (TTS not playing, or hasn't started writing yet) we fall
        back to silence -- APM requires a continuous reverse stream;
        gaps cause its delay estimator to drift. Pushes both
        through APM, then converts back to float32.

        Errors here log at debug and fall through with the original
        block -- AEC failure shouldn't take down the mic.
        """
        assert self._apm is not None
        try:
            block_bytes = AEC_BLOCK_SAMPLES * 2  # int16
            with self._aec_ref_lock:
                if len(self._aec_ref_pcm) >= block_bytes:
                    ref_bytes = bytes(self._aec_ref_pcm[:block_bytes])
                    del self._aec_ref_pcm[:block_bytes]
                else:
                    ref_bytes = None
            if ref_bytes is None:
                ref_i16 = np.zeros(AEC_BLOCK_SAMPLES, dtype=np.int16)
            else:
                ref_i16 = np.frombuffer(ref_bytes, dtype=np.int16)

            mic_i16 = np.clip(block * 32767.0, -32768, 32767).astype(np.int16)

            ref_frame = self._aec_AudioFrame(
                data=ref_i16.tobytes(),
                sample_rate=SAMPLE_RATE,
                num_channels=1,
                samples_per_channel=AEC_BLOCK_SAMPLES,
            )
            mic_frame = self._aec_AudioFrame(
                data=mic_i16.tobytes(),
                sample_rate=SAMPLE_RATE,
                num_channels=1,
                samples_per_channel=AEC_BLOCK_SAMPLES,
            )
            # Reverse stream first — APM uses the most recently
            # supplied reverse-stream block as the reference for the
            # next forward block.
            self._apm.process_reverse_stream(ref_frame)
            self._apm.process_stream(mic_frame)

            # process_stream wrote cleaned PCM back into mic_frame's
            # buffer in place. Read it out as int16; copy because the
            # frame's underlying bytearray may be reused by APM.
            cleaned_i16 = np.frombuffer(mic_frame.data, dtype=np.int16).copy()
            return cleaned_i16.astype(np.float32) / 32768.0
        except Exception:  # noqa: BLE001
            log.debug("AEC block failed; passing mic through", exc_info=True)
            return block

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
        self._tts_started_at = started_at
        self._tts_playing.set()
        # Prime the AEC reference buffer with 80ms of silence at
        # SAMPLE_RATE. The mic thread starts consuming reference as
        # soon as _tts_playing is set, which is before the first
        # Piper chunk has been synthesized (ONNX inference takes
        # ~200ms). Without priming, the mic thread drains the empty
        # buffer to silence-substitute, and even after real audio
        # starts arriving via _push_aec_reference, the consumer can
        # drain it to empty between producer bursts (a 20ms producer
        # slice vs 10ms consumer tick: if push lands right after a
        # consumer pull, the consumer empties it before the next
        # push). Empty-then-refilled reference is worse than never-fed
        # reference for AEC3: the filter loses its state estimate
        # every time the buffer empties.
        #
        # 80ms = 1280 samples = 2560 bytes at 16kHz int16. That's a
        # comfortable floor that absorbs any producer-consumer drift
        # without becoming so deep that t_render - t_analyze drifts
        # past the AEC3 search range.
        if self._apm is not None:
            silence_bytes = bytes(SAMPLE_RATE * 2 * 80 // 1000)
            with self._aec_ref_lock:
                self._aec_ref_pcm.extend(silence_bytes)
        try:
            await asyncio.to_thread(self._stream_synthesize_and_play, text)
        finally:
            self._tts_playing.clear()
            self._tts_started_at = 0.0
            self._tts_last_stopped_at = _time.monotonic()
            # Clear leftover reference. There may be a tail of bytes
            # in the buffer corresponding to audio that has already
            # finished playing — by the time the mic thread would
            # consume them, the echo is long gone. Worse, leaving
            # them means the next utterance starts with stale
            # reference feeding the AEC at the moment we most need
            # accurate convergence. Wiping at speak-end gives each
            # utterance a clean slate.
            if self._apm is not None:
                with self._aec_ref_lock:
                    self._aec_ref_pcm.clear()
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

    def _push_aec_reference(self, pcm_bytes: bytes, src_sample_rate: int) -> None:
        """Resample a TTS chunk's int16 PCM to SAMPLE_RATE and append
        it to the flat reference buffer. Runs on the TTS playback
        worker thread, AFTER the corresponding RawOutputStream.write()
        returns (see _stream_synthesize_and_play).

        - If Piper's native rate already matches SAMPLE_RATE, skip
          resampling. (Most en_US voices are 22050; en_US-lessac-low
          and a few others are 16000.)
        - Resampler is built lazily so we know the source rate. If
          the rate changes mid-run (a voice swap), rebuild.
        - The buffer is capped at ~500ms; if the mic thread has
          fallen far behind, we drop oldest bytes. See the comment
          on _aec_ref_cap_bytes for why drop-oldest is correct here
          even though it's wrong for the old deque-based design.

        Errors here are best-effort; they log at debug and do not
        propagate (we don't want a resampler hiccup to abort speech).
        """
        try:
            # Reinterpret the int16 LE bytes without a copy. If the
            # PCM happens to come from a memoryview we cast to bytes
            # for stability across Piper versions.
            src_i16 = np.frombuffer(bytes(pcm_bytes), dtype=np.int16)
            if src_sample_rate == SAMPLE_RATE:
                resampled_bytes = src_i16.tobytes()
            else:
                resampled_i16 = self._resample_for_aec(src_i16, src_sample_rate)
                if resampled_i16.size == 0:
                    return
                resampled_bytes = resampled_i16.tobytes()

            with self._aec_ref_lock:
                self._aec_ref_pcm.extend(resampled_bytes)
                # Cap at ~500ms (drop-oldest). If we're past the cap
                # the mic thread is far behind and the bytes at the
                # front of the buffer correspond to audio whose echo
                # has already passed through process_stream
                # un-cancelled -- there's nothing AEC can do with
                # them now. Keeping the most recent 500ms gives the
                # filter a chance to re-converge when the mic thread
                # catches up.
                overflow = len(self._aec_ref_pcm) - self._aec_ref_cap_bytes
                if overflow > 0:
                    del self._aec_ref_pcm[:overflow]
                    log.warning(
                        "AEC: ref buffer over cap, dropped %d oldest bytes "
                        "(mic thread is behind; AEC will briefly lose "
                        "convergence)",
                        overflow,
                    )
        except Exception:  # noqa: BLE001
            log.warning(
                "AEC reference push failed; AEC will pass mic through "
                "uncancelled until this is resolved",
                exc_info=True,
            )

    def _resample_for_aec(
        self, src_i16: np.ndarray, src_sample_rate: int
    ) -> np.ndarray:
        """Resample int16 PCM from `src_sample_rate` -> SAMPLE_RATE.

        Uses livekit.rtc.AudioResampler (SoX) when available; falls
        back to numpy linear interpolation if not. AEC's reference
        signal doesn't need audiophile quality — AEC3 itself uses
        sub-band analysis that tolerates moderate resampling
        artefacts — but SoX is preferred so the linear-interp branch
        is really just a safety net.

        Rebuilds the resampler if the source rate changes (which
        only happens on voice swap; doesn't happen mid-utterance).
        """
        if (
            self._aec_ref_resampler is None
            or self._aec_ref_resampler_in_rate != src_sample_rate
        ):
            if self._aec_AudioResampler is not None:
                try:
                    quality = (
                        self._aec_AudioResamplerQuality.QUICK
                        if self._aec_AudioResamplerQuality is not None
                        else None
                    )
                    kwargs: dict[str, Any] = dict(
                        input_rate=src_sample_rate,
                        output_rate=SAMPLE_RATE,
                        num_channels=1,
                    )
                    if quality is not None:
                        kwargs["quality"] = quality
                    self._aec_ref_resampler = self._aec_AudioResampler(**kwargs)
                    self._aec_ref_resampler_in_rate = src_sample_rate
                    log.info(
                        "AEC: SoX resampler ready (%d Hz -> %d Hz)",
                        src_sample_rate, SAMPLE_RATE,
                    )
                except Exception:  # noqa: BLE001
                    log.debug(
                        "AEC: SoX resampler build failed; using linear",
                        exc_info=True,
                    )
                    self._aec_ref_resampler = "linear"
                    self._aec_ref_resampler_in_rate = src_sample_rate
            else:
                self._aec_ref_resampler = "linear"
                self._aec_ref_resampler_in_rate = src_sample_rate

        if self._aec_ref_resampler == "linear":
            # Cheap linear interpolation. Acceptable for AEC
            # reference: AEC3 is robust to a few dB of frequency
            # response error in the reference. We never play this
            # audio; the user only hears the speaker stream.
            ratio = SAMPLE_RATE / src_sample_rate
            n_out = int(round(src_i16.shape[0] * ratio))
            if n_out <= 0:
                return np.zeros(0, dtype=np.int16)
            x_in = np.arange(src_i16.shape[0], dtype=np.float64)
            x_out = np.linspace(
                0, src_i16.shape[0] - 1, n_out, dtype=np.float64
            )
            interp = np.interp(x_out, x_in, src_i16.astype(np.float64))
            return interp.astype(np.int16)

        # SoX path. push() returns a list of AudioFrame; concat their
        # data buffers. Frames are int16 LE, mono.
        #
        # livekit 1.1.x's AudioResampler.push() does
        #   bdata = data if isinstance(data, bytearray) else data.data.cast("b")
        # which crashes on plain `bytes` (no .data attribute). Pass a
        # bytearray. We construct from src_i16's buffer directly to
        # avoid a redundant bytes() round-trip.
        try:
            out_frames = self._aec_ref_resampler.push(bytearray(src_i16.tobytes()))
        except Exception:  # noqa: BLE001
            # SoX resampler is wedged for some other reason -- fall
            # back to linear so AEC keeps getting reference. This is
            # critical: a silent resampler failure means the ref
            # buffer stays empty, AEC has nothing to cancel against,
            # and TTS goes straight to ASR. Log at WARNING because
            # the user needs to know AEC quality just regressed.
            log.warning(
                "AEC: SoX resampler push failed; falling back to linear "
                "for the rest of this run",
                exc_info=True,
            )
            self._aec_ref_resampler = "linear"
            ratio = SAMPLE_RATE / src_sample_rate
            n_out = int(round(src_i16.shape[0] * ratio))
            if n_out <= 0:
                return np.zeros(0, dtype=np.int16)
            x_in = np.arange(src_i16.shape[0], dtype=np.float64)
            x_out = np.linspace(
                0, src_i16.shape[0] - 1, n_out, dtype=np.float64
            )
            interp = np.interp(x_out, x_in, src_i16.astype(np.float64))
            return interp.astype(np.int16)
        if not out_frames:
            return np.zeros(0, dtype=np.int16)
        chunks = [np.frombuffer(f.data, dtype=np.int16) for f in out_frames]
        return np.concatenate(chunks)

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
                # `audio_int16_bytes` is the format documented in
                # piper1-gpl's Python API. Slice into small sub-chunks
                # so write+push happen in lockstep at the audio device
                # rate, not in one big up-front gulp.
                #
                # Why slice: Piper sometimes yields one giant chunk per
                # sentence (especially for short sentences). Writing
                # the whole thing in a single out_stream.write() call
                # blocks for the entire playback duration, during which
                # AEC sees zero reference. Slicing into 20ms pieces
                # means write() blocks ~20ms at a time, and we tee
                # reference for each piece RIGHT AFTER write() returns
                # — i.e., right after PortAudio accepted it into the
                # output ring. The mic thread, draining at 10ms per
                # tick, sees those reference bytes within ~20ms of
                # when the corresponding echo hits the mic. That's
                # exactly the alignment AEC3 needs.
                pcm = chunk.audio_int16_bytes
                # 20ms at the voice's sample rate, in bytes.
                # int16 = 2 bytes per sample.
                slice_bytes = int(sample_rate * 0.020) * 2
                offset = 0
                pcm_len = len(pcm)
                while offset < pcm_len:
                    if self._tts_cancel.is_set():
                        log.info("speak: cancelled mid-chunk")
                        return
                    end = min(offset + slice_bytes, pcm_len)
                    sub = pcm[offset:end]
                    try:
                        out_stream.write(sub)
                    except Exception:
                        # write() may raise if cancel_speaking has
                        # already started tearing the stream down
                        # from another thread. Treat as clean cancel.
                        if self._tts_cancel.is_set():
                            log.info("speak: cancelled (write raised after cancel)")
                            return
                        raise
                    # Tee AFTER the write so the reference timestamp
                    # tracks PortAudio's acceptance of the samples,
                    # not Piper's faster-than-realtime production rate.
                    if self._apm is not None and sample_rate is not None:
                        self._push_aec_reference(sub, sample_rate)
                    if sample_rate:
                        with self._speech_lock:
                            self._current_speech_audio_seconds += (
                                len(sub) / 2 / sample_rate
                            )
                    offset = end
        finally:
            if out_stream is not None:
                try:
                    # Drain anything still queued so we don't truncate
                    # the last few ms of the utterance. On cancel the
                    # remaining queued audio (~20ms) plays out the
                    # device; that's the price of avoiding the ALSA
                    # xruns that out_stream.abort() used to produce.
                    if not self._tts_cancel.is_set():
                        out_stream.stop()
                except Exception:  # noqa: BLE001
                    log.debug("output stream stop failed", exc_info=True)
                try:
                    out_stream.close()
                except Exception:  # noqa: BLE001
                    log.debug("output stream close failed", exc_info=True)

    def cancel_speaking(self) -> None:
        """Stop TTS at the next sub-chunk boundary (~20ms).

        We used to call out_stream.abort() here to force PortAudio to
        drop its output buffer mid-write. That made cancel hit within
        a few ms, but it produces ALSA xruns on Linux that degrade
        the audio device's shared state — after 2-3 cancels the input
        stream starts returning bad data or stops returning anything
        at all. With the current 20ms-sub-chunk playback loop, just
        setting _tts_cancel is enough: the next iteration's check at
        the top of the while loop fires within 20ms, and the device
        drains its already-queued 20ms cleanly without ALSA
        complaining. The end-user perceived latency between "you start
        talking" and "TTS stops" goes from ~5ms to ~25ms, which is
        not noticeable.
        """
        if not self._tts_playing.is_set():
            return
        self._tts_cancel.set()

    @property
    def is_speaking(self) -> bool:
        return self._tts_playing.is_set()

    def tts_elapsed_seconds(self) -> float:
        """How long the current TTS utterance has been playing, in
        wall-clock seconds. Returns 0.0 when not speaking.

        Used by the orchestrator to gate barge-in during AEC3's
        adaptive-filter convergence window: the first ~1-2s of each
        utterance, the filter hasn't seen enough reference audio to
        cancel echo accurately, so speaker bleed leaks through to VAD
        and looks like a user barge-in. Suppressing barge-in for that
        window costs nothing UX-wise (the user can't realistically
        interrupt the first second of a reply) and prevents the
        assistant from cancelling its own answer's opening.
        """
        if not self._tts_playing.is_set():
            return 0.0
        import time as _time
        return _time.monotonic() - self._tts_started_at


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