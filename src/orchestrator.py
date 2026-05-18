"""The orchestrator.

A single Python process running an asyncio event loop. Consumes audio
events (VAD + ASR), vision events (count/pose), and background-task
completions; routes them through the triggers table and the foreground
LLM; speaks via TTS.

The triggers table is the central data structure (see SPEC.md). It is
written by the foreground model in response to user instructions and
read by every event handler.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from . import background, foreground, modes
from .audio import AudioIO, config_from_env as audio_config_from_env
from .background import BackgroundContext, BackgroundTask, new_task, worker_loop
from .foreground import (
    build_assistant_turn,
    build_deepinfra_client,
    build_system_note,
    build_user_turn,
    load_system_prompt,
    stream_turn,
    trim_history,
)
from .vision import VisionConfig, VisionWorker
from .web.server import ChartServer

log = logging.getLogger("cheap_im")


# ---------- triggers table ----------


@dataclass
class Trigger:
    id: str
    type: str  # "visual_watcher"
    event: str  # "new_person_in_frame" | "slouch_sustained"
    say: str
    cooldown_seconds: float
    last_fired_at: float | None = None
    # Lifetime fire count since registration. History gets trimmed to
    # 20 user turns, so the model can't reliably count past fires by
    # scanning conversation alone — it'll either refuse ("I don't have
    # a counter for that") or guess. Surfacing the count in every
    # triggers summary gives it an authoritative source.
    fire_count: int = 0

    def in_cooldown(self, now: float) -> bool:
        return self.last_fired_at is not None and (now - self.last_fired_at) < self.cooldown_seconds


@dataclass
class PendingInterjection:
    phrase: str
    deadline: float  # monotonic time after which we fire even if user still speaking
    source: str  # which trigger produced this; for logging


# ---------- orchestrator ----------


@dataclass
class Stats:
    foreground_calls: int = 0
    background_tasks: int = 0
    triggers_fired: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Translate mode bills per minute of audio sent to Whisper, not per
    # token. Tracked separately and added to the cost estimate below.
    whisper_audio_seconds: float = 0.0

    def estimated_cost_usd(self) -> float:
        # Llama-3.1-8B-Instruct-Turbo: $0.02/$0.03 per Mtok.
        # DeepSeek-V3.2: $0.26/$0.38 per Mtok. We bucket everything into
        # the cheaper rate here for a lower-bound; logs additionally
        # report token totals so the true number can be derived.
        token_cost = (self.input_tokens * 0.02 + self.output_tokens * 0.03) / 1_000_000
        # whisper-large-v3-turbo on DeepInfra: $0.0002 per minute of audio.
        whisper_cost = (self.whisper_audio_seconds / 60.0) * 0.0002
        return token_cost + whisper_cost


class Orchestrator:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.events: asyncio.Queue = asyncio.Queue()
        self.bg_in: asyncio.Queue[BackgroundTask] = asyncio.Queue()
        self.bg_out: asyncio.Queue[BackgroundTask] = asyncio.Queue()
        self.triggers: list[Trigger] = []
        self.mode = modes.ModeState()
        self.history: list[dict[str, Any]] = []
        self.pending_notes: list[str] = []
        self.pending_interjections: list[PendingInterjection] = []
        # Background tasks whose results should be spoken by the foreground
        # the moment the user is no longer talking. The chart task does
        # *not* end up in here — the chart IS the output, it doesn't need
        # narration. Only result-bearing tasks (search) auto-speak. See
        # `_on_task_completed` and `_auto_speak_gate`.
        self.pending_auto_speak: list[BackgroundTask] = []
        # Most recently completed successful search task, if any. Used to
        # wire search results into a chart task delegated immediately
        # after. The chart task does NOT do its own web search; if the
        # foreground delegates a search and then a chart, the snippets
        # and source domains from the search flow into the chart via
        # _delegate's snapshot-and-attach step. Cleared once consumed
        # (consume-on-use) so an old, unrelated search can't taint a
        # later chart on a different topic. Also cleared on barge-in
        # and on a new search.
        self.last_search_task: BackgroundTask | None = None
        # In-flight background tasks (delegated, not yet completed).
        # Indexed by task_id. Used to surface pending work to the model
        # via the triggers/mode summary so it can answer "where is the
        # chart?" honestly instead of inventing contents. Populated in
        # `_delegate`, drained in `_on_task_completed`.
        self.inflight_tasks: dict[str, BackgroundTask] = {}
        # How long to wait after a task completes before barging in with
        # the answer, when the user isn't speaking. Gives any in-flight
        # user utterance a moment to register as "speaking" so we don't
        # talk over the start of someone's next question.
        self.auto_speak_grace_s = 0.4
        self.user_speaking = False
        self.stats = Stats()
        self.token_cap = int(os.environ.get("CHEAPIM_TOKEN_CAP", "100000"))
        # The in-flight foreground turn, if any. We run foreground turns
        # as detached tasks rather than awaiting them inline in the event
        # loop so that audio events (notably user_started_speaking for
        # barge-in) can be processed *while* the foreground turn is
        # streaming and speaking. If we awaited inline, the event loop
        # would be parked inside _on_audio for the previous user turn,
        # and the barge-in event would sit in the queue until TTS
        # finished -- exactly the "barge-in is ignored" bug.
        self._fg_task: asyncio.Task | None = None
        # Set by _on_audio when the user barges in, to signal the
        # in-flight foreground turn to stop streaming. Checked at safe
        # points inside _foreground_turn so we can bail without ever
        # calling _apply_side_effects on a turn the user interrupted.
        self._fg_bargein = False
        # Whether the in-flight fg task was dispatched by the auto-speak
        # gate (i.e., narrating a completed background task) rather than
        # by a user utterance. On barge-in, auto-speak turns keep their
        # non-speech side effects (the `delegate` is the conclusion of
        # the user's earlier request, not of the spoken acknowledgement
        # the user interrupted) — without this distinction, the user
        # cuts the assistant off saying "putting up the chart now" and
        # the chart task is silently dropped, leaving them asking
        # "where is the chart?" later.
        self._fg_is_auto_speak = False
        # Wired in start():
        self.client = None
        self.audio: AudioIO | None = None
        self.vision: VisionWorker | None = None
        self.chart_server: ChartServer | None = None
        self._tasks: list[asyncio.Task] = []
        self._shutdown = asyncio.Event()

    # ---------- lifecycle ----------

    async def start(self) -> None:
        self.history = [
            {"role": "system", "content": load_system_prompt()},
        ]

        self.client = build_deepinfra_client()
        self.chart_server = ChartServer()
        await self.chart_server.start()

        if not self.args.no_audio:
            self.audio = AudioIO(audio_config_from_env())
            await self.audio.start(self.events)
        else:
            log.info("audio disabled (--no-audio); type at stdin to drive the orchestrator")

        if not self.args.no_cam:
            self.vision = VisionWorker(VisionConfig(
                webcam_index=int(os.environ.get("CHEAPIM_WEBCAM_INDEX", "0")),
                model_name=os.environ.get("CHEAPIM_YOLO_MODEL", "yolo11n-pose.pt"),
                debug=self.args.cam_debug,
            ))
            await self.vision.start(self.events)
        else:
            # In --no-cam mode we still construct the worker so that
            # `push_event` works for scripted demos and tests. No camera
            # is opened and no YOLO weights are loaded.
            self.vision = VisionWorker(VisionConfig())
            await self.vision.start_disabled(self.events)
            log.info("vision disabled (--no-cam); triggers on vision events stay inert")

        bg_ctx = BackgroundContext(
            client=self.client,
            in_queue=self.bg_in,
            out_queue=self.bg_out,
            push_chart=self.chart_server.push,
        )
        self._tasks = [
            asyncio.create_task(worker_loop(bg_ctx), name="bg-worker"),
            asyncio.create_task(self._completed_drain(), name="completed-drain"),
            asyncio.create_task(self._event_loop(), name="event-loop"),
            asyncio.create_task(self._interjection_gate(), name="interjection-gate"),
            asyncio.create_task(self._auto_speak_gate(), name="auto-speak-gate"),
        ]
        if self.args.no_audio:
            self._tasks.append(asyncio.create_task(self._stdin_loop(), name="stdin-loop"))

        chart_url = f"http://{self.chart_server.host}:{self.chart_server.port}/"
        log.info("orchestrator ready. chart UI: %s", chart_url)
        # The chart window is opened on chart-ready (see _on_task_completed),
        # not at startup. ChartServer caches the most recent spec and
        # replays it on connect, so it doesn't matter that the window
        # opens after the push.

    async def run_until_shutdown(self) -> None:
        await self._shutdown.wait()
        log.info("shutting down")
        # Cancel any in-flight foreground turn first so its TTS doesn't
        # try to keep speaking while we're tearing audio down.
        if self._fg_task is not None and not self._fg_task.done():
            self._fg_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._fg_task
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self.audio is not None:
            await self.audio.stop()
        if self.vision is not None:
            await self.vision.stop()
        if self.chart_server is not None:
            await self.chart_server.stop()
        if self.client is not None:
            await self.client.aclose()
        log.info(
            "final stats: fg_calls=%d bg_tasks=%d triggers=%d "
            "tokens=%d/%d whisper_audio=%.1fs est_cost=$%.4f",
            self.stats.foreground_calls,
            self.stats.background_tasks,
            self.stats.triggers_fired,
            self.stats.input_tokens + self.stats.output_tokens,
            self.token_cap,
            self.stats.whisper_audio_seconds,
            self.stats.estimated_cost_usd(),
        )

    def request_shutdown(self) -> None:
        self._shutdown.set()

    # ---------- event loop ----------

    async def _event_loop(self) -> None:
        while True:
            source, name, payload = await self.events.get()
            try:
                if source == "audio":
                    await self._on_audio(name, payload)
                elif source == "vision":
                    await self._on_vision(name, payload)
                elif source == "task_completed":
                    await self._on_task_completed(payload)
                else:
                    log.warning("unknown event source: %r", source)
            except Exception:  # noqa: BLE001
                log.exception("event loop: handler failed for %s/%s", source, name)

    async def _on_audio(self, name: str, payload: Any) -> None:
        if name == "user_started_speaking":
            self.user_speaking = True
            # Translate-mode behavior: the user is speaking a foreign
            # language and the assistant is speaking the English
            # translation OVER them (interpreter-style overlap is the
            # whole point of the mode). Don't cancel TTS and don't
            # abort the in-flight foreground turn — actually, there
            # ISN'T an in-flight foreground turn in translate mode,
            # because translation chunks go straight to TTS without
            # touching the foreground LLM. Just record the speaking
            # flag (used by gated_speak / interjections, which we also
            # leave inert during translate).
            if self.mode.name == "translate":
                return
            # AEC convergence gate. WebRTC AEC3's adaptive filter needs
            # ~0.5-2s of reference audio before it can cancel echo
            # accurately; during that window speaker bleed reliably
            # trips VAD. If TTS is currently playing AND we're inside
            # the convergence window, assume this is self-echo rather
            # than a real barge-in and silently drop the event. The
            # user can't realistically interrupt the first second of
            # a reply anyway (the reply just started), so the UX cost
            # is zero. After the window elapses, AEC has converged
            # and barge-in works normally.
            if self.audio is not None and self.audio.is_speaking:
                elapsed_ms = self.audio.tts_elapsed_seconds() * 1000.0
                conv_ms = getattr(
                    self.audio.cfg, "aec_convergence_ms", 0
                )
                if 0 < elapsed_ms < conv_ms:
                    log.info(
                        "barge-in suppressed: TTS only %.0fms in, "
                        "AEC still converging (threshold %dms)",
                        elapsed_ms, conv_ms,
                    )
                    # Don't flag bargein, don't cancel TTS, don't
                    # mark history truncated. As far as the
                    # foreground turn is concerned, nothing happened.
                    return
            # Signal the in-flight foreground turn (if any) to stop
            # streaming and skip side effects. We do this whether or
            # not TTS is currently playing -- the user may be barging in
            # between two sentences (audio.is_speaking briefly False),
            # and we still want to abort the rest of the turn.
            if self._fg_task is not None and not self._fg_task.done():
                self._fg_bargein = True
                log.info("barge-in: flagging in-flight foreground turn to abort")
            if self.audio is not None and self.audio.is_speaking:
                log.info("barge-in: cancelling TTS")
                self.audio.cancel_speaking()
                # Truncate the last assistant turn in history so future
                # context reflects what was actually heard, not what was
                # planned. We don't know exactly how much got played, so
                # we mark it. The spec calls this an approximation.
                self._mark_last_assistant_truncated()
        elif name == "partial_transcript":
            # Useful for logging; foreground only runs on finals.
            log.debug("partial: %s", payload)
        elif name == "user_finished_speaking":
            self.user_speaking = False
            await self._handle_user_final(payload)
        elif name == "translation_chunk":
            await self._on_translation_chunk(payload)

    async def _on_vision(self, name: str, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        if name == "person_count_changed":
            # Fire on any arrival (delta > 0). Departures (delta < 0)
            # don't get a trigger — there's no useful thing to say when
            # someone leaves the frame. The vision worker handles the
            # debouncing; we just gate on direction here.
            if payload.get("delta", 0) <= 0:
                return
            await self._match_and_fire(event_kind="new_person_in_frame", now=now)
        elif name == "pose_state_changed":
            if payload.get("state") == "slouching":
                await self._match_and_fire(event_kind="slouch_sustained", now=now)

    async def _on_task_completed(self, task: BackgroundTask) -> None:
        # Drop from in-flight tracking; whatever the outcome, it's done.
        self.inflight_tasks.pop(task.task_id, None)

        note = background.render_completed_as_system_note(task)
        self.pending_notes.append(note)
        log.info("task complete: %s (%s)", task.task_id, task.type)
        self.stats.background_tasks += 1
        self.stats.input_tokens += task.input_tokens
        self.stats.output_tokens += task.output_tokens

        # Decide whether the foreground should speak in response to this
        # completion. Charts are visual — the chart IS the speech. Search
        # results need to be narrated.
        if task.error:
            # On failure, let the foreground apologize/explain on the next
            # natural turn. Don't barge in with an error.
            return
        if task.type == "search":
            self.pending_auto_speak.append(task)
            # Stash this for the chart-followup case. A chart delegated
            # on the next turn will pick up these snippets and source
            # domains via _delegate. We replace any prior stash — only
            # the most recent search counts.
            self.last_search_task = task
        elif task.type == "chart":
            # Pop a new browser *window* (not a tab) so the chart gets its
            # own surface. `new=1` requests a new window; `new=2` would
            # have asked for a tab. Most desktop browsers honor this.
            # The spec was already pushed by the background worker, and
            # ChartServer caches it for replay, so the order here is
            # safe: the window can open before OR after the push.
            if not self.args.no_audio and not os.environ.get("CHEAPIM_NO_BROWSER"):
                chart_url = f"http://{self.chart_server.host}:{self.chart_server.port}/"
                try:
                    webbrowser.open(chart_url, new=1)
                except Exception:  # noqa: BLE001
                    log.debug("failed to open chart window", exc_info=True)

    # ---------- foreground ----------

    async def _handle_user_final(self, transcript: str) -> None:
        """Route a final English transcript to the foreground.

        In normal mode this is called from `_on_audio` on Kroko finals.
        In translate mode it's called from `_on_translation_chunk` after
        an end-of-turn English chunk has flipped us back to normal — the
        "exit phrase" is the user's first English utterance and we treat
        it as a real user turn (the model decides how to reply).

        Translation chunks themselves never come here; they go straight
        to TTS via `_on_translation_chunk`. This function only sees
        English text destined for the LLM.
        """
        log.info("user: %s", transcript)
        # The user is taking a turn naturally; whatever was queued for
        # auto-speak will be consumed by this turn's system note
        # injection. Don't also fire a synthetic turn afterward.
        self._drain_auto_speak_after_user_turn()

        # If a previous foreground turn is still in flight (e.g. user
        # barged in and is now speaking the follow-up), cancel it. The
        # barge-in flag was already set in _on_audio; this cancel is the
        # belt to that suspenders -- it covers the case where the prior
        # turn was past its stream loop but blocked on a slow call.
        # Without this, the prior turn's _apply_side_effects could still
        # fire and (for example) delegate a second chart task.
        if self._fg_task is not None and not self._fg_task.done():
            # Make sure TTS is stopped too; otherwise the synth thread
            # could keep playing audio while the fg task tears down
            # (asyncio cancellation doesn't reach into worker threads).
            if self.audio is not None and self.audio.is_speaking:
                self.audio.cancel_speaking()
            log.info("cancelling stale foreground task before starting new turn")
            self._fg_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._fg_task

        # Dispatch the foreground turn as a *detached* task. The event
        # loop must remain free to process audio events (barge-in!)
        # while the turn is streaming and speaking. If we awaited here,
        # _on_audio would be parked until TTS finished and barge-in
        # would be undetectable.
        self._fg_bargein = False
        self._fg_is_auto_speak = False
        self._fg_task = asyncio.create_task(
            self._foreground_turn(transcript, is_auto_speak=False),
            name="foreground-turn",
        )

    async def _on_translation_chunk(self, payload: dict[str, Any]) -> None:
        """Handle one translation_chunk event from the audio path.

        Each event is a real translation result from Whisper. The
        `is_end_of_turn` flag tells us whether the audio layer saw a
        full vad_silence_ms gap of silence after this chunk's audio
        ended — even if the chunk itself was dispatched mid-phrase, the
        audio layer can retroactively promote the most recent chunk
        to eot=True before its Whisper result is emitted. That removes
        the previous "synthetic EOT marker + re-evaluate the cached
        last chunk" round-trip and the ~1400ms wait it imposed.

        Outcomes:

        1. Detected English on an end-of-turn boundary: this is the exit
           signal. Flip mode back to normal and route the English text
           to the foreground as a user turn. The model decides how to
           reply ("you're welcome", "okay", "what next?", etc.).

        2. Detected English mid-utterance (phrase-pause chunk, not
           end-of-turn): user dropped an English word into otherwise
           foreign speech, or it's a short ambiguous chunk. Speak the
           English text (it's already English; passing it through Piper
           is the right interpreter behavior) and stay in translate
           mode. Exit waits for the long pause.

        3. Detected non-English: this is the normal translation case.
           Whisper has translated to English; speak it and stay in mode.

        Even when we exit, we DO NOT speak the exit phrase ourselves
        (it's already in English and would be spoken twice). The
        foreground will speak whatever response it generates.
        """
        text: str = payload["text"]
        detected: str = payload.get("detected_language") or ""
        is_eot: bool = bool(payload.get("is_end_of_turn"))
        audio_seconds: float = float(payload.get("audio_seconds") or 0.0)

        self.stats.whisper_audio_seconds += audio_seconds

        log.info(
            "translation_chunk: lang=%s eot=%s audio=%.2fs text=%r",
            detected, is_eot, audio_seconds, text,
        )

        if detected == "en" and is_eot:
            log.info("translate mode: end-of-turn English detected, exiting to normal")
            self._set_translate_off()
            # Route the English text to the foreground as a normal user
            # turn. The exit phrase becomes the next user message;
            # whatever the model says back is the natural reply.
            await self._handle_user_final(text)
            return

        # Stay in translate mode and speak the chunk. Both cases above
        # (mid-utterance English, or normal non-English translation)
        # land here. We speak via the existing Piper path; the mic
        # stays open (translate mode disables barge-in in _on_audio).
        if self.audio is not None:
            await self.audio.speak(text)
        else:
            print(f"[tts] {text}")

    def _set_translate_off(self) -> None:
        """Internal: flip mode back to normal AND tell audio to stop
        buffering for Whisper. Used both by the explicit exit path
        (_on_translation_chunk) and by a model-driven set_mode back
        to normal.

        Queues a system note so the model sees, on the next foreground
        turn, that translate mode has ended. Without this, from the
        model's perspective the last thing it did was emit `set_mode:
        translate` (e.g., "Sure, go ahead.") — any subsequent user turn
        looks like it's happening inside translate mode, leading the
        model to refuse with "you're already in translate mode" when
        the user asks to translate again.
        """
        was_translate = self.mode.name == "translate"
        self.mode.name = "normal"
        self.mode.params = {}
        if self.audio is not None:
            self.audio.set_translate_mode(False)
        if was_translate:
            self.pending_notes.append(
                "TRANSLATE MODE: ended. Mode is now normal. The user "
                "spoke English which triggered the exit; their message "
                "follows as the next user turn — respond to it naturally."
            )

    async def _foreground_turn(
        self, user_text: str, *, is_auto_speak: bool = False
    ) -> None:
        """Run one foreground turn.

        `is_auto_speak` distinguishes turns dispatched by the auto-speak
        gate (narrating a completed background task) from real user
        turns. The distinction matters for barge-in: see the barge-in
        path below for why auto-speak turns keep their non-speech side
        effects when the user interrupts.
        """
        if self._over_budget():
            log.warning(
                "token cap reached (%d / %d); foreground turn proceeding "
                "anyway, costs no longer guarded",
                self.stats.input_tokens + self.stats.output_tokens,
                self.token_cap,
            )

        # Inject pending system notes (background results, triggers summary)
        # into history just before the user turn.
        for note in self.pending_notes:
            self.history.append(build_system_note(note))
        self.pending_notes.clear()
        self.history.append(build_system_note(self._triggers_summary()))
        self.history.append(build_user_turn(user_text))

        self.history = trim_history(self.history, max_turns=20)
        self.stats.foreground_calls += 1

        speak_buffer = ""
        spoken_so_far = ""
        final: foreground.FinalTurn | None = None
        bargedin = False  # set when the user interrupted; stop iterating + flushing
        assert self.client is not None
        try:
            async for chunk in stream_turn(self.client, self.history):
                # The orchestrator's _on_audio handler sets _fg_bargein
                # when the user starts speaking. Honoring it here -- not
                # just info.cancelled below -- means we also abort when
                # the user barges in *between* two sentences (TTS briefly
                # idle, audio.cancel_speaking() a no-op, info.cancelled
                # stays False). Without this check, the next sentence
                # would start speaking right on top of the user.
                if self._fg_bargein:
                    bargedin = True
                if bargedin:
                    # User barge-in cancelled a sentence; abandon the rest
                    # of the stream. Letting it continue would (a) keep
                    # speaking over the user as more SayDeltas arrive and
                    # (b) waste DeepInfra tokens we're not going to use.
                    # Breaking the async-for closes the response generator
                    # cleanly. We deliberately *don't* keep the FinalTurn
                    # here -- if barge-in happened on a user-initiated
                    # turn we will NOT apply side effects (the model's
                    # delegate was generated from a now-interrupted
                    # utterance). On auto-speak turns we still want the
                    # side effects (see below), but those are recovered
                    # from `final` only if the stream had time to land
                    # it; in practice barge-in usually arrives mid-stream
                    # so `final` stays None and we accept the loss for
                    # that case.
                    break
                if isinstance(chunk, foreground.SayDelta):
                    speak_buffer += chunk.text
                    # Speak in roughly-sentence-sized pieces so TTS starts
                    # before the model has finished emitting side effects.
                    to_speak, speak_buffer = _split_at_sentence(speak_buffer)
                    if to_speak and self.audio is not None:
                        await self.audio.speak(to_speak)
                        # If the user interrupted, speak() returns early
                        # and audio.last_speech_info.cancelled is True.
                        # Record only the portion the user actually heard
                        # (the truncation in history is done separately by
                        # _mark_last_assistant_truncated when VAD fires).
                        info = self.audio.last_speech_info
                        if (info is not None and info.cancelled) or self._fg_bargein:
                            bargedin = True
                            log.info("foreground: barge-in detected, abandoning rest of turn")
                            # Best-effort: only count the words proportional
                            # to how much actually played. For history
                            # truncation this matters less because
                            # _mark_last_assistant_truncated re-derives it,
                            # but spoken_so_far is what we'd otherwise stamp
                            # into the assistant message if no truncation
                            # ran (e.g. the cancel path didn't fire in time).
                            if info is not None:
                                kept = _truncate_to_played(to_speak, info)
                                spoken_so_far += kept
                            else:
                                spoken_so_far += to_speak
                        else:
                            spoken_so_far += to_speak
                    elif to_speak:
                        print(f"[tts] {to_speak}")
                        spoken_so_far += to_speak
                elif isinstance(chunk, foreground.FinalTurn):
                    final = chunk
        except asyncio.CancelledError:
            # _handle_user_final cancels a stale fg task when a new user
            # turn arrives. That's normal -- don't propagate, just record
            # what was spoken so far so history reflects reality, then
            # exit without applying side effects.
            log.info("foreground turn cancelled mid-stream")
            bargedin = True

        # Flush whatever say-text didn't reach a sentence boundary —
        # unless the user just interrupted us; in that case the buffer
        # is content the user never heard and shouldn't be spoken now.
        if not bargedin and speak_buffer.strip():
            if self.audio is not None:
                await self.audio.speak(speak_buffer)
            else:
                print(f"[tts] {speak_buffer}")
            spoken_so_far += speak_buffer

        # Barge-in path. We always record what the user actually heard in
        # history (so the next turn isn't lying about what happened). The
        # question is what to do with side effects (`delegate`,
        # `register_trigger`, `clear_triggers`, `set_mode`).
        #
        # User-initiated turn: drop side effects. The user spoke,
        # triggered a response, then cut us off mid-reply — they may
        # have changed their mind, and re-issuing a chart or trigger
        # they no longer want is worse than missing it.
        #
        # Auto-speak turn: KEEP non-speech side effects (when `final`
        # arrived). The `delegate` here is the orchestrator's natural
        # follow-through on the user's earlier explicit request (e.g.
        # "chart this" -> search delegated -> result lands -> auto-speak
        # turn delegates the chart). The user only interrupted the
        # spoken acknowledgement ("putting up the chart now"), not the
        # original intent. Dropping the delegate on barge-in here
        # silently swallowed the chart and led to "where is the chart?"
        # / hallucinated-chart bugs.
        if bargedin:
            if spoken_so_far.strip():
                self.history.append(
                    build_assistant_turn(
                        json.dumps({"say": spoken_so_far, "_truncated": True},
                                   ensure_ascii=False)
                    )
                )
            if is_auto_speak and final is not None:
                # Apply only the non-speech side effects. `say` was
                # already partially spoken and recorded above; we don't
                # touch it here.
                log.info(
                    "auto-speak barge-in: applying non-speech side effects "
                    "from completed payload (delegate=%s, trigger=%s, "
                    "clear=%s, set_mode=%s)",
                    bool(final.payload.get("delegate")),
                    bool(final.payload.get("register_trigger")),
                    bool(final.payload.get("clear_triggers")),
                    bool(final.payload.get("set_mode")),
                )
                self._apply_side_effects(final.payload, include_say=False)
            elif is_auto_speak:
                log.info(
                    "auto-speak barge-in: no final payload arrived before "
                    "interruption; side effects dropped"
                )
            return

        if final is None:
            log.error("foreground stream ended without a final payload")
            return

        # Update history with the assistant turn. We echo back the raw JSON
        # the model emitted; if the user interrupted mid-utterance, we
        # truncate the assistant's `say` to what was actually spoken (the
        # spec's approximation of "graceful cut-off").
        payload = final.payload
        if self.user_speaking and spoken_so_far and payload.get("say"):
            payload = {**payload, "say": spoken_so_far}
        self.history.append(build_assistant_turn(json.dumps(payload, ensure_ascii=False)))

        if final.input_tokens:
            self.stats.input_tokens += final.input_tokens
        if final.output_tokens:
            self.stats.output_tokens += final.output_tokens

        # Apply side effects in order.
        self._apply_side_effects(payload)

    def _apply_side_effects(
        self, payload: dict[str, Any], *, include_say: bool = True
    ) -> None:
        """Apply the structured side effects from a model payload.

        `include_say` is True on the normal path; the speech is already
        streamed and only the side effects remain. On the auto-speak
        barge-in path we call this with include_say=False, but since
        this function doesn't touch `say` anyway the flag is reserved
        for future use (e.g., if we ever attach speech-only effects).
        Kept explicit so callers self-document their intent.
        """
        _ = include_say  # reserved
        # Order matters: clear before register so a user "say X instead
        # of Y" with overlapping ids leaves a clean table.
        if ct := payload.get("clear_triggers"):
            self._clear_triggers(ct)
        if rt := payload.get("register_trigger"):
            self._register_trigger(rt)
        if sm := payload.get("set_mode"):
            self._set_mode(sm)
        if dg := payload.get("delegate"):
            asyncio.create_task(self._delegate(dg))

    def _register_trigger(self, rt: dict[str, Any]) -> None:
        try:
            t = Trigger(
                id=uuid.uuid4().hex[:8],
                type=str(rt.get("type", "visual_watcher")),
                event=str(rt["event"]),
                say=str(rt["say"]),
                cooldown_seconds=float(rt.get("cooldown_seconds", 5)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("register_trigger malformed: %s (%s)", rt, exc)
            return
        self.triggers.append(t)
        log.info("trigger registered: id=%s event=%s say=%r", t.id, t.event, t.say)
        self._log_triggers_table()

    def _set_mode(self, sm: dict[str, Any]) -> None:
        name = sm.get("mode", "normal")
        if name not in ("normal", "translate"):
            log.warning("set_mode: unknown mode %r", name)
            return
        prev = self.mode.name
        self.mode.name = name  # type: ignore[assignment]
        self.mode.params = sm.get("params") or {}
        log.info("mode -> %s %s (was %s)", self.mode.name, self.mode.params, prev)
        # Drive the audio path's translate buffer on/off. Idempotent
        # inside AudioIO, so re-asserting the same state on a no-op
        # mode change is fine.
        if self.audio is not None:
            self.audio.set_translate_mode(name == "translate")

    async def _delegate(self, dg: dict[str, Any]) -> None:
        task_type = dg.get("task")
        if task_type not in ("search", "chart"):
            log.warning("delegate: unknown task %r", task_type)
            return
        task = new_task(task_type, str(dg.get("context", "")))

        if task_type == "chart" and self.last_search_task is not None:
            # Wire the most recent search into this chart so it has real
            # numbers to plot and real domains for the subtitle. We pass
            # the snippets verbatim — the chart task's prompt tells the
            # envelope model to prefer them over its own recollection.
            # Consume-on-use: clear the stash now so a future unrelated
            # chart on a different topic doesn't pick up these sources.
            src = self.last_search_task
            task.linked_search_text = src.result_text
            task.linked_search_domains = list(src.source_domains)
            log.info(
                "chart task %s linked to search %s (%d chars, %d source(s))",
                task.task_id, src.task_id,
                len(src.result_text or ""), len(src.source_domains),
            )
            self.last_search_task = None
        elif task_type == "search":
            # A new search supersedes any previously-stashed one. Without
            # this, a sequence like (search A) -> (cancelled chart) ->
            # (search B) -> (chart) would attach A's sources to the
            # chart instead of B's.
            self.last_search_task = None

        # Track the in-flight task so the next foreground turn can see
        # it in the triggers/mode summary. Dropped in _on_task_completed.
        self.inflight_tasks[task.task_id] = task

        await self.bg_in.put(task)
        log.info("delegated %s task %s: %r", task_type, task.task_id, task.context[:80])

    def _clear_triggers(self, ids: list[str]) -> None:
        before = len(self.triggers)
        keep = [t for t in self.triggers if t.id not in ids]
        self.triggers = keep
        log.info("clear_triggers: %d -> %d", before, len(keep))
        self._log_triggers_table()

    # ---------- visual triggers ----------

    async def _match_and_fire(self, *, event_kind: str, now: float) -> None:
        for t in self.triggers:
            if t.event != event_kind:
                continue
            if t.in_cooldown(now):
                log.debug("trigger %s in cooldown, skipping", t.id)
                continue
            t.last_fired_at = now
            t.fire_count += 1
            self.stats.triggers_fired += 1
            log.info("trigger fired: id=%s event=%s -> %r (count=%d)",
                     t.id, t.event, t.say, t.fire_count)
            # Record what we're about to say into history, so the model
            # sees it on the next user turn. Without this, the user
            # hears "you're slouching", replies "sorry", and the model
            # — having no record of the trigger phrase — interprets
            # "sorry" out of context (often re-confirming the watcher
            # it already set up). Appending before _gated_speak (rather
            # than after) ensures a fast barge-in still finds the
            # message in history; truncation on cancel is handled by
            # _mark_last_assistant_truncated the same way it is for
            # foreground turns.
            self.history.append(build_assistant_turn(
                json.dumps({"say": t.say}, ensure_ascii=False)
            ))
            await self._gated_speak(t.say, max_wait=1.5, source=f"trigger:{t.id}")

    async def _gated_speak(self, phrase: str, *, max_wait: float, source: str) -> None:
        """If the user is currently speaking, queue the phrase for the next
        pause (max_wait seconds). After max_wait, fire anyway."""
        if not self.user_speaking:
            await self._speak(phrase)
            return
        deadline = time.monotonic() + max_wait
        self.pending_interjections.append(
            PendingInterjection(phrase=phrase, deadline=deadline, source=source)
        )
        log.info("interjection queued: %r (deadline in %.1fs)", phrase, max_wait)

    async def _speak(self, text: str) -> None:
        if self.audio is not None:
            await self.audio.speak(text)
        else:
            print(f"[tts] {text}")

    async def _interjection_gate(self) -> None:
        """Every 100 ms, fire any queued interjections whose conditions
        are met: either the user has gone silent, or the deadline passed."""
        while True:
            await asyncio.sleep(0.1)
            if not self.pending_interjections:
                continue
            now = time.monotonic()
            fire: list[PendingInterjection] = []
            keep: list[PendingInterjection] = []
            for p in self.pending_interjections:
                if not self.user_speaking or now >= p.deadline:
                    fire.append(p)
                else:
                    keep.append(p)
            self.pending_interjections = keep
            for p in fire:
                log.info("firing queued interjection from %s: %r", p.source, p.phrase)
                await self._speak(p.phrase)

    async def _auto_speak_gate(self) -> None:
        """Drain `pending_auto_speak`: when a background task is waiting
        to be narrated, the user is not currently speaking, and the
        assistant is not currently speaking, kick off a foreground turn
        whose user prompt is a short synthetic "tell me what you found"
        message. The existing `_foreground_turn` machinery picks up the
        pending system note (the actual search result text) the same way
        it would on a natural user turn.

        Why this is a gate and not an immediate dispatch from
        `_on_task_completed`: the user may be mid-utterance when the
        background task finishes, and we don't want to talk over them.
        If the user finishes a real turn first, the system note gets
        consumed there and `pending_auto_speak` is drained by
        `_drain_auto_speak_after_user_turn` without us firing a
        synthetic turn at all.
        """
        while True:
            await asyncio.sleep(0.1)
            if not self.pending_auto_speak:
                continue
            if self.user_speaking:
                continue
            if self.audio is not None and self.audio.is_speaking:
                continue
            # Don't fire while a prior foreground turn is still wrapping
            # up; that turn may still want to apply its side effects.
            if self._fg_task is not None and not self._fg_task.done():
                continue
            # A small grace period so we don't talk over the start of a
            # user utterance that VAD just hasn't registered yet.
            await asyncio.sleep(self.auto_speak_grace_s)
            if self.user_speaking:
                continue
            # Pop one; if more are pending they'll be handled on
            # subsequent loop iterations. Each gets its own synthetic
            # turn rather than being batched — keeps prompts simple.
            task = self.pending_auto_speak.pop(0)
            log.info("auto-speak: narrating completed %s task %s", task.type, task.task_id)
            await self._auto_speak_from_task(task)

    async def _auto_speak_from_task(self, task: BackgroundTask) -> None:
        """Synthesize a user-side prompt that nudges the foreground to
        narrate the most recent pending system note. The note itself is
        already in `pending_notes` (added by `_on_task_completed`); the
        foreground turn machinery will inject it before the user turn,
        which is exactly what happens on a natural follow-up.

        Dispatched via _fg_task so barge-in during the narration works
        the same way it does for user-initiated turns.
        """
        if task.type == "search":
            prompt = "Go ahead and tell me what you found from the search."
        else:
            prompt = "Go ahead and tell me what you found."
        self._fg_bargein = False
        self._fg_is_auto_speak = True
        self._fg_task = asyncio.create_task(
            self._foreground_turn(prompt, is_auto_speak=True),
            name="foreground-turn-auto-speak",
        )

    def _drain_auto_speak_after_user_turn(self) -> None:
        """If the user spoke first, they implicitly consumed the pending
        results — the foreground turn will see the system note and
        respond. Clear the auto-speak queue so we don't *also* fire a
        synthetic turn right after.
        """
        if self.pending_auto_speak:
            log.debug(
                "user spoke first; clearing %d pending auto-speak entries",
                len(self.pending_auto_speak),
            )
            self.pending_auto_speak.clear()

    # ---------- background-result bridge ----------

    async def _completed_drain(self) -> None:
        """Move BackgroundTask results from bg_out into the main event
        queue so the event loop processes them with the rest."""
        while True:
            task = await self.bg_out.get()
            await self.events.put(("task_completed", task.type, task))


    # ---------- helpers ----------

    def _triggers_summary(self) -> str:
        """Render the triggers table + mode + in-flight tasks as a single
        system note injected before every foreground turn. The in-flight
        section lets the model answer "where is the chart?" honestly:
        if a chart task is still listed, it's still rendering; if it
        was never delegated, it's absent here too.
        """
        parts: list[str] = []
        if self.triggers:
            rows = [
                f"{t.id}: on {t.event}, say {t.say!r} "
                f"(cd={t.cooldown_seconds}s, fired={t.fire_count}x)"
                for t in self.triggers
            ]
            parts.append("TRIGGERS TABLE: " + "; ".join(rows))
        else:
            parts.append("TRIGGERS TABLE: (empty)")
        parts.append(f"MODE: {self.mode.name} {self.mode.params or ''}".strip())
        if self.inflight_tasks:
            rows = [
                f"{t.task_id}: {t.type} ({t.context[:60]})"
                for t in self.inflight_tasks.values()
            ]
            parts.append("IN-FLIGHT TASKS: " + "; ".join(rows))
        else:
            parts.append("IN-FLIGHT TASKS: (none)")
        return "; ".join(parts)

    def _log_triggers_table(self) -> None:
        if not self.triggers:
            log.info("triggers table: (empty)")
            return
        log.info("triggers table:")
        for t in self.triggers:
            log.info("  %s  event=%s  say=%r  cd=%ss  last=%s",
                     t.id, t.event, t.say, t.cooldown_seconds, t.last_fired_at)

    def _mark_last_assistant_truncated(self) -> None:
        """Called when barge-in cancels TTS. Replace the most recent
        assistant turn's `say` field with a proportional prefix:

            words_kept = round(total_words * played_seconds / est_total_seconds)

        where est_total_seconds is a coarse estimate from text length
        at ~15 chars/sec (a typical Piper rate). Result gets an
        ellipsis to signal the cutoff to the LLM next turn.

        We need the most recent assistant message to be JSON-shaped
        (that's how _foreground_turn appends them), so we mutate the
        `say` field inside the JSON rather than the message envelope.
        Falls back to a simple rstrip if anything looks unexpected.
        """
        if self.audio is None:
            return
        info = self.audio.last_speech_info
        if info is None or not info.cancelled:
            # No barge-in to account for (or already accounted for).
            return

        # Walk backwards for the last assistant message.
        for msg in reversed(self.history):
            if msg.get("role") != "assistant":
                continue
            raw = msg.get("content", "")
            try:
                obj = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                # Older code path stored raw say text. Fall back to a
                # word-proportional truncation on the raw string.
                obj = None

            if isinstance(obj, dict) and isinstance(obj.get("say"), str):
                full = obj["say"]
                truncated = _truncate_to_played(full, info)
                if truncated != full:
                    obj["say"] = truncated
                    obj["_truncated"] = True
                    msg["content"] = json.dumps(obj, ensure_ascii=False)
                    log.info(
                        "history truncated: kept %d/%d words "
                        "(played %.2fs of est ~%.2fs)",
                        len(truncated.split()) - (1 if truncated.endswith("…") else 0),
                        len(full.split()),
                        info.played_seconds,
                        max(0.001, len(full) / 15.0),
                    )
            elif isinstance(raw, str):
                truncated = _truncate_to_played(raw, info)
                if truncated != raw:
                    msg["content"] = truncated
                    msg["_truncated"] = True
            return

    def _over_budget(self) -> bool:
        return (self.stats.input_tokens + self.stats.output_tokens) >= self.token_cap

    async def _stdin_loop(self) -> None:
        """Used only in --no-audio mode for development. Read lines from
        stdin and inject as user-finished-speaking events."""
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, _safe_input, "you> ")
            if line is None:
                self.request_shutdown()
                return
            line = line.strip()
            if not line:
                continue
            await self.events.put(("audio", "user_finished_speaking", line))


# ---------- text helpers ----------


# Coarse estimate of Piper's playback rate. Used only to compute "how
# much of the planned utterance had actually played at cancel time"
# when we don't have the synthesized total. Slightly conservative —
# slower estimate means we cap word_kept higher, which is the less
# misleading direction for the LLM ("you almost finished" vs "you
# barely started").
_PIPER_CHARS_PER_SECOND = 15.0


def _truncate_to_played(text: str, info: Any) -> str:
    """Return a prefix of `text` proportional to how much audio actually
    played, plus an ellipsis. `info` is an audio.SpeechInfo.

    Formula: ratio = played_seconds / estimated_total_seconds, where
    estimated_total_seconds is len(text) / _PIPER_CHARS_PER_SECOND.
    words_kept = round(total_words * ratio), clamped to [0, total_words].
    """
    words = text.split()
    if not words:
        return text
    est_total = max(0.001, len(text) / _PIPER_CHARS_PER_SECOND)
    ratio = info.played_seconds / est_total
    if ratio >= 1.0:
        # Played as long as we'd expect the whole thing to take —
        # probably finished, just don't truncate.
        return text
    if ratio <= 0.0:
        return "…"
    kept = max(1, min(len(words), round(len(words) * ratio)))
    if kept >= len(words):
        return text
    return " ".join(words[:kept]) + "…"


def _split_at_sentence(buf: str) -> tuple[str, str]:
    """Split `buf` at the last sentence boundary it contains, returning
    (ready_to_speak, leftover). If no boundary, returns ('', buf)."""
    if not buf:
        return "", buf
    boundary_indices = [i for i, ch in enumerate(buf) if ch in ".!?…"]
    if not boundary_indices:
        return "", buf
    cut = boundary_indices[-1] + 1
    return buf[:cut], buf[cut:]


def _safe_input(prompt: str) -> str | None:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        return None


# ---------- entry point ----------


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="cheap-im")
    parser.add_argument(
        "--no-audio", action="store_true",
        help="disable mic/TTS; read user turns from stdin and print TTS to stdout. "
             "Useful for testing background tasks and the chart pipeline without hardware.",
    )
    parser.add_argument(
        "--no-cam", action="store_true",
        help="disable the vision worker entirely. The webcam is not opened, "
             "YOLO is not loaded, and no vision events fire automatically. "
             "Triggers registered against vision events stay in the table but "
             "are inert; push_event remains available for scripted demos.",
    )
    parser.add_argument(
        "--cam-debug", action="store_true",
        help="open an OpenCV window showing the live webcam feed with YOLO "
             "bounding boxes, keypoints, primary-person highlight, slouch "
             "angle, and event-debounce streaks. Press 'q' in the window to "
             "close it (the orchestrator keeps running headlessly). "
             "Incompatible with --no-cam.",
    )
    parser.add_argument("--log-level", default="INFO", help="DEBUG|INFO|WARNING|ERROR")
    args = parser.parse_args()
    if args.cam_debug and args.no_cam:
        parser.error("--cam-debug requires the camera; cannot be used with --no-cam")
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    asyncio.run(_run(args))


async def _run(args: argparse.Namespace) -> None:
    orch = Orchestrator(args)
    await orch.start()
    try:
        await orch.run_until_shutdown()
    except KeyboardInterrupt:
        orch.request_shutdown()


if __name__ == "__main__":
    main()