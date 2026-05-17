# Translate mode

Live translation from any language to English. The user speaks (e.g.)
French; the assistant speaks English in chunks, over the user, in
roughly-phrase-sized pieces. The mode exits when the user speaks
English and then pauses for at least `vad_silence_ms` (1400ms default).

## Audio path

In normal mode: mic → Silero VAD → Kroko (sherpa-onnx) ASR →
foreground LLM → Piper TTS.

In translate mode: mic → Silero VAD → chunk buffer → Whisper-on-DeepInfra
(`task=translate`) → Piper TTS. The foreground LLM is bypassed.

Chunks are cut on VAD-detected silence:

- **Phrase pause** (`translate_phrase_pause_ms`, default 400ms): cut and
  send to Whisper as a mid-utterance chunk. Translation streams out
  phrase-by-phrase as the user keeps talking.
- **End-of-turn pause** (`vad_silence_ms`, default 1400ms): cut and
  send as an end-of-turn chunk. This is the only pause-class that can
  trigger the English exit signal.

Chunks shorter than `translate_min_chunk_ms` (default 800ms) get rolled
into the next chunk. Whisper's language ID on sub-second audio is
unreliable; this floor prevents spurious "en" detections from short
emphatic words mid-foreign-speech.

## Exit logic

Whisper returns `{text, language}`. Exit requires both:

1. `language == "en"`
2. The chunk was an end-of-turn cut (long pause followed it)

When both fire:

1. Mode flips back to normal (`audio.set_translate_mode(False)`).
2. The English text is routed to the foreground as a normal user turn.
3. The model responds however it wants. "Thank you" → "You're welcome,
   what can I help you with?" / "we're done" → "Okay, anytime."

The exit text is **not** spoken by Piper as a translation; only the
model's reply is spoken.

## Barge-in

Disabled in translate mode. The mic stays open through TTS (it already
does in normal mode), but `user_started_speaking` does not cancel TTS
and does not abort any foreground turn (there isn't one anyway).
Translation chunks queue and play sequentially via the existing speak
path; if a new chunk arrives during a prior chunk's playback, it waits
in the asyncio event queue.

## Echo guard

The mic captures both the user's foreign speech AND the assistant's
English TTS bleeding back through speakers. Whisper may classify some
of that bleed as English. We protect against false exits with the
existing token-overlap check: if the Whisper result is English AND its
tokens substantially match a recent assistant utterance, the chunk is
dropped (no event emitted).

Use headphones for a clean demo. AEC is out of scope.

## Cost

Whisper-large-v3-turbo on DeepInfra: $0.0002/min of audio. The
orchestrator tracks `whisper_audio_seconds` in `Stats` and adds it to
`estimated_cost_usd()`. A 10-minute translation session costs ~$0.002,
two orders of magnitude below the foreground LLM spend per turn.

The token cap (`CHEAPIM_TOKEN_CAP`) does not gate Whisper audio; it
remains a token-only check.

## Mode entry

The foreground model emits `{"set_mode": {"mode": "translate"}}` when
the user asks to translate. There is no automatic / language-detection-based
entry — too easy for an aside in a foreign language to flip the mode
when the user didn't ask.

### Prompt changes needed in `prompts/foreground.txt`

If the prompt previously documented translate mode with `from`/`to`
params, simplify it to:

- Mode params are empty: `{"set_mode": {"mode": "translate"}}` is enough.
- Destination is always English.
- Exit happens automatically when the user speaks English; the prompt
  shouldn't mention an explicit exit phrase (the system handles it).

A typical user instruction → model response:

```
User: Translate from French for me.

{"say": "Sure, go ahead.", "set_mode": {"mode": "translate"}}
```

When the user is done and says (in English) "okay we're done" or
similar, the system flips mode back to normal and the model sees that
English text as a regular user turn — no special handling needed.

## Mode exit (model-driven)

If for some reason the model wants to exit translate mode itself, it
can emit `{"set_mode": {"mode": "normal"}}`. This is rarely needed
since the audio-level exit handles the common case.

## Operational gotchas

- DeepInfra cold starts can spike Whisper latency to ~5s for the first
  chunk. Subsequent chunks usually return in <1s. The httpx timeout is
  set to 15s read to accommodate cold starts.
- If `DEEPINFRA_API_KEY` is unset, `AudioIO` logs a warning at start
  and Whisper POSTs will 401 silently (logged at error level, no event
  emitted). Normal mode is unaffected.
- A Whisper POST in flight during a mode flip has its result discarded
  via the generation counter; no stray translation_chunk events surface
  after the flip.
