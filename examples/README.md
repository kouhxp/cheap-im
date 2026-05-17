# Writing your own visual watcher

A "visual watcher" is a row in the orchestrator's triggers table that fires
when a vision event of a specified `event` kind arrives. The two built-in
events are `new_person_in_frame` and `slouch_sustained`.

Adding a new watcher kind has two parts:

1. **Producer.** The vision worker (`src/vision.py`) must learn to emit
   the new event kind. The worker runs YOLO11x-pose at 2 fps on the
   webcam; add your emit inside `_process_results`. For scripted demos
   or tests (including under `--no-cam`), you can also inject events
   from outside using `VisionWorker.push_event(...)`.

2. **Consumer.** The orchestrator (`src/orchestrator.py`) already matches
   any vision event against the triggers table by `event` kind. As long
   as the foreground model emits a `register_trigger` whose `event`
   matches what the producer emits, the watcher fires automatically.

## Minimal example: a "two or more people" watcher

Suppose you want the assistant to say "we have a quorum" whenever two
or more people are in frame at once.

### Step 1: emit the event from vision

Inside `_process_results` in `src/vision.py`, after the person count
is updated each frame, add something like:

```python
if new_count >= 2 and prev_count < 2:
    self._emit("quorum_reached", {"count": new_count})
```

`_emit` already handles the thread-to-asyncio bridge.

### Step 2: handle the event in the orchestrator

Open `_on_vision` in `src/orchestrator.py` and add a branch:

```python
elif name == "quorum_reached":
    await self._match_and_fire(event_kind="quorum_reached", now=now)
```

The matcher walks the triggers table looking for entries with
`event == "quorum_reached"` and fires them subject to cooldown.

### Step 3: teach the foreground model

In `src/prompts/foreground.txt`, extend the documented set of `event`
values:

```
- `event`: one of "new_person_in_frame", "slouch_sustained", "quorum_reached".
```

…and add an example showing the user instruction and the JSON response:

```
## Quorum watcher

User: When there's two or more of us, say "we have a quorum".

{"say": "Will do.", "register_trigger": {"type": "visual_watcher", "event": "quorum_reached", "say": "we have a quorum", "cooldown_seconds": 10}}
```

That's it. The orchestrator already cooldowns, VAD-gates, and logs to
the triggers table — nothing else to wire.

## Debugging

Run with `--log-level=DEBUG` to see every event, every trigger match,
every cooldown skip. The triggers table is logged whenever a trigger is
registered or cleared.
