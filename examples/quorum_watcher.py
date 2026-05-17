"""Example: a custom watcher that fires when two or more people are in frame.

This is a sketch, not a runnable file. It shows the three touch points
described in examples/README.md:

1. Vision producer emits a `quorum_reached` event when count crosses 2.
2. Orchestrator's `_on_vision` matches the event against the triggers table.
3. The foreground prompt lists `quorum_reached` as a registrable event.

To wire this up live, copy the snippets into the relevant files.
"""

# --- 1. vision.py: in the real (post-stub) frame loop ---

# Pseudocode showing where the emit goes. The full frame loop will look
# something like this in the next round:
#
# def _frame_loop(self):
#     prev_count = 0
#     while not self._stop.is_set():
#         frame = self._read_frame()
#         results = self._yolo(frame)
#         count = sum(1 for r in results.boxes if r.conf > 0.4)
#         if count >= 2 and prev_count < 2:
#             self._emit("quorum_reached", {"count": count})
#         prev_count = count

# --- 2. orchestrator.py: extend _on_vision ---

# Inside `_on_vision`, after the existing `pose_state_changed` branch:
#
# elif name == "quorum_reached":
#     await self._match_and_fire(event_kind="quorum_reached", now=now)

# --- 3. prompts/foreground.txt: append an example ---

EXAMPLE_USER_TURN = "When there's two or more of us, say 'we have a quorum'."
EXAMPLE_MODEL_OUTPUT = (
    '{"say": "Will do.", "register_trigger": {'
    '"type": "visual_watcher", "event": "quorum_reached", '
    '"say": "we have a quorum", "cooldown_seconds": 10}}'
)
