"""Vision worker: YOLO11-pose at ~4 fps, emits person-count and slouch events.

Runs the camera capture + inference loop on a dedicated daemon thread (both
OpenCV's `VideoCapture.read` and ultralytics' inference are blocking and
hold the GIL only intermittently — they don't belong on the asyncio loop).
Events are bridged back to the orchestrator's event queue via
`loop.call_soon_threadsafe`.

Emitted events (all under the "vision" source):

    ("vision", "person_count_changed", {"delta": +1, "count": 2})
    ("vision", "person_count_changed", {"delta": -1, "count": 1})
    ("vision", "pose_state_changed",   {"state": "slouching"})
    ("vision", "pose_state_changed",   {"state": "upright"})

Design choices worth flagging:

- **Primary person = largest bounding box.** The user is closest to the
  camera, so their box is biggest. We track them by "biggest box this
  frame", not by identity across frames — YOLO-pose doesn't do
  re-identification and at 4 fps a tracker buys us little. This means
  person_count_changed fires on *any additional person* beyond the
  primary, which is the spec's intent ("a friend walks in").

- **Slouch on the primary only.** Friends in the background shouldn't
  trigger posture nags about the user.

- **Hysteresis on both signals.** Person count uses a small debounce
  (a new person must persist for N frames) so a single noisy detection
  doesn't fire `new_person_in_frame`. Slouch uses a longer persist
  window (default 3 frames at 4 fps = 0.75s) so a momentary lean forward
  doesn't trigger. Coming back to "upright" uses the same persistence
  in reverse, so a quick head-bob doesn't bounce us out of slouching.

- **Lazy imports.** ultralytics + cv2 are heavy and pull in torch. We
  import them inside `start()` rather than at module load so that
  `--no-cam` runs don't pay the import cost or fail when the webcam
  isn't accessible.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

log = logging.getLogger(__name__)


@dataclass
class VisionConfig:
    # 4 fps gives ~250ms worst-case detection latency, which is the
    # snappy-enough floor for "feels real time" on this harness. The
    # original 2 fps target left detection-to-speech feeling sluggish
    # (~500ms before YOLO even looked at the new frame). yolo11n-pose
    # on a modern laptop CPU lands around 60-100ms per frame, so 4 fps
    # is comfortable; bump only if you've also moved to a smaller model.
    fps: float = 4.0
    webcam_index: int = 0
    # Number of consecutive frames a slouched/upright pose must persist
    # before we flip state. 3 frames @ 4 fps = 0.75s of sustained posture.
    slouch_persist_frames: int = 3
    # Number of frames a "new person" must remain visible before we count
    # them. Small — YOLO-pose is reasonably stable frame-to-frame, and
    # at 4 fps we don't want the friend-arrival reaction to feel delayed.
    person_persist_frames: int = 2
    # Minimum keypoint confidence to use a joint in slouch calculations.
    pose_confidence_threshold: float = 0.4
    # Minimum bounding-box confidence to count a person at all.
    person_confidence_threshold: float = 0.5
    # Slouch angle threshold (degrees). The "lean angle" is the deviation
    # of the shoulder-midpoint -> ear-midpoint vector from vertical. The
    # threshold was tuned down to 7° after hands-on testing: a well-seated
    # person at webcam distance reads 0–3°, anything past 5° is visibly
    # leaning, and 7° catches the start of a slouch without waiting for
    # a full hunch. Lower values trade off false positives (occasional
    # nags during normal small movements) for earlier detection.
    slouch_angle_deg: float = 7.0
    # When True, open an OpenCV window showing the live webcam feed with
    # YOLO bounding boxes, keypoints, the slouch angle, and which person
    # is treated as primary. Press 'q' in the window to close it; the
    # orchestrator keeps running headlessly. Slow path — only enable
    # while iterating on vision behavior.
    debug: bool = False
    # Model weights. ultralytics resolves a bare name like "yolo11n-pose.pt"
    # by downloading on first use; passing an absolute path skips the
    # download dance once the file is cached. `n` (nano) is the default
    # after benchmarking: `x` was too slow on CPU to keep up with a
    # snappy fps target, `m` is the next step up if `n`'s keypoint
    # jitter shows up as a noisy slouch angle on your hardware. `n`
    # lands around ~60-100ms per frame on a modern laptop CPU, well
    # under the 4 fps budget. Override via CHEAPIM_YOLO_MODEL.
    model_name: str = "yolo11n-pose.pt"


# COCO keypoint indices used by YOLO-pose. Documented here rather than
# pulled from a magic dict so the slouch math reads cleanly.
_KP_NOSE = 0
_KP_LEFT_EAR = 3
_KP_RIGHT_EAR = 4
_KP_LEFT_SHOULDER = 5
_KP_RIGHT_SHOULDER = 6
_KP_LEFT_HIP = 11
_KP_RIGHT_HIP = 12


class VisionWorker:
    """Owns the camera, the YOLO model, and the inference thread.

    The orchestrator constructs one of these, calls `start(queue)` once,
    and calls `stop()` on shutdown. While running, the worker emits
    events onto `queue` from a background thread.

    `push_event` remains available for tests and demos that want to
    inject synthetic events without running the model. It is safe to
    call regardless of whether the camera loop is running, as long as
    `start()` (or its lighter-weight cousin in --no-cam mode) wired the
    queue up.
    """

    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self._queue: asyncio.Queue | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None

        # State tracked across frames (read/written only by the worker
        # thread, except where noted).
        self._last_person_count = 0
        self._pending_person_count: int | None = None
        self._pending_person_streak = 0
        self._pose_state: Literal["upright", "slouching", "unknown"] = "unknown"
        self._pending_pose: Literal["upright", "slouching"] | None = None
        self._pending_pose_streak = 0

    async def start(self, event_queue: asyncio.Queue) -> None:
        self._queue = event_queue
        self._loop = asyncio.get_running_loop()
        self._stop_flag.clear()
        self._started = True

        # Lazy imports — keep --no-cam cheap.
        try:
            import cv2  # noqa: F401
            from ultralytics import YOLO
        except ImportError as exc:
            log.error(
                "VisionWorker: dependencies missing (%s). Install with "
                "`uv sync` or run with --no-cam to disable vision.", exc,
            )
            self._started = False
            return

        # Model load is slow (network on first run, ~1s warm load after).
        # Do it on a worker thread so we don't block startup of the rest
        # of the orchestrator.
        try:
            model = await asyncio.to_thread(YOLO, self.cfg.model_name)
        except Exception:  # noqa: BLE001
            log.exception(
                "VisionWorker: failed to load model %r; vision disabled",
                self.cfg.model_name,
            )
            self._started = False
            return

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(model,),
            name="vision-worker",
            daemon=True,
        )
        self._thread.start()
        log.info(
            "VisionWorker started: model=%s fps=%.1f cam=%d",
            self.cfg.model_name, self.cfg.fps, self.cfg.webcam_index,
        )

    async def start_disabled(self, event_queue: asyncio.Queue) -> None:
        """Wire up the queue without opening a camera or loading YOLO.

        Used by the orchestrator under --no-cam so that `push_event`
        still works (for scripted demos and tests) but no hardware or
        model is touched.
        """
        self._queue = event_queue
        self._loop = asyncio.get_running_loop()
        self._started = True
        log.info("VisionWorker started in --no-cam mode: push_event only, no capture")

    async def stop(self) -> None:
        if not self._started:
            log.info("VisionWorker stop: not started, nothing to do")
            return
        self._started = False
        self._stop_flag.set()
        if self._thread is not None:
            # join() blocks; offload so we don't stall the event loop on
            # shutdown if the camera read is taking its sweet time.
            await asyncio.to_thread(self._thread.join, 2.0)
            if self._thread.is_alive():
                log.warning("vision thread did not exit within 2s; abandoning it")
        log.info("VisionWorker stopped")

    async def push_event(
        self,
        kind: Literal["person_count_changed", "pose_state_changed"],
        payload: dict[str, Any],
    ) -> None:
        """Inject a synthetic vision event. Useful for demos and tests
        when the camera loop is disabled (--no-cam) or when scripting
        scenarios without standing in front of a webcam."""
        if self._queue is None:
            raise RuntimeError("VisionWorker not started (no event queue wired)")
        await self._queue.put(("vision", kind, payload))

    # ------------------------------------------------------------------
    # Worker thread internals. Nothing below this line touches asyncio
    # except via _emit, which bridges back to the main loop.
    # ------------------------------------------------------------------

    def _run_loop(self, model: Any) -> None:
        import cv2

        cap = cv2.VideoCapture(self.cfg.webcam_index)
        if not cap.isOpened():
            log.error(
                "VisionWorker: could not open webcam index %d. "
                "Run with --no-cam to disable vision.",
                self.cfg.webcam_index,
            )
            return

        # The single biggest source of perceived latency in this loop
        # used to be camera buffering, not inference. cv2.VideoCapture
        # keeps an internal queue (typically 4-5 frames) of decoded
        # frames from the driver. The camera captures at 30 fps but we
        # read at ~4 fps, so by the second poll the buffer holds ~7
        # frames of staleness. `read()` returns the oldest one first,
        # so the user saw their pose from 2-3 seconds ago.
        #
        # Two fixes, applied together because each handles a case the
        # other doesn't:
        #
        #   1) CAP_PROP_BUFFERSIZE=1 asks the backend to keep at most
        #      one buffered frame. V4L2 (Linux) and DSHOW (Windows)
        #      honor this; AVFoundation (macOS) and MSMF often ignore
        #      it. Setting it is free when it works.
        #
        #   2) Inside each loop iteration, we drain whatever buffered
        #      frames are still sitting there by calling grab() in a
        #      tight burst until it stops succeeding instantly, then
        #      call retrieve() exactly once on the freshest one. grab()
        #      is the cheap half of read() — it just advances the
        #      decoder pointer without decoding — so this is almost
        #      free even when there's nothing to drain.
        #
        # The net effect: end-to-end latency drops from "camera buffer
        # depth × capture interval" (often 1-2s) to roughly one frame
        # interval at the camera's native fps (~33ms at 30 fps).
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001
            # Some backends raise rather than returning False here.
            log.debug("vision: backend rejected CAP_PROP_BUFFERSIZE=1; relying on drain")

        frame_interval = 1.0 / max(0.1, self.cfg.fps)
        log.info("vision loop running at %.1f fps", self.cfg.fps)

        # Lifecycle for the debug window: it's owned by THIS thread, the
        # same one that opened the camera. cv2.imshow + cv2.waitKey have
        # to be called from one consistent thread on every platform, and
        # this is the one that already has the frame in hand. If the
        # user presses 'q' in the window we close it but keep the
        # vision loop running headlessly — closing the window should
        # not be a way to silently break trigger firing.
        debug_window_open = False
        debug_window_name = "cheap-im vision"

        try:
            while not self._stop_flag.is_set():
                t0 = time.monotonic()

                # Drain the buffer: keep grabbing until it would block,
                # then retrieve the freshest. Cap at a few iterations so
                # a misbehaving driver that always returns True for
                # grab() can't pin this thread. In normal operation
                # this loop runs 0-3 times depending on how much real
                # time has elapsed since the last iteration.
                for _ in range(5):
                    if not cap.grab():
                        break
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    log.debug("vision: dropped frame from webcam")
                    self._stop_flag.wait(frame_interval)
                    continue

                try:
                    # `verbose=False` keeps ultralytics from spraying
                    # per-frame timings into our log stream. `imgsz=640`
                    # is plenty for posture-from-webcam at ~720p.
                    results = model.predict(
                        frame,
                        verbose=False,
                        imgsz=640,
                        conf=self.cfg.person_confidence_threshold,
                    )
                except Exception:  # noqa: BLE001
                    log.exception("vision: inference failed for a frame; continuing")
                    self._stop_flag.wait(frame_interval)
                    continue

                primary_idx, angle = self._process_results(results)

                if self.cfg.debug:
                    overlay = self._render_debug_overlay(
                        results, primary_idx, angle,
                    )
                    if overlay is not None:
                        if not debug_window_open:
                            cv2.namedWindow(debug_window_name, cv2.WINDOW_NORMAL)
                            debug_window_open = True
                        cv2.imshow(debug_window_name, overlay)
                        # waitKey(1) pumps the GUI event loop AND lets
                        # us catch a 'q' press to close the window
                        # without killing the orchestrator. Note: on
                        # some systems waitKey returns -1 when no key
                        # is pressed; the & 0xFF normalises that.
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            log.info("vision debug: 'q' pressed, closing window "
                                     "(vision loop keeps running)")
                            cv2.destroyWindow(debug_window_name)
                            debug_window_open = False
                            # Future-proof: stop trying to re-open after
                            # an explicit close, even if --cam-debug is
                            # still set. Restart the process to get it
                            # back. Keeps the close gesture predictable.
                            self.cfg.debug = False

                # Pace the loop. If inference took longer than the
                # interval (it can, on a cold laptop), this is a no-op.
                elapsed = time.monotonic() - t0
                if elapsed < frame_interval:
                    self._stop_flag.wait(frame_interval - elapsed)
        finally:
            cap.release()
            if debug_window_open:
                try:
                    cv2.destroyWindow(debug_window_name)
                except Exception:  # noqa: BLE001
                    pass
            log.info("vision capture released")

    def _process_results(self, results: Any) -> tuple[int | None, float | None]:
        """Update per-frame state and emit events on transitions.

        `results` is the ultralytics Results list; we always pass a
        single frame, so `results[0]` is what we want.

        Returns `(primary_idx, angle_deg)` for the debug overlay's
        benefit. `primary_idx` is the index of the largest bounding box
        (the assumed user) or None if no person is detected.
        `angle_deg` is the slouch lean angle for that primary person,
        or None if we couldn't compute it confidently this frame.
        """
        if not results:
            return None, None
        r = results[0]

        # ---- person count ----
        # YOLO-pose only emits the "person" class, so every detection in
        # `r.boxes` is a person. Count + primary identification both
        # come from the boxes tensor.
        boxes = getattr(r, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            count = 0
            primary_idx = None
        else:
            xyxy = boxes.xyxy.cpu().numpy()
            count = int(xyxy.shape[0])
            primary_idx = _largest_box_index(xyxy) if count else None

        self._update_person_count(count)

        # ---- slouch on the primary person ----
        angle: float | None = None
        kpts = getattr(r, "keypoints", None)
        if primary_idx is not None and kpts is not None and kpts.xy is not None:
            try:
                xy = kpts.xy[primary_idx].cpu().numpy()
                conf = (
                    kpts.conf[primary_idx].cpu().numpy()
                    if kpts.conf is not None else None
                )
                angle = _slouch_angle(xy, conf, self.cfg.pose_confidence_threshold)
            except Exception:  # noqa: BLE001
                log.exception("vision: keypoint extraction failed; skipping pose")
                angle = None
            self._update_pose(angle)
        else:
            # No primary person -> we can't say anything about posture.
            # Leave _pose_state alone; we'll pick up where we were when
            # the user returns to frame.
            self._pending_pose = None
            self._pending_pose_streak = 0

        return primary_idx, angle

    def _render_debug_overlay(
        self,
        results: Any,
        primary_idx: int | None,
        angle_deg: float | None,
    ) -> Any | None:
        """Build the BGR frame shown in the debug window.

        Starts from ultralytics' built-in `.plot()` (boxes + skeleton in
        a known-good style), then layers on:
          - a thick highlight around the primary person's box,
          - the current slouch angle and pose state,
          - the current person count,
          - a hint about how to close the window.

        Returns None if there's nothing to render (no results, no frame).
        """
        import cv2

        if not results:
            return None
        r = results[0]

        # `.plot()` returns a fresh BGR ndarray; safe to draw on top.
        try:
            frame = r.plot()
        except Exception:  # noqa: BLE001
            log.debug("debug overlay: r.plot() failed; skipping frame")
            return None

        h, w = frame.shape[:2]

        # Highlight primary person's box.
        boxes = getattr(r, "boxes", None)
        person_count = 0
        if boxes is not None and boxes.xyxy is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            person_count = int(xyxy.shape[0])
            if primary_idx is not None and primary_idx < person_count:
                x1, y1, x2, y2 = xyxy[primary_idx].astype(int)
                # Bright yellow rectangle on top of the default green box,
                # plus a "PRIMARY" tag above it.
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
                cv2.putText(
                    frame, "PRIMARY", (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
                )

        # Status panel in the top-left. Background rectangle for legibility
        # over busy webcam scenes.
        lines: list[str] = []
        lines.append(f"persons: {person_count}  (last_count={self._last_person_count})")
        if angle_deg is None:
            lines.append("slouch angle: -- (no measurement)")
        else:
            marker = "SLOUCH" if angle_deg >= self.cfg.slouch_angle_deg else "ok"
            lines.append(f"slouch angle: {angle_deg:5.1f}deg  [{marker}]")
        lines.append(f"pose state: {self._pose_state}")
        # Streak counters help understand why a transition hasn't fired yet.
        if self._pending_pose is not None:
            lines.append(
                f"  pending {self._pending_pose} "
                f"({self._pending_pose_streak}/{self.cfg.slouch_persist_frames})"
            )
        if self._pending_person_count is not None:
            lines.append(
                f"  pending count {self._pending_person_count} "
                f"({self._pending_person_streak}/{self.cfg.person_persist_frames})"
            )
        lines.append("press 'q' to close window")

        # Draw a semi-transparent backdrop so white text reads on any
        # background. cv2.addWeighted on a sliced rect is the cheap way.
        panel_h = 22 * len(lines) + 14
        panel_w = 380
        sub = frame[0:panel_h, 0:panel_w]
        black = sub.copy()
        black[:] = 0
        cv2.addWeighted(black, 0.5, sub, 0.5, 0, sub)

        for i, line in enumerate(lines):
            cv2.putText(
                frame, line, (8, 22 + 22 * i),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )

        return frame

    def _update_person_count(self, count: int) -> None:
        """Debounce + emit person_count_changed.

        Fires on every stable count transition, including 0->1 and 1->0.
        Originally this suppressed the 0->1 case on the assumption that
        the first person to appear was always "the user" and not worth
        announcing, but that made the friend-detector untestable solo:
        you can't simulate a friend arriving if leaving the frame and
        coming back doesn't count.

        Trigger cooldowns absorb the side effect (a brief "friend" fire
        when the user first sits down in real use); the upside is that
        the worker no longer has any implicit "primary person identity"
        baked into count transitions. The primary-person concept still
        exists, but only for slouch detection — it's just the largest
        bounding box per frame, not an across-frame identity.

          last=0, new=1 -> delta=+1
          last=1, new=2 -> delta=+1
          last=2, new=1 -> delta=-1
          last=1, new=0 -> delta=-1
        """
        if count == self._last_person_count:
            self._pending_person_count = None
            self._pending_person_streak = 0
            return

        if self._pending_person_count != count:
            self._pending_person_count = count
            self._pending_person_streak = 1
        else:
            self._pending_person_streak += 1

        if self._pending_person_streak < self.cfg.person_persist_frames:
            return

        # Transition is stable; commit it.
        delta = count - self._last_person_count
        prev = self._last_person_count
        self._last_person_count = count
        self._pending_person_count = None
        self._pending_person_streak = 0

        log.info(
            "vision: person_count_changed prev=%d count=%d delta=%+d",
            prev, count, delta,
        )
        self._emit("person_count_changed", {"delta": delta, "count": count})

    def _update_pose(self, angle_deg: float | None) -> None:
        """Debounce + emit pose_state_changed.

        `angle_deg` is the absolute lean angle of the head off vertical,
        or None if we couldn't compute it confidently this frame. A
        None angle does NOT count toward either streak — it's neutral,
        we just don't have data.
        """
        if angle_deg is None:
            # Don't reset the streak on a missing-data frame; let it
            # bridge brief keypoint dropouts. But don't credit it either.
            return

        new_state: Literal["upright", "slouching"] = (
            "slouching" if angle_deg >= self.cfg.slouch_angle_deg else "upright"
        )

        if new_state == self._pose_state:
            self._pending_pose = None
            self._pending_pose_streak = 0
            return

        if self._pending_pose != new_state:
            self._pending_pose = new_state
            self._pending_pose_streak = 1
        else:
            self._pending_pose_streak += 1

        if self._pending_pose_streak < self.cfg.slouch_persist_frames:
            return

        # Transition is stable; commit it.
        log.info(
            "vision: pose_state_changed %s -> %s (angle=%.1f°)",
            self._pose_state, new_state, angle_deg,
        )
        self._pose_state = new_state
        self._pending_pose = None
        self._pending_pose_streak = 0
        self._emit("pose_state_changed", {"state": new_state})

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        """Bridge a vision-thread event onto the asyncio event queue."""
        if self._queue is None or self._loop is None:
            return
        # In this codebase the queues are unbounded so put_nowait is safe
        # and avoids the round-trip through a scheduled coroutine.
        try:
            self._loop.call_soon_threadsafe(
                self._queue.put_nowait, ("vision", kind, payload),
            )
        except RuntimeError:
            # Loop is closing. Drop the event silently — the orchestrator
            # is on its way down anyway.
            log.debug("vision: event dropped, loop unavailable")


# ----------------------------------------------------------------------
# Geometry helpers. Module-level + pure so they're easy to unit-test
# without instantiating a VisionWorker.
# ----------------------------------------------------------------------


def _largest_box_index(xyxy: Any) -> int:
    """Return the index of the largest bounding box by area.

    `xyxy` is shape (N, 4): x1, y1, x2, y2. Used to pick the primary
    (closest-to-camera) person.
    """
    widths = xyxy[:, 2] - xyxy[:, 0]
    heights = xyxy[:, 3] - xyxy[:, 1]
    areas = widths * heights
    return int(areas.argmax())


def _slouch_angle(
    kp_xy: Any,
    kp_conf: Any | None,
    min_conf: float,
) -> float | None:
    """Return the absolute lean angle (degrees) of head-over-shoulders.

    Computed as the angle, off vertical, of the vector from the
    shoulder midpoint up to the ear midpoint. Sitting upright, that
    vector points roughly straight up (angle ~0°). Slouching forward
    pitches the head ahead of the shoulders, increasing the angle.

    Returns None if any required keypoint is below `min_conf` or if the
    shoulder-to-ear distance is too small to make a stable measurement
    (the user is far from the camera, or only partly in frame).
    """
    # Need both shoulders.
    if kp_conf is not None:
        if (
            kp_conf[_KP_LEFT_SHOULDER] < min_conf
            or kp_conf[_KP_RIGHT_SHOULDER] < min_conf
        ):
            return None

    ls = kp_xy[_KP_LEFT_SHOULDER]
    rs = kp_xy[_KP_RIGHT_SHOULDER]
    shoulder_mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)

    # Prefer ear midpoint; fall back to whichever ear we have, then nose.
    head_pt: tuple[float, float] | None = None
    if kp_conf is None or (
        kp_conf[_KP_LEFT_EAR] >= min_conf and kp_conf[_KP_RIGHT_EAR] >= min_conf
    ):
        le = kp_xy[_KP_LEFT_EAR]
        re = kp_xy[_KP_RIGHT_EAR]
        head_pt = ((le[0] + re[0]) / 2.0, (le[1] + re[1]) / 2.0)
    elif kp_conf[_KP_LEFT_EAR] >= min_conf:
        head_pt = (float(kp_xy[_KP_LEFT_EAR][0]), float(kp_xy[_KP_LEFT_EAR][1]))
    elif kp_conf[_KP_RIGHT_EAR] >= min_conf:
        head_pt = (float(kp_xy[_KP_RIGHT_EAR][0]), float(kp_xy[_KP_RIGHT_EAR][1]))
    elif kp_conf[_KP_NOSE] >= min_conf:
        head_pt = (float(kp_xy[_KP_NOSE][0]), float(kp_xy[_KP_NOSE][1]))
    else:
        return None

    # Image coordinates: +y points DOWN. "Upright" head sits above
    # shoulders, so shoulder_y > head_y. The vertical component we care
    # about is (shoulder_mid.y - head_pt.y), positive when upright.
    dx = head_pt[0] - shoulder_mid[0]
    dy = shoulder_mid[1] - head_pt[1]

    # Need a meaningful vertical span. If the head isn't actually above
    # the shoulders (dy <= 0), the person is bent forward enough that
    # the geometry of "lean angle" breaks down — call it max-slouch.
    if dy <= 0:
        return 90.0

    span = math.hypot(dx, dy)
    if span < 20.0:  # pixels; too small to be reliable
        return None

    # Angle off vertical: atan2(|dx|, dy). Symmetric in left/right lean
    # — we don't care which way the head tilts, only how far off vertical.
    return math.degrees(math.atan2(abs(dx), dy))
