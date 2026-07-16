"""
Video processor.

Orchestrates frame-by-frame detection (and optionally tracking, and
optionally analytics) over a webcam, a video file, or an RTSP stream:

    read frame -> detector.detect(frame) -> [tracker.update(...)] -> [analytics.update(...)] -> draw -> [write frame] -> [display frame]

It depends only on `BaseDetector`, `BaseTracker`, and `AnalyticsEngine`
(dependency injection), never on YOLO/ByteTrack/DeepSORT specifically,
and never on FastAPI. Handles broken video files, RTSP disconnects,
"no detections", and analytics failures without crashing, per the
project's error-handling requirements.

Tracking is opt-in: pass a `tracker` to get persistent `track_id`s and
trajectory history; omit it to keep the detection-only behavior
unchanged. Analytics is opt-in on top of that: pass an `analytics`
engine (built via `analytics.factory.create_analytics_engine()`) to
get zone dwell time, line-crossing counts, occupancy stats, event
detection, and an optional movement heatmap overlay — it only ever
receives already-tracked detections, so it's meaningless without a
tracker too.

Live display is opt-in too (`process(..., display=True)`): opens an
OpenCV window and shows each annotated frame in real time, so the same
method drives both the "process a file/RTSP stream and save the
result" workflow and the "point a webcam at the room and watch it
happen live" workflow.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ai_engine.detection.annotator import draw_detections, draw_trajectories
from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import Detection, FrameDetectionResult, VideoProcessingResult
from ai_engine.tracking.base_tracker import BaseTracker
from ai_engine.tracking.trajectory_store import TrajectoryStore
from analytics.engine import AnalyticsEngine
from config.settings import settings

logger = logging.getLogger(__name__)


class VideoSourceError(RuntimeError):
    """Raised when a video file or RTSP stream cannot be opened/read."""


class VideoProcessor:
    """Runs a `BaseDetector` (and optionally a `BaseTracker`) over every frame of a video file or RTSP stream."""

    def __init__(
        self,
        detector: BaseDetector,
        tracker: BaseTracker | None = None,
        analytics: AnalyticsEngine | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self._detector = detector
        self._tracker = tracker
        self._analytics = analytics
        self._trajectory_store = TrajectoryStore()
        self._output_dir = output_dir or settings.video.output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def trajectory_store(self) -> TrajectoryStore:
        """Populated only when a tracker was provided; empty otherwise."""
        return self._trajectory_store

    @property
    def analytics(self) -> AnalyticsEngine | None:
        """The analytics engine passed in, if any — `None` unless one was provided."""
        return self._analytics

    def process(
        self,
        source: str | int | Path,
        output_filename: str | None = None,
        max_frames: int | None = None,
        save_output_video: bool = True,
        display: bool = False,
        window_name: str = "SmartVisionAI — Live Detection & Tracking",
        on_frame: Callable[[int, np.ndarray, list[Detection]], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> VideoProcessingResult:
        """
        Processes every frame of `source` and returns structured
        per-frame detection results plus aggregate statistics.

        Args:
            source: A webcam device index (e.g. `0`, or the strings
                "0"/"webcam"), a path to a video file, or an
                "rtsp://" stream URL — all three go through OpenCV's
                `cv2.VideoCapture`, so nothing else in this method
                needs to know which kind of source it got.
            output_filename: Name of the annotated output video written
                under settings.video.output_dir. Auto-generated if omitted.
            max_frames: Optional cap, mainly useful for tests/demos on
                long files or live streams. Omit for a webcam to run
                until the user quits (see `display`) or the process is
                interrupted.
            save_output_video: If False, skips writing the annotated
                video (still returns structured detection results) —
                useful for headless batch analytics runs.
            display: If True, opens a live OpenCV window showing each
                annotated frame (bounding boxes, class labels,
                confidence, and tracking IDs) as it's processed — the
                "display the output ... in real time" requirement.
                Press 'q' or ESC in the window to stop early. If no
                GUI backend is available (e.g. a headless server), this
                is logged once and processing continues without a
                window rather than crashing.
            window_name: Title of the live display window.
            on_frame: Optional callback invoked once per processed
                frame as `on_frame(frame_index, annotated_frame,
                detections)`. Lets an external caller (e.g. the
                Streamlit dashboard's live view) observe the exact same
                annotated frames this method already produces, without
                re-running detection/tracking/annotation itself.
                Exceptions raised by the callback are logged and
                otherwise ignored — a broken UI callback must never
                stop processing. `None` (the default) preserves
                existing behavior exactly.
            stop_flag: Optional zero-argument callable checked once per
                frame; processing stops early (same as reaching
                `max_frames`) as soon as it returns `True`. Lets an
                external caller (e.g. a dashboard "Stop" button) end a
                long-running or webcam/RTSP run cleanly. `None` (the
                default) preserves existing behavior exactly.
        """
        source_str, source_for_capture, is_rtsp, is_webcam = self._normalize_source(source)

        capture = self._open_capture(source_for_capture, source_str, is_rtsp, is_webcam)

        fps = capture.get(cv2.CAP_PROP_FPS) or settings.video.default_fps
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if self._tracker is not None:
            self._tracker.reset()
        self._trajectory_store.reset()
        if self._analytics is not None:
            self._analytics.reset(frame_width, frame_height)

        writer = None
        output_path: Path | None = None
        if save_output_video:
            output_path = self._output_dir / (
                output_filename or self._default_output_name(source_str, is_rtsp, is_webcam)
            )
            writer, output_path = self._open_writer(output_path, fps, frame_width, frame_height)

        frame_results: list[FrameDetectionResult] = []
        total_detections = 0
        confidence_sum = 0.0
        frames_with_detections = 0
        frame_index = 0
        reconnect_attempts = 0
        start_time = time.perf_counter()

        logger.info(
            "Starting %s on %s (rtsp=%s, webcam=%s, %dx%d @ %.1f fps)",
            "detection+tracking" if self._tracker else "detection",
            source_str, is_rtsp, is_webcam, frame_width, frame_height, fps,
        )

        display_active = display
        if display_active:
            logger.info("Live display enabled — press 'q' or ESC in the window to stop early.")

        try:
            while True:
                if max_frames is not None and frame_index >= max_frames:
                    break

                success, frame = capture.read()

                if not success:
                    if is_rtsp and reconnect_attempts < settings.video.rtsp_max_reconnect_attempts:
                        reconnect_attempts += 1
                        logger.warning(
                            "RTSP read failed — reconnect attempt %d/%d in %ds",
                            reconnect_attempts,
                            settings.video.rtsp_max_reconnect_attempts,
                            settings.video.rtsp_reconnect_seconds,
                        )
                        capture.release()
                        time.sleep(settings.video.rtsp_reconnect_seconds)
                        capture = self._open_capture(source_for_capture, source_str, is_rtsp, is_webcam)
                        continue
                    logger.info("No more frames to read from %s", source_str)
                    break

                reconnect_attempts = 0

                try:
                    detections = self._detector.detect(frame)
                except Exception:
                    logger.exception("Detector failed on frame %d — skipping frame", frame_index)
                    detections = []

                if self._tracker is not None:
                    try:
                        detections = self._tracker.update(detections, frame)
                    except Exception:
                        logger.exception("Tracker failed on frame %d — dropping track IDs this frame", frame_index)

                    timestamp = frame_index / fps
                    for detection in detections:
                        if detection.track_id is not None:
                            cx, cy = detection.bbox.center
                            self._trajectory_store.record(
                                track_id=detection.track_id,
                                frame_index=frame_index,
                                timestamp_seconds=timestamp,
                                x=cx,
                                y=cy,
                            )

                    if self._analytics is not None:
                        try:
                            self._analytics.update(detections, frame_index, timestamp)
                        except Exception:
                            logger.exception(
                                "Analytics update failed on frame %d — continuing without it", frame_index
                            )

                if detections:
                    frames_with_detections += 1
                    total_detections += len(detections)
                    confidence_sum += sum(d.confidence for d in detections)

                frame_results.append(
                    FrameDetectionResult(
                        frame_index=frame_index,
                        timestamp_seconds=frame_index / fps,
                        detections=detections,
                    )
                )

                annotated_frame = None
                if writer is not None or display_active or on_frame is not None:
                    annotated_frame = frame
                    if self._analytics is not None and self._analytics.heatmap_enabled:
                        annotated_frame = self._analytics.overlay_heatmap(annotated_frame)
                    if (
                        self._tracker is not None
                        and settings.annotation.show_trails
                        and settings.annotation.trail_length > 0
                    ):
                        active_track_ids = {
                            d.track_id for d in detections if d.track_id is not None
                        }
                        annotated_frame = draw_trajectories(
                            annotated_frame,
                            self._trajectory_store.all_trajectories(),
                            active_track_ids,
                            settings.annotation.trail_length,
                        )
                    annotated_frame = draw_detections(annotated_frame, detections)

                if writer is not None:
                    writer.write(annotated_frame)

                if on_frame is not None:
                    try:
                        on_frame(frame_index, annotated_frame, detections)
                    except Exception:
                        logger.exception(
                            "on_frame callback failed on frame %d — continuing processing", frame_index
                        )

                if display_active:
                    try:
                        cv2.imshow(window_name, annotated_frame)
                    except cv2.error as exc:
                        logger.warning(
                            "Live display unavailable in this environment (%s) — "
                            "continuing without a GUI window. This is expected on "
                            "headless servers; run locally with a display attached "
                            "to see the real-time feed.",
                            exc,
                        )
                        display_active = False
                    else:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):  # 'q' or ESC
                            logger.info(
                                "Live display: user requested quit at frame %d", frame_index
                            )
                            frame_index += 1
                            break

                if frame_index % 50 == 0:
                    logger.info(
                        "Processed frame %d — %d detection(s) this frame",
                        frame_index, len(detections),
                    )

                frame_index += 1

                if stop_flag is not None and stop_flag():
                    logger.info("Processing stopped early via stop_flag at frame %d", frame_index)
                    break

        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if display:
                try:
                    cv2.destroyWindow(window_name)
                except cv2.error:
                    pass  # window was never actually created (headless fallback) — nothing to clean up

        elapsed = time.perf_counter() - start_time
        average_fps = frame_index / elapsed if elapsed > 0 else 0.0
        average_confidence = (confidence_sum / total_detections) if total_detections else 0.0

        logger.info(
            "Finished %s — %d frame(s), %d detection(s), avg confidence %.2f, "
            "%.2fs elapsed (%.1f fps)%s",
            source_str, frame_index, total_detections, average_confidence, elapsed, average_fps,
            f", {self._trajectory_store.unique_track_count} unique track(s)" if self._tracker else "",
        )

        return VideoProcessingResult(
            source=source_str,
            output_video_path=str(output_path) if output_path else None,
            total_frames_processed=frame_index,
            frames_with_detections=frames_with_detections,
            total_detections=total_detections,
            average_confidence=average_confidence,
            processing_time_seconds=elapsed,
            average_fps=average_fps,
            frame_results=frame_results,
        )

    @staticmethod
    def _normalize_source(source: str | int | Path) -> tuple[str, str | int, bool, bool]:
        """
        Figures out what kind of source was passed and returns
        `(source_str, source_for_capture, is_rtsp, is_webcam)`:

        - `source_for_capture` is what actually gets handed to
          `cv2.VideoCapture` (an `int` device index for webcams, a
          `str` path/URL otherwise).
        - `source_str` is always a string, used for logging, default
          output naming, and the result's `source` field.

        Recognizes, in order: a raw `int` (webcam index), the literal
        string `"webcam"` (defaults to index 0), a plain-digit string
        like `"0"`/`"1"` (webcam index), an `"rtsp://"` URL, and
        anything else (treated as a video file path).
        """
        if isinstance(source, int):
            return f"webcam:{source}", source, False, True

        source_str = str(source)

        if source_str.lower() == "webcam":
            return "webcam:0", 0, False, True

        if source_str.isdigit():
            index = int(source_str)
            return f"webcam:{index}", index, False, True

        if source_str.lower().startswith("rtsp://"):
            return source_str, source_str, True, False

        return source_str, source_str, False, False

    @staticmethod
    def _open_capture(
        source_for_capture: str | int, source_str: str, is_rtsp: bool, is_webcam: bool = False
    ) -> cv2.VideoCapture:
        if not is_rtsp and not is_webcam and not Path(source_str).exists():
            raise VideoSourceError(f"Video file not found: {source_str}")

        capture = cv2.VideoCapture(source_for_capture)
        if not capture.isOpened():
            if is_webcam:
                raise VideoSourceError(
                    f"Could not open webcam (device index {source_for_capture}). "
                    "Check that a camera is connected, permitted, and not already "
                    "in use by another application."
                )
            raise VideoSourceError(
                f"Could not open video source: {source_str} "
                "(file may be corrupted, or RTSP stream unreachable)"
            )
        return capture

    @staticmethod
    def _open_writer(
        output_path: Path, fps: float, width: int, height: int
    ) -> tuple[cv2.VideoWriter, Path]:
        """
        Opens a VideoWriter using the configured codec, falling back to
        known-reliable alternatives if it fails to open at all. Returns
        the writer plus the path actually used (may differ from the
        requested one if a fallback codec required a different
        container extension).

        This catches *initialization* failures (wrong codec for this
        OpenCV build); it can't catch every possible mid-stream encoder
        issue, but starting from a reliable combo (XVID/.avi by default)
        avoids the most common one (mp4v/.mp4 silently failing partway
        through longer videos, especially on Windows).
        """
        candidates = [
            (settings.video.output_codec, output_path),
            ("XVID", output_path.with_suffix(".avi")),
            ("MJPG", output_path.with_suffix(".avi")),
        ]

        for codec, path in candidates:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
            if writer.isOpened():
                if path != output_path:
                    logger.warning(
                        "Configured codec '%s' failed to open — falling back to '%s' (%s)",
                        settings.video.output_codec, codec, path,
                    )
                return writer, path
            logger.warning("Codec '%s' failed to open a writer for %s", codec, path)

        raise VideoSourceError(
            f"Could not open any video writer (tried codecs: {[c for c, _ in candidates]}) "
            f"for output path {output_path}"
        )

    @staticmethod
    def _default_output_name(source_str: str, is_rtsp: bool = False, is_webcam: bool = False) -> str:
        if is_webcam:
            stem = source_str.replace(":", "_")  # "webcam:0" -> "webcam_0"
        elif is_rtsp:
            stem = "rtsp_stream"
        else:
            stem = Path(source_str).stem
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        return f"{stem}_detected_{timestamp}{settings.video.output_extension}"
