"""
Live processing session for the Streamlit dashboard.

Runs `VideoProcessor.process()` in a background thread using the
`on_frame`/`stop_flag` hooks already built into `VideoProcessor` — this
module does not re-implement or duplicate any detection, tracking, or
analytics logic. It's a thin, thread-safe adapter between the blocking
`process()` call and Streamlit's rerun-based UI model: the dashboard
polls `LiveSession.snapshot()` on each rerun to read whatever
`VideoProcessor` (and the `AnalyticsEngine` it was given) have already
computed.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from ai_engine.detection.schemas import Detection, VideoProcessingResult
from ai_engine.video_processor import VideoProcessor


class LiveSession:
    """Runs one `VideoProcessor.process()` call on a background thread."""

    def __init__(self, processor: VideoProcessor) -> None:
        self._processor = processor
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_frame: np.ndarray | None = None
        self._latest_detections: list[Detection] = []
        self._frame_count = 0
        self._last_frame_time: float | None = None
        self._fps_estimate = 0.0

        self._result: VideoProcessingResult | None = None
        self._error: str | None = None
        self._running = False
        self._started = False

    @property
    def processor(self) -> VideoProcessor:
        return self._processor

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def has_started(self) -> bool:
        return self._started

    def start(self, source: str | int, **process_kwargs: Any) -> None:
        """Starts processing `source` on a background thread. No-op if already running."""
        if self._running:
            return

        self._stop_event.clear()
        self._running = True
        self._started = True
        self._error = None
        self._result = None
        self._frame_count = 0
        self._fps_estimate = 0.0
        self._last_frame_time = None

        self._thread = threading.Thread(
            target=self._run, args=(source,), kwargs=process_kwargs, daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Signals the background run to stop after its current frame — safe to call anytime."""
        self._stop_event.set()

    def _run(self, source: str | int, **process_kwargs: Any) -> None:
        try:
            result = self._processor.process(
                source,
                on_frame=self._on_frame,
                stop_flag=self._stop_event.is_set,
                **process_kwargs,
            )
            with self._lock:
                self._result = result
        except Exception as exc:
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
        finally:
            self._running = False

    def _on_frame(self, frame_index: int, annotated_frame: np.ndarray, detections: list[Detection]) -> None:
        now = time.perf_counter()
        with self._lock:
            self._latest_frame = annotated_frame
            self._latest_detections = detections
            self._frame_count = frame_index + 1
            if self._last_frame_time is not None:
                delta = now - self._last_frame_time
                if delta > 0:
                    instantaneous_fps = 1.0 / delta
                    self._fps_estimate = (
                        instantaneous_fps
                        if self._fps_estimate == 0.0
                        else 0.8 * self._fps_estimate + 0.2 * instantaneous_fps
                    )
            self._last_frame_time = now

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe read of the current live state for the UI to render — takes no locks held by the background thread for long."""
        with self._lock:
            return {
                "frame": self._latest_frame,
                "detections": list(self._latest_detections),
                "frame_count": self._frame_count,
                "fps": self._fps_estimate,
                "running": self._running,
                "result": self._result,
                "error": self._error,
            }
