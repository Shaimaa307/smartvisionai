"""
ByteTrack tracker.

Wraps the `supervision` library's ByteTrack implementation behind the
`BaseTracker` interface. This is the only file that imports
`supervision` — everything else depends on `BaseTracker`.

ByteTrack associates detections purely by motion/IoU (no appearance
embedding), which makes it fast and a good default for real-time
camera feeds — retail, surveillance, or otherwise. For scenes with
heavy occlusion where appearance matters more, `DeepSortTracker` is
the alternative (selected via `settings.tracker.algorithm`).
"""

from __future__ import annotations

import logging
import warnings

import numpy as np

from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.base_tracker import BaseTracker
from config.settings import settings

logger = logging.getLogger(__name__)


class ByteTrackTracker(BaseTracker):
    """Assigns persistent track IDs to detections using ByteTrack."""

    def __init__(
        self,
        frame_rate: int | None = None,
        track_activation_threshold: float | None = None,
        lost_track_buffer: int | None = None,
        minimum_matching_threshold: float | None = None,
        minimum_consecutive_frames: int | None = None,
    ) -> None:
        import supervision as sv

        self._sv = sv
        self._frame_rate = frame_rate or settings.video.default_fps
        self._track_activation_threshold = (
            track_activation_threshold or settings.tracker.high_score_threshold
        )
        self._lost_track_buffer = lost_track_buffer or settings.tracker.max_age
        self._minimum_matching_threshold = (
            minimum_matching_threshold or settings.tracker.minimum_matching_threshold
        )
        self._minimum_consecutive_frames = (
            minimum_consecutive_frames or settings.tracker.bytetrack_minimum_consecutive_frames
        )

        self._tracker = self._build_tracker()
        logger.info(
            "Initialized ByteTrack (fps=%d, track_activation_threshold=%.2f, "
            "lost_track_buffer=%d, minimum_matching_threshold=%.2f, "
            "minimum_consecutive_frames=%d)",
            self._frame_rate,
            self._track_activation_threshold,
            self._lost_track_buffer,
            self._minimum_matching_threshold,
            self._minimum_consecutive_frames,
        )

    def _build_tracker(self):
        with warnings.catch_warnings():
            # supervision.ByteTrack is mid-deprecation upstream in favor
            # of a renamed class; suppress the noise until we migrate.
            warnings.simplefilter("ignore", category=FutureWarning)
            return self._sv.ByteTrack(
                frame_rate=self._frame_rate,
                track_activation_threshold=self._track_activation_threshold,
                lost_track_buffer=self._lost_track_buffer,
                minimum_matching_threshold=self._minimum_matching_threshold,
                minimum_consecutive_frames=self._minimum_consecutive_frames,
            )

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[Detection]:
        if not detections:
            # Still advance internal track ages even with no detections
            # this frame, so tracks age out correctly.
            self._tracker.update_with_detections(self._to_sv_detections([]))
            return []

        sv_detections = self._to_sv_detections(detections)
        tracked = self._tracker.update_with_detections(sv_detections)

        return self._to_domain_detections(tracked)

    def reset(self) -> None:
        self._tracker = self._build_tracker()

    def _to_sv_detections(self, detections: list[Detection]):
        if not detections:
            return self._sv.Detections.empty()

        xyxy = np.array(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections], dtype=np.float32
        )
        confidence = np.array([d.confidence for d in detections], dtype=np.float32)
        class_id = np.zeros(len(detections), dtype=int)  # person == 0

        return self._sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)

    @staticmethod
    def _to_domain_detections(tracked) -> list[Detection]:
        """Converts a `supervision.Detections` batch back into our own `Detection` schema."""
        results: list[Detection] = []
        for i in range(len(tracked)):
            x1, y1, x2, y2 = tracked.xyxy[i]
            track_id = int(tracked.tracker_id[i]) if tracked.tracker_id is not None else None
            confidence = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            results.append(
                Detection(
                    class_name="person",
                    confidence=confidence,
                    bbox=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                    track_id=track_id,
                )
            )
        return results
