"""
DeepSORT tracker.

Wraps the `deep-sort-realtime` library behind the `BaseTracker`
interface. This is the only file that imports `deep_sort_realtime`.

Unlike ByteTrack, DeepSORT also uses an appearance embedding (a small
CNN, `embedder="mobilenet"` by default) to re-identify people after
occlusion — more robust in crowded scenes, at a higher per-frame cost.
Selected via `settings.tracker.algorithm = "deepsort"`.
"""

from __future__ import annotations

import logging

import numpy as np

from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.base_tracker import BaseTracker
from config.settings import settings

logger = logging.getLogger(__name__)


class DeepSortTracker(BaseTracker):
    """Assigns persistent track IDs to detections using DeepSORT."""

    def __init__(
        self,
        max_age: int | None = None,
        n_init: int | None = None,
        max_iou_distance: float | None = None,
    ) -> None:
        from deep_sort_realtime.deepsort_tracker import DeepSort

        self._DeepSort = DeepSort
        self._max_age = max_age or settings.tracker.max_age
        self._n_init = n_init or settings.tracker.min_hits
        self._max_iou_distance = max_iou_distance or (1.0 - settings.tracker.iou_threshold)

        self._tracker = self._build_tracker()
        logger.info(
            "Initialized DeepSORT (max_age=%d, n_init=%d)", self._max_age, self._n_init
        )

    def _build_tracker(self):
        return self._DeepSort(
            max_age=self._max_age,
            n_init=self._n_init,
            max_iou_distance=self._max_iou_distance,
        )

    def update(self, detections: list[Detection], frame: np.ndarray) -> list[Detection]:
        raw_detections = [
            (
                [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height],  # [left, top, w, h]
                d.confidence,
                "person",
            )
            for d in detections
        ]

        tracks = self._tracker.update_tracks(raw_detections, frame=frame)

        results: list[Detection] = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            x1, y1, x2, y2 = track.to_ltrb()
            results.append(
                Detection(
                    class_name="person",
                    confidence=float(track.get_det_conf() or 0.0),
                    bbox=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
                    track_id=int(track.track_id),
                )
            )
        return results

    def reset(self) -> None:
        self._tracker = self._build_tracker()
