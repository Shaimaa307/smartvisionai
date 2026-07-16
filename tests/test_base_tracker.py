"""
Tests for the BaseTracker interface contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.base_tracker import BaseTracker


def test_base_tracker_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseTracker()  # type: ignore[abstract]


def test_concrete_subclass_satisfies_the_interface() -> None:
    class DummyTracker(BaseTracker):
        def __init__(self) -> None:
            self._next_id = 1

        def update(self, detections: list[Detection], frame: np.ndarray) -> list[Detection]:
            tracked = []
            for d in detections:
                tracked.append(d.model_copy(update={"track_id": self._next_id}))
                self._next_id += 1
            return tracked

        def reset(self) -> None:
            self._next_id = 1

    tracker = DummyTracker()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = [Detection(class_name="person", confidence=0.9, bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10))]

    tracked = tracker.update(detections, frame)

    assert tracked[0].track_id == 1
    tracker.reset()
    tracked_again = tracker.update(detections, frame)
    assert tracked_again[0].track_id == 1
