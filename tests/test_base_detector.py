"""
Tests for the BaseDetector interface contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection


def test_base_detector_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseDetector()  # type: ignore[abstract]


def test_concrete_subclass_satisfies_the_interface() -> None:
    class DummyDetector(BaseDetector):
        @property
        def device(self) -> str:
            return "cpu"

        def detect(self, frame: np.ndarray) -> list[Detection]:
            return [
                Detection(
                    class_name="person",
                    confidence=0.9,
                    bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10),
                )
            ]

    detector = DummyDetector()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    results = detector.detect(frame)

    assert detector.device == "cpu"
    assert len(results) == 1
    assert results[0].class_name == "person"
