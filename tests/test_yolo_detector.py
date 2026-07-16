"""
Tests for YOLODetector.

Ultralytics/YOLO is mocked out entirely so these tests run offline and
fast, and verify our own logic (thresholds from settings, structured
output, device resolution) rather than the third-party library.
End-to-end verification against a real model happens separately via
scripts/verify_detection.py against an actual video.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ai_engine.detection.yolo_detector import YOLODetector


class _FakeBox:
    """Mimics a single ultralytics.engine.results.Boxes row."""

    def __init__(self, xyxy: list[float], conf: float) -> None:
        self.xyxy = [MagicMock(tolist=lambda: xyxy)]
        self.conf = [conf]


def _make_fake_yolo_result(boxes: list[_FakeBox]) -> MagicMock:
    result = MagicMock()
    result.boxes = boxes
    return result


@pytest.fixture()
def mock_ultralytics_yolo():
    with (
        patch("ai_engine.detection.yolo_detector.resolve_weights_path") as mock_resolve,
        patch("ultralytics.YOLO") as mock_yolo_cls,
    ):
        mock_resolve.return_value = "fake_weights.pt"
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model
        yield mock_model


def test_detect_returns_structured_person_detections(mock_ultralytics_yolo) -> None:
    fake_boxes = [_FakeBox(xyxy=[10.0, 20.0, 110.0, 220.0], conf=0.87)]
    mock_ultralytics_yolo.predict.return_value = [_make_fake_yolo_result(fake_boxes)]

    detector = YOLODetector(device="cpu")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detections = detector.detect(frame)

    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_name == "person"
    assert detection.confidence == pytest.approx(0.87)
    assert detection.bbox.x1 == 10.0
    assert detection.bbox.y2 == 220.0


def test_detect_returns_empty_list_when_no_boxes(mock_ultralytics_yolo) -> None:
    mock_ultralytics_yolo.predict.return_value = [_make_fake_yolo_result([])]

    detector = YOLODetector(device="cpu")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert detector.detect(frame) == []


def test_confidence_threshold_defaults_from_settings(mock_ultralytics_yolo) -> None:
    from config.settings import settings

    detector = YOLODetector(device="cpu")

    assert detector._confidence_threshold == settings.yolo.confidence_threshold


def test_explicit_confidence_threshold_overrides_settings(mock_ultralytics_yolo) -> None:
    detector = YOLODetector(device="cpu", confidence_threshold=0.9)

    assert detector._confidence_threshold == 0.9


def test_device_property_reflects_requested_device(mock_ultralytics_yolo) -> None:
    detector = YOLODetector(device="cpu")

    assert detector.device == "cpu"


def test_predict_is_called_with_person_class_only(mock_ultralytics_yolo) -> None:
    mock_ultralytics_yolo.predict.return_value = [_make_fake_yolo_result([])]
    detector = YOLODetector(device="cpu")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detector.detect(frame)

    _, kwargs = mock_ultralytics_yolo.predict.call_args
    assert kwargs["classes"] == [0]  # COCO person class id
