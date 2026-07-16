"""
Tests for DeepSortTracker.

The real `deep_sort_realtime.DeepSort` loads a MobileNet appearance
embedder that takes ~60s to initialize even on CPU-only, offline
runs — far too slow for a unit test suite. We mock the underlying
engine here to verify our own adapter logic (bbox format conversion,
confirmed-track filtering, structured output) quickly; ByteTrack's
tests cover a real, un-mocked tracking run since it has no such cost.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.deepsort_tracker import DeepSortTracker


class _FakeTrack:
    def __init__(self, track_id: int, ltrb: tuple[float, float, float, float], confirmed: bool, conf: float = 0.8) -> None:
        self.track_id = track_id
        self._ltrb = ltrb
        self._confirmed = confirmed
        self._conf = conf

    def is_confirmed(self) -> bool:
        return self._confirmed

    def to_ltrb(self):
        return self._ltrb

    def get_det_conf(self):
        return self._conf


@pytest.fixture()
def mock_deepsort():
    with patch("deep_sort_realtime.deepsort_tracker.DeepSort") as mock_cls:
        mock_engine = MagicMock()
        mock_cls.return_value = mock_engine
        yield mock_engine


def test_update_returns_confirmed_tracks_with_ids(mock_deepsort) -> None:
    mock_deepsort.update_tracks.return_value = [
        _FakeTrack(track_id=1, ltrb=(10, 10, 60, 120), confirmed=True),
    ]

    tracker = DeepSortTracker()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [Detection(class_name="person", confidence=0.9, bbox=BoundingBox(x1=10, y1=10, x2=60, y2=120))]

    results = tracker.update(detections, frame)

    assert len(results) == 1
    assert results[0].track_id == 1
    assert results[0].bbox.x1 == 10.0


def test_unconfirmed_tracks_are_filtered_out(mock_deepsort) -> None:
    mock_deepsort.update_tracks.return_value = [
        _FakeTrack(track_id=1, ltrb=(10, 10, 60, 120), confirmed=False),
    ]

    tracker = DeepSortTracker()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    results = tracker.update([], frame)

    assert results == []


def test_reset_rebuilds_the_underlying_engine(mock_deepsort) -> None:
    with patch("deep_sort_realtime.deepsort_tracker.DeepSort") as mock_cls:
        mock_cls.return_value = MagicMock()
        tracker = DeepSortTracker()
        call_count_before = mock_cls.call_count

        tracker.reset()

        assert mock_cls.call_count == call_count_before + 1
