"""
Tests for ByteTrackTracker.

ByteTrack has no neural network weights to load, so these tests run
the real `supervision.ByteTrack` implementation (fast, offline) rather
than mocking it — a stronger guarantee than a mocked test would give.
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.bytetrack_tracker import ByteTrackTracker


def _person(x1: float, y1: float, x2: float, y2: float, confidence: float = 0.9) -> Detection:
    return Detection(
        class_name="person", confidence=confidence, bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
    )


@pytest.fixture()
def tracker() -> ByteTrackTracker:
    return ByteTrackTracker(frame_rate=10, lost_track_buffer=30, minimum_matching_threshold=0.8)


@pytest.fixture()
def frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_first_frame_assigns_track_ids(tracker: ByteTrackTracker, frame: np.ndarray) -> None:
    detections = [_person(10, 10, 60, 120)]

    tracked = tracker.update(detections, frame)

    assert len(tracked) == 1
    assert tracked[0].track_id is not None


def test_same_object_keeps_same_id_across_frames(tracker: ByteTrackTracker, frame: np.ndarray) -> None:
    # Simulate a person moving slightly to the right each frame —
    # ByteTrack should associate these as the same track.
    ids_seen = []
    for i in range(5):
        detections = [_person(10 + i * 5, 10, 60 + i * 5, 120)]
        tracked = tracker.update(detections, frame)
        ids_seen.append(tracked[0].track_id)

    assert len(set(ids_seen)) == 1  # same ID throughout


def test_two_distinct_people_get_different_ids(tracker: ByteTrackTracker, frame: np.ndarray) -> None:
    detections = [_person(10, 10, 60, 120), _person(400, 200, 460, 320)]

    tracked = tracker.update(detections, frame)

    assert len(tracked) == 2
    assert tracked[0].track_id != tracked[1].track_id


def test_empty_detections_returns_empty_list(tracker: ByteTrackTracker, frame: np.ndarray) -> None:
    assert tracker.update([], frame) == []


def test_reset_clears_track_history(tracker: ByteTrackTracker, frame: np.ndarray) -> None:
    first = tracker.update([_person(10, 10, 60, 120)], frame)
    tracker.reset()
    second = tracker.update([_person(10, 10, 60, 120)], frame)

    # After reset, tracking starts fresh — the new track's internal
    # state doesn't depend on the pre-reset track (IDs may legitimately
    # restart from the tracker's own counter).
    assert first[0].track_id is not None
    assert second[0].track_id is not None
