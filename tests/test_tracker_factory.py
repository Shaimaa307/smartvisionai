"""
Tests for create_tracker() — the tracker factory.
"""

from __future__ import annotations

import pytest

from ai_engine.tracking.bytetrack_tracker import ByteTrackTracker
from ai_engine.tracking.deepsort_tracker import DeepSortTracker
from ai_engine.tracking.tracker_factory import create_tracker


def test_create_tracker_returns_bytetrack_by_default() -> None:
    # settings.tracker.algorithm defaults to "bytetrack"
    tracker = create_tracker()
    assert isinstance(tracker, ByteTrackTracker)


def test_create_tracker_returns_bytetrack_when_explicit() -> None:
    tracker = create_tracker("bytetrack")
    assert isinstance(tracker, ByteTrackTracker)


def test_create_tracker_returns_deepsort_when_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock, patch

    with patch("deep_sort_realtime.deepsort_tracker.DeepSort") as mock_cls:
        mock_cls.return_value = MagicMock()
        tracker = create_tracker("deepsort")
        assert isinstance(tracker, DeepSortTracker)


def test_create_tracker_raises_on_unknown_algorithm() -> None:
    with pytest.raises(ValueError):
        create_tracker("not-a-real-tracker")
