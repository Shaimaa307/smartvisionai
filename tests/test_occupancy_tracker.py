"""Tests for OccupancyTracker."""

from __future__ import annotations

from analytics.occupancy import OccupancyTracker


def test_snapshot_before_any_update_is_all_zero() -> None:
    tracker = OccupancyTracker()
    snapshot = tracker.snapshot()

    assert snapshot.current_count == 0
    assert snapshot.peak_occupancy == 0
    assert snapshot.average_occupancy == 0.0
    assert snapshot.total_unique_visitors == 0


def test_current_count_reflects_latest_update() -> None:
    tracker = OccupancyTracker()
    tracker.update({1, 2, 3})

    assert tracker.snapshot().current_count == 3


def test_peak_occupancy_tracks_the_maximum_seen() -> None:
    tracker = OccupancyTracker()
    tracker.update({1, 2, 3})
    tracker.update({1})
    tracker.update({1, 2})

    assert tracker.snapshot().peak_occupancy == 3


def test_average_occupancy_is_computed_incrementally() -> None:
    tracker = OccupancyTracker()
    tracker.update({1, 2})  # count 2
    tracker.update(set())  # count 0
    tracker.update({1})  # count 1

    assert tracker.snapshot().average_occupancy == 1.0


def test_total_unique_visitors_counts_distinct_ids_over_time() -> None:
    tracker = OccupancyTracker()
    tracker.update({1, 2})
    tracker.update({2, 3})
    tracker.update({4})

    assert tracker.snapshot().total_unique_visitors == 4


def test_zone_occupancy_is_forwarded_to_snapshot() -> None:
    tracker = OccupancyTracker()
    tracker.update({1, 2}, zone_occupancy={"a": 1, "b": 1})

    assert tracker.snapshot().zone_occupancy == {"a": 1, "b": 1}


def test_reset_clears_all_statistics() -> None:
    tracker = OccupancyTracker()
    tracker.update({1, 2, 3})
    tracker.reset()

    snapshot = tracker.snapshot()
    assert snapshot.current_count == 0
    assert snapshot.peak_occupancy == 0
    assert snapshot.total_unique_visitors == 0
