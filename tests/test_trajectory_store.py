"""
Tests for TrajectoryStore.
"""

from __future__ import annotations

from ai_engine.tracking.trajectory_store import TrajectoryStore


def test_record_creates_new_trajectory_for_unseen_track() -> None:
    store = TrajectoryStore()

    store.record(track_id=1, frame_index=0, timestamp_seconds=0.0, x=10.0, y=20.0)

    trajectory = store.get(1)
    assert trajectory is not None
    assert len(trajectory.points) == 1
    assert trajectory.points[0].x == 10.0


def test_record_appends_to_existing_trajectory() -> None:
    store = TrajectoryStore()

    store.record(track_id=1, frame_index=0, timestamp_seconds=0.0, x=10.0, y=20.0)
    store.record(track_id=1, frame_index=1, timestamp_seconds=0.1, x=15.0, y=22.0)

    trajectory = store.get(1)
    assert len(trajectory.points) == 2
    assert trajectory.last_seen_frame == 1


def test_multiple_tracks_are_kept_independent() -> None:
    store = TrajectoryStore()

    store.record(track_id=1, frame_index=0, timestamp_seconds=0.0, x=10.0, y=20.0)
    store.record(track_id=2, frame_index=0, timestamp_seconds=0.0, x=99.0, y=88.0)

    assert store.unique_track_count == 2
    assert store.get(1).points[0].x == 10.0
    assert store.get(2).points[0].x == 99.0


def test_get_unknown_track_returns_none() -> None:
    store = TrajectoryStore()
    assert store.get(999) is None


def test_reset_clears_all_trajectories() -> None:
    store = TrajectoryStore()
    store.record(track_id=1, frame_index=0, timestamp_seconds=0.0, x=1.0, y=1.0)

    store.reset()

    assert store.unique_track_count == 0
    assert store.get(1) is None


def test_duration_seconds_computed_from_first_and_last_point() -> None:
    store = TrajectoryStore()
    store.record(track_id=1, frame_index=0, timestamp_seconds=1.0, x=0.0, y=0.0)
    store.record(track_id=1, frame_index=10, timestamp_seconds=2.5, x=5.0, y=5.0)

    assert store.get(1).duration_seconds == 1.5
