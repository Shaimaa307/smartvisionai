"""Tests for track history summarization and JSON export."""

from __future__ import annotations

import json

from ai_engine.tracking.schemas import Trajectory, TrajectoryPoint
from analytics.track_history import build_track_summary, export_track_history_json


def _trajectory(track_id: int, points: list[tuple[int, float, float, float]]) -> Trajectory:
    return Trajectory(
        track_id=track_id,
        points=[
            TrajectoryPoint(frame_index=f, timestamp_seconds=t, x=x, y=y) for f, t, x, y in points
        ],
    )


def test_trajectory_with_fewer_than_two_points_returns_none() -> None:
    trajectory = _trajectory(1, [(0, 0.0, 10.0, 10.0)])

    assert build_track_summary(trajectory, visited_zones=[]) is None


def test_summary_computes_duration_and_speed() -> None:
    # moves 30px over 3 seconds -> 10 px/s
    trajectory = _trajectory(1, [(0, 0.0, 0.0, 0.0), (30, 3.0, 30.0, 0.0)])

    summary = build_track_summary(trajectory, visited_zones=["entrance"])

    assert summary is not None
    assert summary.track_id == 1
    assert summary.duration_seconds == 3.0
    assert summary.average_speed_px_per_second == 10.0
    assert summary.visited_zones == ["entrance"]


def test_direction_label_for_rightward_movement() -> None:
    trajectory = _trajectory(1, [(0, 0.0, 0.0, 0.0), (10, 1.0, 100.0, 0.0)])

    summary = build_track_summary(trajectory, visited_zones=[])

    assert summary.direction == "E"


def test_quality_score_is_one_for_continuous_track() -> None:
    points = [(i, float(i), float(i), 0.0) for i in range(10)]
    trajectory = _trajectory(1, points)

    summary = build_track_summary(trajectory, visited_zones=[])

    assert summary.track_quality_score == 1.0


def test_quality_score_is_reduced_by_gaps() -> None:
    # frames 0 and 10 recorded, but only 2 points for an 11-frame span
    trajectory = _trajectory(1, [(0, 0.0, 0.0, 0.0), (10, 1.0, 10.0, 0.0)])

    summary = build_track_summary(trajectory, visited_zones=[])

    assert summary.track_quality_score < 1.0


def test_export_json_produces_valid_structured_output() -> None:
    trajectories = {
        1: _trajectory(1, [(0, 0.0, 0.0, 0.0), (10, 1.0, 10.0, 0.0)]),
        2: _trajectory(2, [(0, 0.0, 0.0, 0.0)]),  # too short, should be excluded
    }

    payload = export_track_history_json(trajectories, visited_zones_by_track={1: ["a", "b"]})
    parsed = json.loads(payload)

    assert len(parsed["tracks"]) == 1
    assert parsed["tracks"][0]["track_id"] == 1
    assert parsed["tracks"][0]["visited_zones"] == ["a", "b"]


def test_export_json_writes_to_disk_when_path_given(tmp_path) -> None:
    trajectories = {1: _trajectory(1, [(0, 0.0, 0.0, 0.0), (10, 1.0, 10.0, 0.0)])}
    output_path = tmp_path / "nested" / "history.json"

    export_track_history_json(trajectories, output_path=output_path)

    assert output_path.exists()
    parsed = json.loads(output_path.read_text())
    assert len(parsed["tracks"]) == 1
