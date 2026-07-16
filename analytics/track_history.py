"""
Track history export.

Derives a `TrackSummary` per track directly from the trajectory points
already accumulated by `ai_engine.tracking.trajectory_store.TrajectoryStore`
— no parallel position bookkeeping is kept here. Summaries are only
computed on demand (export time), not per frame, so this adds zero
per-frame cost.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from analytics.schemas import TrackSummary

if TYPE_CHECKING:
    from ai_engine.tracking.schemas import Trajectory

_COMPASS_DIRECTIONS = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]


def _direction_label(dx: float, dy: float) -> str:
    """
    8-point compass label for overall displacement. Image coordinates
    (y grows downward), so a positive dy is treated as "south" (down
    the frame) — this describes on-screen movement direction, not
    real-world compass heading.
    """
    if dx == 0 and dy == 0:
        return "stationary"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    index = round(angle / 45) % 8
    return _COMPASS_DIRECTIONS[index]


def _quality_score(trajectory: "Trajectory") -> float:
    """
    Cheap proxy for track continuity: the fraction of the track's
    frame span that actually has a recorded point. A track detected
    on every single frame between its first and last sighting scores
    1.0; one with gaps (occlusion, brief detector/tracker misses)
    scores proportionally lower.
    """
    first_frame = trajectory.first_seen_frame
    last_frame = trajectory.last_seen_frame
    if first_frame is None or last_frame is None:
        return 0.0

    expected_points = (last_frame - first_frame) + 1
    if expected_points <= 0:
        return 1.0
    return min(1.0, len(trajectory.points) / expected_points)


def build_track_summary(trajectory: "Trajectory", visited_zones: list[str]) -> TrackSummary | None:
    """Returns None for a trajectory with fewer than 2 points (nothing to summarize yet)."""
    if len(trajectory.points) < 2:
        return None

    first, last = trajectory.points[0], trajectory.points[-1]
    duration = max(1e-9, last.timestamp_seconds - first.timestamp_seconds)
    distance = math.dist((first.x, first.y), (last.x, last.y))

    return TrackSummary(
        track_id=trajectory.track_id,
        start_time=first.timestamp_seconds,
        end_time=last.timestamp_seconds,
        duration_seconds=last.timestamp_seconds - first.timestamp_seconds,
        average_speed_px_per_second=distance / duration,
        visited_zones=visited_zones,
        direction=_direction_label(last.x - first.x, last.y - first.y),
        track_quality_score=_quality_score(trajectory),
    )


def export_track_history_json(
    trajectories: dict[int, "Trajectory"],
    visited_zones_by_track: dict[int, list[str]] | None = None,
    output_path: Path | None = None,
) -> str:
    """
    Builds a `TrackSummary` for every trajectory with enough history to
    summarize, serializes the whole set to a JSON string, and
    optionally writes it to `output_path`.
    """
    visited_zones_by_track = visited_zones_by_track or {}
    summaries = []
    for track_id, trajectory in sorted(trajectories.items()):
        summary = build_track_summary(trajectory, visited_zones_by_track.get(track_id, []))
        if summary is not None:
            summaries.append(summary.model_dump())

    payload = json.dumps({"tracks": summaries}, indent=2)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    return payload
