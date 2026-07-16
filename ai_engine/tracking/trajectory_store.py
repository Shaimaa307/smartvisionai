"""
Trajectory store.

Accumulates each track's position history over the course of a video.
Kept separate from the trackers themselves (which only care about
frame-to-frame association) so this same store can later be reused by
the analytics engine (Phase 5) for dwell time, zone visits, and path
visualization without duplicating bookkeeping logic.
"""

from __future__ import annotations

from ai_engine.tracking.schemas import Trajectory, TrajectoryPoint


class TrajectoryStore:
    """Accumulates per-track position history for a single video run."""

    def __init__(self) -> None:
        self._trajectories: dict[int, Trajectory] = {}

    def record(self, track_id: int, frame_index: int, timestamp_seconds: float, x: float, y: float) -> None:
        if track_id not in self._trajectories:
            self._trajectories[track_id] = Trajectory(track_id=track_id)

        self._trajectories[track_id].points.append(
            TrajectoryPoint(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                x=x,
                y=y,
            )
        )

    def get(self, track_id: int) -> Trajectory | None:
        return self._trajectories.get(track_id)

    def all_trajectories(self) -> dict[int, Trajectory]:
        return dict(self._trajectories)

    @property
    def unique_track_count(self) -> int:
        return len(self._trajectories)

    def reset(self) -> None:
        self._trajectories.clear()
