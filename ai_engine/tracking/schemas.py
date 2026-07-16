"""
Tracking result schemas.

Pure data structures — no tracking-library imports here, mirroring
the separation already used in ai_engine/detection/schemas.py.
"""

from __future__ import annotations

from pydantic import BaseModel


class TrajectoryPoint(BaseModel):
    """A single (time, position) sample of a tracked object's path."""

    frame_index: int
    timestamp_seconds: float
    x: float
    y: float


class Trajectory(BaseModel):
    """Full movement history of one tracked object across a video."""

    track_id: int
    points: list[TrajectoryPoint] = []

    @property
    def first_seen_frame(self) -> int | None:
        return self.points[0].frame_index if self.points else None

    @property
    def last_seen_frame(self) -> int | None:
        return self.points[-1].frame_index if self.points else None

    @property
    def duration_seconds(self) -> float:
        if len(self.points) < 2:
            return 0.0
        return self.points[-1].timestamp_seconds - self.points[0].timestamp_seconds


class TrackingResult(BaseModel):
    """Aggregate result of tracking (on top of detection) an entire video."""

    source: str
    output_video_path: str | None
    total_frames_processed: int
    unique_track_count: int
    trajectories: dict[int, Trajectory]
    processing_time_seconds: float
    average_fps: float
