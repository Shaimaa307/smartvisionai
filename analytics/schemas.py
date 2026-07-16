"""
Analytics result schemas.

Pure data structures — mirrors the separation already used in
ai_engine/detection/schemas.py and ai_engine/tracking/schemas.py.
Nothing here imports OpenCV, YOLO, or any tracker; this module only
ever consumes `ai_engine.detection.schemas.Detection` (the common
output type every tracker already produces).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EventType = Literal[
    "zone_entered",
    "zone_exited",
    "line_crossed",
    "track_created",
    "track_lost",
    "track_reidentified",
]


class Zone(BaseModel):
    """A named polygonal region of interest, in frame pixel coordinates."""

    id: str
    name: str
    polygon: list[tuple[float, float]] = Field(min_length=3)


class CountingLine(BaseModel):
    """A virtual line segment used for directional crossing counts."""

    id: str
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    # Human-readable labels for each crossing direction, purely for
    # reporting — which physical direction is "positive" depends on
    # the line's start->end orientation (see line_counter.py).
    positive_direction_name: str = "in"
    negative_direction_name: str = "out"


class ZoneVisit(BaseModel):
    """One completed (or in-progress) visit of a track to a zone."""

    zone_id: str
    entry_time: float
    exit_time: float | None = None  # None while the track is still inside


class ZoneReport(BaseModel):
    """Per-track, per-zone accumulated statistics."""

    zone_id: str
    total_time_seconds: float = 0.0
    visit_count: int = 0
    entry_time: float | None = None  # most recent entry
    exit_time: float | None = None  # most recent exit (None if currently inside)
    currently_inside: bool = False


class LineCrossingCounts(BaseModel):
    """Running totals for one counting line."""

    line_id: str
    line_name: str
    entering: int = 0
    exiting: int = 0

    @property
    def total(self) -> int:
        return self.entering + self.exiting


class OccupancySnapshot(BaseModel):
    """Point-in-time occupancy statistics."""

    current_count: int
    peak_occupancy: int
    average_occupancy: float
    total_unique_visitors: int
    zone_occupancy: dict[str, int] = {}


class TrackSummary(BaseModel):
    """Full exportable history/stats for a single completed or in-progress track."""

    track_id: int
    start_time: float
    end_time: float
    duration_seconds: float
    average_speed_px_per_second: float
    visited_zones: list[str]
    direction: str
    track_quality_score: float = Field(ge=0.0, le=1.0)


class AnalyticsEvent(BaseModel):
    """A single lightweight structured event emitted by the analytics engine."""

    event_type: EventType
    frame_index: int
    timestamp_seconds: float
    track_id: int | None = None
    zone_id: str | None = None
    line_id: str | None = None
    metadata: dict[str, str] = {}
