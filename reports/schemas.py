"""
Analytics report schema.

`AnalyticsReport` is purely an assembly of data already produced
elsewhere — `VideoProcessingResult` (ai_engine), `OccupancySnapshot`/
`LineCrossingCounts`/`AnalyticsEvent`/`TrackSummary` (analytics) — into
one structure that the format-specific writers (json/csv/excel/pdf)
render. Nothing in this module computes analytics; see
`reports.report_builder.build_report()` for how it's assembled.
"""

from __future__ import annotations

from pydantic import BaseModel

from ai_engine.detection.schemas import VideoProcessingResult
from analytics.schemas import AnalyticsEvent, LineCrossingCounts, OccupancySnapshot, TrackSummary


class AnalyticsReport(BaseModel):
    """Everything needed to render a PDF/Excel/CSV/JSON analytics report for one processing run."""

    generated_at: str
    source: str

    # Straight from VideoProcessingResult — not recomputed.
    total_frames_processed: int
    total_detections: int
    average_confidence: float
    processing_time_seconds: float
    average_fps: float

    # Tracking-level summary.
    unique_people: int
    active_tracks_at_end: int

    # From AnalyticsEngine.snapshot() / .line_counts() / .events — only
    # populated when an AnalyticsEngine was used for this run.
    occupancy: OccupancySnapshot | None = None
    line_crossings: dict[str, LineCrossingCounts] = {}
    events: list[AnalyticsEvent] = []
    track_summaries: list[TrackSummary] = []

    heatmap_image_path: str | None = None


__all__ = ["AnalyticsReport", "VideoProcessingResult"]
