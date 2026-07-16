"""
Report builder.

Assembles an `AnalyticsReport` purely from data structures that
already exist by the time a `VideoProcessor.process()` run finishes:
`VideoProcessingResult`, `TrajectoryStore`, and (if used) an
`AnalyticsEngine`. This module performs no per-frame analytics of its
own — it calls `analytics.track_history.build_track_summary()` (the
same function `AnalyticsEngine.export_track_history()` uses) and reads
already-accumulated snapshots/counters/events, exactly the "reuse
existing analytics outputs, don't duplicate computations" requirement.
"""

from __future__ import annotations

import datetime as _datetime
from typing import TYPE_CHECKING

from analytics.track_history import build_track_summary
from reports.schemas import AnalyticsReport

if TYPE_CHECKING:
    from ai_engine.detection.schemas import VideoProcessingResult
    from ai_engine.tracking.trajectory_store import TrajectoryStore
    from analytics.engine import AnalyticsEngine


def _active_tracks_at_end(trajectory_store: "TrajectoryStore", total_frames_processed: int) -> int:
    """
    Falls back to this only when no `AnalyticsEngine` was used (which
    would otherwise supply `occupancy.snapshot().current_count`
    directly). Just a filter over already-accumulated trajectory
    points, not a new per-frame computation.
    """
    if total_frames_processed == 0:
        return 0
    last_frame_index = total_frames_processed - 1
    return sum(
        1
        for trajectory in trajectory_store.all_trajectories().values()
        if trajectory.last_seen_frame == last_frame_index
    )


def build_report(
    result: "VideoProcessingResult",
    trajectory_store: "TrajectoryStore",
    analytics: "AnalyticsEngine | None" = None,
    heatmap_image_path: str | None = None,
) -> AnalyticsReport:
    """Builds a complete `AnalyticsReport` for one finished processing run."""
    trajectories = trajectory_store.all_trajectories()

    if analytics is not None:
        occupancy = analytics.snapshot()
        unique_people = occupancy.total_unique_visitors
        active_tracks_at_end = occupancy.current_count
        line_crossings = analytics.line_counts()
        events = analytics.events
        track_summaries = [
            summary
            for track_id, trajectory in trajectories.items()
            if (
                summary := build_track_summary(
                    trajectory,
                    visited_zones=[report.zone_id for report in analytics.zone_reports(track_id)],
                )
            )
            is not None
        ]
    else:
        occupancy = None
        unique_people = trajectory_store.unique_track_count
        active_tracks_at_end = _active_tracks_at_end(trajectory_store, result.total_frames_processed)
        line_crossings = {}
        events = []
        track_summaries = [
            summary
            for trajectory in trajectories.values()
            if (summary := build_track_summary(trajectory, visited_zones=[])) is not None
        ]

    return AnalyticsReport(
        generated_at=_datetime.datetime.now().isoformat(timespec="seconds"),
        source=result.source,
        total_frames_processed=result.total_frames_processed,
        total_detections=result.total_detections,
        average_confidence=result.average_confidence,
        processing_time_seconds=result.processing_time_seconds,
        average_fps=result.average_fps,
        unique_people=unique_people,
        active_tracks_at_end=active_tracks_at_end,
        occupancy=occupancy,
        line_crossings=line_crossings,
        events=events,
        track_summaries=track_summaries,
        heatmap_image_path=heatmap_image_path,
    )
