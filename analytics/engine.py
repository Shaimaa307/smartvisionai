"""
Analytics engine.

Single entry point tying together heatmap accumulation, zone
analytics, line-crossing counting, occupancy tracking, and track-
lifecycle event detection — each an independently testable,
single-responsibility collaborator, wired together here via plain
constructor injection (SOLID: this class only orchestrates, it doesn't
implement any of the analytics logic itself).

Consumes only `ai_engine.detection.schemas.Detection` objects (with a
`track_id` already populated by whichever tracker produced them) plus
plain frame indices/timestamps. Never imports YOLO, ByteTrack, or
DeepSORT — the same "depend on the interface, not the implementation"
boundary already used between `VideoProcessor` and
`BaseDetector`/`BaseTracker`.

Everything here is incremental: `update()` does O(active tracks) work
per call, never rescans trajectory history. The one exception is
`export_track_history()`, which is explicitly an on-demand action, not
part of the per-frame path.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ai_engine.detection.schemas import Detection
from analytics.events import TrackLifecycleDetector
from analytics.heatmap import HeatmapAccumulator
from analytics.line_counter import LineCrossingCounter
from analytics.occupancy import OccupancyTracker
from analytics.schemas import (
    AnalyticsEvent,
    CountingLine,
    LineCrossingCounts,
    OccupancySnapshot,
    Zone,
    ZoneReport,
)
from analytics.track_history import export_track_history_json
from analytics.zones import ZoneAnalyzer

if TYPE_CHECKING:
    from ai_engine.tracking.trajectory_store import TrajectoryStore


class AnalyticsEngine:
    """Runs zone, line-crossing, occupancy, heatmap, and event analytics over tracked detections."""

    def __init__(
        self,
        zones: list[Zone] | None = None,
        lines: list[CountingLine] | None = None,
        heatmap_enabled: bool = False,
        heatmap_alpha: float = 0.45,
        heatmap_colormap: str = "JET",
        heatmap_grid_downscale: int = 8,
        heatmap_decay: float = 1.0,
    ) -> None:
        self._zone_analyzer = ZoneAnalyzer(zones or [])
        self._line_counter = LineCrossingCounter(lines or [])
        self._occupancy = OccupancyTracker()
        self._lifecycle = TrackLifecycleDetector()
        self._heatmap_enabled = heatmap_enabled
        self._heatmap = HeatmapAccumulator(
            alpha=heatmap_alpha,
            colormap=heatmap_colormap,
            grid_downscale=heatmap_grid_downscale,
            decay=heatmap_decay,
        )
        self._events: list[AnalyticsEvent] = []

    @property
    def zones(self) -> list[Zone]:
        return self._zone_analyzer.zones

    @property
    def lines(self) -> list[CountingLine]:
        return self._line_counter.lines

    @property
    def events(self) -> list[AnalyticsEvent]:
        return list(self._events)

    @property
    def heatmap_enabled(self) -> bool:
        return self._heatmap_enabled

    @heatmap_enabled.setter
    def heatmap_enabled(self, value: bool) -> None:
        self._heatmap_enabled = value

    def reset(self, frame_width: int, frame_height: int) -> None:
        """Clears all accumulated state for a new video run (mirrors `BaseTracker.reset()`)."""
        self._zone_analyzer.reset()
        self._line_counter.reset()
        self._occupancy.reset()
        self._lifecycle.reset()
        self._events.clear()
        if self._heatmap_enabled:
            self._heatmap.configure(frame_width, frame_height)

    def update(
        self, detections: list[Detection], frame_index: int, timestamp: float
    ) -> list[AnalyticsEvent]:
        """
        Advances every analytics collaborator by one frame and returns
        the events generated this frame (also appended to `.events`).
        Only detections carrying a `track_id` participate — analytics
        is inherently a tracking-layer consumer.
        """
        new_events: list[AnalyticsEvent] = []
        active_track_ids: set[int] = set()

        for detection in detections:
            if detection.track_id is None:
                continue

            track_id = detection.track_id
            active_track_ids.add(track_id)
            x, y = detection.bbox.center

            if self._heatmap_enabled:
                self._heatmap.record_point(x, y)

            for event_type, zone_id in self._zone_analyzer.update(track_id, x, y, timestamp):
                new_events.append(
                    AnalyticsEvent(
                        event_type=event_type,
                        frame_index=frame_index,
                        timestamp_seconds=timestamp,
                        track_id=track_id,
                        zone_id=zone_id,
                    )
                )

            for line_id in self._line_counter.update(track_id, x, y):
                new_events.append(
                    AnalyticsEvent(
                        event_type="line_crossed",
                        frame_index=frame_index,
                        timestamp_seconds=timestamp,
                        track_id=track_id,
                        line_id=line_id,
                    )
                )

        lifecycle_events = self._lifecycle.update(active_track_ids, frame_index, timestamp)
        new_events.extend(lifecycle_events)

        # Bound memory: drop transient per-track bookkeeping (last
        # zone timestamp, last line side) for tracks that just went
        # missing. Accumulated ZoneReports are kept — they're still
        # needed for track-history export.
        for event in lifecycle_events:
            if event.event_type == "track_lost" and event.track_id is not None:
                self._zone_analyzer.remove_track(event.track_id)
                self._line_counter.remove_track(event.track_id)

        self._occupancy.update(active_track_ids, self._zone_analyzer.zone_occupancy())
        self._events.extend(new_events)
        return new_events

    def snapshot(self) -> OccupancySnapshot:
        return self._occupancy.snapshot()

    def line_counts(self) -> dict[str, LineCrossingCounts]:
        return self._line_counter.counts()

    def zone_reports(self, track_id: int) -> list[ZoneReport]:
        return self._zone_analyzer.track_reports(track_id)

    def current_zones(self, track_id: int) -> list[str]:
        return self._zone_analyzer.current_zones(track_id)

    def overlay_heatmap(self, frame: np.ndarray) -> np.ndarray:
        """No-op (returns `frame` unchanged) when the heatmap is disabled."""
        if not self._heatmap_enabled:
            return frame
        return self._heatmap.overlay(frame)

    def render_heatmap_image(self) -> np.ndarray | None:
        """
        Returns a standalone heatmap visualization (density overlaid on
        a plain neutral background, same size as the processed video)
        for reports/exports — `None` if the heatmap is disabled or has
        no recorded points yet. Reuses `overlay_heatmap()` (and
        therefore the exact same accumulated density) rather than
        recomputing anything.
        """
        if not self._heatmap_enabled or not self._heatmap.has_data:
            return None

        width, height = self._heatmap.frame_size
        if width <= 0 or height <= 0:
            return None

        background = np.full((height, width, 3), 30, dtype=np.uint8)
        return self._heatmap.overlay(background)

    def export_track_history(
        self, trajectory_store: "TrajectoryStore", output_path: Path | None = None
    ) -> str:
        """Builds a `TrackSummary` for every track and returns it as a JSON string (optionally also writing it to disk)."""
        trajectories = trajectory_store.all_trajectories()
        visited_zones_by_track = {
            track_id: [report.zone_id for report in self._zone_analyzer.track_reports(track_id)]
            for track_id in trajectories
        }
        return export_track_history_json(trajectories, visited_zones_by_track, output_path)
