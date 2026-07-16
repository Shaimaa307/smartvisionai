"""
Zone analytics.

Tracks, incrementally, which polygonal zones each track is currently
inside, how long it has spent in each, and how many times it has
entered. Supports any number of overlapping zones (a track can be
"inside" more than one zone at once — e.g. a nested checkout area
within a wider store-floor zone).

Point-in-polygon uses `cv2.pointPolygonTest`, already a project
dependency (no new library needed) and implemented natively (fast).
"""

from __future__ import annotations

import cv2
import numpy as np

from analytics.schemas import Zone, ZoneReport


class ZoneAnalyzer:
    """Maintains per-track, per-zone dwell time / visit / entry-exit state."""

    def __init__(self, zones: list[Zone]) -> None:
        self._zones = zones
        self._polygons = {
            zone.id: np.array(zone.polygon, dtype=np.float32) for zone in zones
        }
        # (track_id, zone_id) -> ZoneReport
        self._reports: dict[tuple[int, str], ZoneReport] = {}
        # track_id -> last update timestamp seen (for incremental dwell-time accumulation)
        self._last_timestamp: dict[int, float] = {}

    @property
    def zones(self) -> list[Zone]:
        return self._zones

    def reset(self) -> None:
        self._reports.clear()
        self._last_timestamp.clear()

    def _contains(self, zone_id: str, x: float, y: float) -> bool:
        polygon = self._polygons[zone_id]
        return cv2.pointPolygonTest(polygon, (float(x), float(y)), measureDist=False) >= 0

    def update(self, track_id: int, x: float, y: float, timestamp: float) -> list[tuple[str, str]]:
        """
        Advances zone membership for one track by one position sample.
        Returns a list of `(event_type, zone_id)` tuples — "zone_entered"
        or "zone_exited" — for any zone whose membership changed this call.
        """
        events: list[tuple[str, str]] = []
        previous_timestamp = self._last_timestamp.get(track_id, timestamp)
        delta = max(0.0, timestamp - previous_timestamp)

        for zone in self._zones:
            key = (track_id, zone.id)
            report = self._reports.get(key)
            inside_now = self._contains(zone.id, x, y)

            if report is None:
                if not inside_now:
                    continue
                report = ZoneReport(zone_id=zone.id)
                self._reports[key] = report

            if inside_now and not report.currently_inside:
                report.currently_inside = True
                report.entry_time = timestamp
                report.visit_count += 1
                events.append(("zone_entered", zone.id))
            elif inside_now and report.currently_inside:
                report.total_time_seconds += delta
            elif not inside_now and report.currently_inside:
                report.currently_inside = False
                report.exit_time = timestamp
                events.append(("zone_exited", zone.id))

        self._last_timestamp[track_id] = timestamp
        return events

    def remove_track(self, track_id: int) -> None:
        """Call when a track is permanently lost, to bound memory growth."""
        self._last_timestamp.pop(track_id, None)

    def track_reports(self, track_id: int) -> list[ZoneReport]:
        return [report for (tid, _), report in self._reports.items() if tid == track_id]

    def current_zones(self, track_id: int) -> list[str]:
        return [
            zone_id
            for (tid, zone_id), report in self._reports.items()
            if tid == track_id and report.currently_inside
        ]

    def zone_occupancy(self) -> dict[str, int]:
        """Number of distinct tracks currently inside each zone."""
        counts = {zone.id: 0 for zone in self._zones}
        for (_, zone_id), report in self._reports.items():
            if report.currently_inside:
                counts[zone_id] = counts.get(zone_id, 0) + 1
        return counts
