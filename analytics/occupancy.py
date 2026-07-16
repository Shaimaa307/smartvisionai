"""
Occupancy analytics.

All statistics are maintained incrementally — a running sum/count for
the average and a running max for the peak — so a snapshot is always
an O(1) read regardless of how long the video run has been going.
"""

from __future__ import annotations

from analytics.schemas import OccupancySnapshot


class OccupancyTracker:
    """Maintains real-time occupancy statistics across a video run."""

    def __init__(self) -> None:
        self._current_count = 0
        self._peak_occupancy = 0
        self._occupancy_sum = 0
        self._sample_count = 0
        self._unique_visitors: set[int] = set()
        self._zone_occupancy: dict[str, int] = {}

    def reset(self) -> None:
        self._current_count = 0
        self._peak_occupancy = 0
        self._occupancy_sum = 0
        self._sample_count = 0
        self._unique_visitors.clear()
        self._zone_occupancy.clear()

    def update(self, active_track_ids: set[int], zone_occupancy: dict[str, int] | None = None) -> None:
        """Advances all statistics by one frame's worth of active tracks."""
        self._current_count = len(active_track_ids)
        self._peak_occupancy = max(self._peak_occupancy, self._current_count)
        self._occupancy_sum += self._current_count
        self._sample_count += 1
        self._unique_visitors.update(active_track_ids)
        if zone_occupancy is not None:
            self._zone_occupancy = zone_occupancy

    def snapshot(self) -> OccupancySnapshot:
        average = (self._occupancy_sum / self._sample_count) if self._sample_count else 0.0
        return OccupancySnapshot(
            current_count=self._current_count,
            peak_occupancy=self._peak_occupancy,
            average_occupancy=average,
            total_unique_visitors=len(self._unique_visitors),
            zone_occupancy=dict(self._zone_occupancy),
        )
