"""
Tracker factory.

Returns the tracker implementation selected by
`settings.tracker.algorithm`, so callers (the video processor, the
service layer) depend only on `BaseTracker` and never choose a
concrete class themselves.
"""

from __future__ import annotations

from ai_engine.tracking.base_tracker import BaseTracker
from config.settings import settings


def create_tracker(algorithm: str | None = None) -> BaseTracker:
    """Builds the configured tracker. Defaults to `settings.tracker.algorithm`."""
    selected = algorithm or settings.tracker.algorithm

    if selected == "bytetrack":
        from ai_engine.tracking.bytetrack_tracker import ByteTrackTracker

        return ByteTrackTracker()

    if selected == "deepsort":
        from ai_engine.tracking.deepsort_tracker import DeepSortTracker

        return DeepSortTracker()

    raise ValueError(f"Unknown tracking algorithm: {selected!r} (expected 'bytetrack' or 'deepsort')")
