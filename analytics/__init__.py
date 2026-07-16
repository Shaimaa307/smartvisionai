"""
Analytics engine.

A lightweight analytics layer built on top of the existing tracking
pipeline (`ai_engine.tracking`). Consumes only tracked
`ai_engine.detection.schemas.Detection` objects — never YOLO, never a
specific tracker implementation.

    from analytics.factory import create_analytics_engine
    engine = create_analytics_engine()

See `analytics/engine.py` for the main entry point (`AnalyticsEngine`)
and `config/zones.json` for the zone/counting-line configuration format.
"""

from __future__ import annotations

from analytics.engine import AnalyticsEngine
from analytics.factory import create_analytics_engine
from analytics.schemas import (
    AnalyticsEvent,
    CountingLine,
    LineCrossingCounts,
    OccupancySnapshot,
    TrackSummary,
    Zone,
    ZoneReport,
)

__all__ = [
    "AnalyticsEngine",
    "create_analytics_engine",
    "AnalyticsEvent",
    "CountingLine",
    "LineCrossingCounts",
    "OccupancySnapshot",
    "TrackSummary",
    "Zone",
    "ZoneReport",
]
