"""
Analytics engine factory.

Builds a configured `AnalyticsEngine` from `settings.analytics` (zones
and lines loaded from the configured JSON file), so callers depend
only on `AnalyticsEngine` and never touch config loading themselves —
mirrors `ai_engine.tracking.tracker_factory.create_tracker`.
"""

from __future__ import annotations

from analytics.config_loader import load_zones_and_lines
from analytics.engine import AnalyticsEngine
from config.settings import settings


def create_analytics_engine() -> AnalyticsEngine:
    """Builds the configured `AnalyticsEngine`, loading zones/lines from `settings.analytics.zones_config_path`."""
    zones, lines = load_zones_and_lines(settings.analytics.zones_config_path)

    return AnalyticsEngine(
        zones=zones,
        lines=lines,
        heatmap_enabled=settings.analytics.heatmap_enabled,
        heatmap_alpha=settings.analytics.heatmap_alpha,
        heatmap_colormap=settings.analytics.heatmap_colormap,
        heatmap_grid_downscale=settings.analytics.heatmap_grid_downscale,
        heatmap_decay=settings.analytics.heatmap_decay,
    )
