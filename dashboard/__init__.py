"""
Interactive dashboard.

A Streamlit UI (`dashboard/app.py`, run via `streamlit run
dashboard/app.py`) built entirely on top of the existing
`VideoProcessor`/`AnalyticsEngine`/`TrajectoryStore` outputs —
`dashboard/live_session.py` is the only new logic, and it's purely a
thread-safe adapter, not a duplicate analytics implementation.
"""

from __future__ import annotations

from dashboard.live_session import LiveSession

__all__ = ["LiveSession"]
