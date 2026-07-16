"""
API v1 router aggregator.

Every v1 endpoint module (health, and later: videos, analytics,
heatmaps, zones, reports, auth) registers itself here. Nothing outside
this file needs to know the individual module names, and versioning
is handled by mounting this whole router under /api/v1 in the app
factory — a future /api/v2 would be a sibling package, not a rewrite.
"""

from __future__ import annotations

from fastapi import APIRouter

from backend.api.v1 import health

api_v1_router = APIRouter()

api_v1_router.include_router(health.router)
