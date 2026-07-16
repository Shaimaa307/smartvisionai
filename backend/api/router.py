"""
Top-level API router.

Owns URL versioning. The app factory only ever mounts this single
router — it doesn't know or care how many API versions exist behind
it. Adding /api/v2 later means adding a sibling `backend/api/v2/`
package and one more `include_router` line here, nothing else changes.
"""

from __future__ import annotations

from fastapi import APIRouter

from backend.api.v1.router import api_v1_router

api_router = APIRouter()

api_router.include_router(api_v1_router, prefix="/api/v1")
