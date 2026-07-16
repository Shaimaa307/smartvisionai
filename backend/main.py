"""
ASGI entrypoint.

Kept deliberately thin: all real setup lives in
`backend/core/app_factory.py`. This module only exists so
`uvicorn backend.main:app` (and later, the Docker CMD) has something
to point at.
"""

from __future__ import annotations

from backend.core.app_factory import create_app

app = create_app()
