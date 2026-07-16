"""
Tests for the backend skeleton built in Phase 2.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.core.app_factory import create_app


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_app_factory_returns_fastapi_app() -> None:
    app = create_app()
    assert app.title == "SmartVisionAI"


def test_health_endpoint_is_versioned_and_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"


def test_unversioned_health_path_does_not_exist(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 404
