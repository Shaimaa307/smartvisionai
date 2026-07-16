"""Tests for the zones/lines JSON config loader."""

from __future__ import annotations

import json

from analytics.config_loader import load_zones_and_lines


def test_missing_config_file_returns_empty_lists(tmp_path) -> None:
    zones, lines = load_zones_and_lines(tmp_path / "does_not_exist.json")

    assert zones == []
    assert lines == []


def test_valid_config_is_parsed_into_zones_and_lines(tmp_path) -> None:
    config_path = tmp_path / "zones.json"
    config_path.write_text(
        json.dumps(
            {
                "zones": [{"id": "a", "name": "A", "polygon": [[0, 0], [10, 0], [10, 10]]}],
                "lines": [{"id": "l", "name": "L", "start": [0, 0], "end": [10, 10]}],
            }
        )
    )

    zones, lines = load_zones_and_lines(config_path)

    assert len(zones) == 1
    assert zones[0].id == "a"
    assert len(lines) == 1
    assert lines[0].id == "l"


def test_malformed_json_returns_empty_lists_instead_of_raising(tmp_path) -> None:
    config_path = tmp_path / "zones.json"
    config_path.write_text("{ not valid json ")

    zones, lines = load_zones_and_lines(config_path)

    assert zones == []
    assert lines == []


def test_shipped_default_config_loads_successfully() -> None:
    from config.settings import BASE_DIR

    zones, lines = load_zones_and_lines(BASE_DIR / "config" / "zones.json")

    assert len(zones) >= 1
    assert len(lines) >= 1
