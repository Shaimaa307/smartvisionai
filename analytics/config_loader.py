"""
Zones/lines configuration loading.

Reads `settings.analytics.zones_config_path` (a small JSON file — see
`config/zones.json` for the shipped example) into `Zone`/`CountingLine`
objects. Missing or malformed config is never fatal: analytics is
opt-in already (`settings.analytics.enabled`), so a bad config file
just means zero zones/lines rather than a crash, consistent with how
`DatasetLocator`/`weights_manager` handle missing resources elsewhere
in this project.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from analytics.schemas import CountingLine, Zone

logger = logging.getLogger(__name__)


def load_zones_and_lines(config_path: Path) -> tuple[list[Zone], list[CountingLine]]:
    if not config_path.exists():
        logger.info("No zones/lines config found at %s — starting with none configured.", config_path)
        return [], []

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        zones = [Zone(**zone) for zone in raw.get("zones", [])]
        lines = [CountingLine(**line) for line in raw.get("lines", [])]
    except Exception:
        logger.exception(
            "Failed to parse zones/lines config at %s — starting with none configured.", config_path
        )
        return [], []

    logger.info("Loaded %d zone(s) and %d counting line(s) from %s", len(zones), len(lines), config_path)
    return zones, lines
