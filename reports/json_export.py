"""JSON report export — the most direct serialization of `AnalyticsReport`."""

from __future__ import annotations

from pathlib import Path

from reports.schemas import AnalyticsReport


def export_json(report: AnalyticsReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path
