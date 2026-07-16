"""
Analytics reports.

Turns an already-finished `VideoProcessor.process()` run into
downloadable reports — PDF, CSV, Excel, and JSON — built entirely from
existing outputs (`VideoProcessingResult`, `TrajectoryStore`, and,
when used, `AnalyticsEngine`). Nothing in this package recomputes
analytics; see `reports/report_builder.py`.

    from reports import build_report, generate_reports
    report = build_report(result, processor.trajectory_store, processor.analytics)
    paths = generate_reports(report, output_dir, formats=["pdf", "csv"])
"""

from __future__ import annotations

from pathlib import Path

from reports.csv_export import export_csv
from reports.excel_export import export_excel
from reports.json_export import export_json
from reports.pdf_export import export_pdf
from reports.report_builder import build_report
from reports.schemas import AnalyticsReport

_EXPORTERS = {
    "json": (export_json, "json"),
    "csv": (export_csv, "csv"),
    "excel": (export_excel, "xlsx"),
    "pdf": (export_pdf, "pdf"),
}


def generate_reports(
    report: AnalyticsReport,
    output_dir: Path,
    formats: list[str] = ("json", "csv", "excel", "pdf"),  # type: ignore[assignment]
    filename_stem: str = "analytics_report",
) -> dict[str, Path]:
    """
    Writes `report` out in each requested format under `output_dir`,
    returning `{format: path}`. Unknown format names are skipped with
    a clear error rather than silently ignored.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        if fmt not in _EXPORTERS:
            raise ValueError(f"Unknown report format '{fmt}' — choose from {sorted(_EXPORTERS)}")
        exporter, extension = _EXPORTERS[fmt]
        output_path = output_dir / f"{filename_stem}.{extension}"
        written[fmt] = exporter(report, output_path)

    return written


__all__ = [
    "AnalyticsReport",
    "build_report",
    "generate_reports",
    "export_json",
    "export_csv",
    "export_excel",
    "export_pdf",
]
