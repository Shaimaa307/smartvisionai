"""PDF report export — a formatted document via reportlab's platypus layout engine."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from reports.schemas import AnalyticsReport

_TABLE_STYLE = TableStyle(
    [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
)


def _summary_table(report: AnalyticsReport) -> Table:
    rows = [
        ["Metric", "Value"],
        ["Generated At", report.generated_at],
        ["Source", report.source],
        ["Total Frames Processed", str(report.total_frames_processed)],
        ["Total Detections", str(report.total_detections)],
        ["Average Confidence", f"{report.average_confidence:.3f}"],
        ["Processing Time (s)", f"{report.processing_time_seconds:.2f}"],
        ["Average FPS", f"{report.average_fps:.1f}"],
        ["Unique People", str(report.unique_people)],
        ["Active Tracks (at end)", str(report.active_tracks_at_end)],
    ]
    if report.occupancy is not None:
        rows.append(["Peak Occupancy", str(report.occupancy.peak_occupancy)])
        rows.append(["Average Occupancy", f"{report.occupancy.average_occupancy:.2f}"])

    table = Table(rows, colWidths=[7 * cm, 8 * cm])
    table.setStyle(_TABLE_STYLE)
    return table


def _zone_table(report: AnalyticsReport) -> Table | None:
    if report.occupancy is None or not report.occupancy.zone_occupancy:
        return None
    rows = [["Zone ID", "Current Occupancy"]]
    rows += [[zone_id, str(count)] for zone_id, count in report.occupancy.zone_occupancy.items()]
    table = Table(rows, colWidths=[7 * cm, 8 * cm])
    table.setStyle(_TABLE_STYLE)
    return table


def _line_table(report: AnalyticsReport) -> Table | None:
    if not report.line_crossings:
        return None
    rows = [["Line", "Entering", "Exiting", "Total"]]
    rows += [
        [counts.line_name, str(counts.entering), str(counts.exiting), str(counts.total)]
        for counts in report.line_crossings.values()
    ]
    table = Table(rows, colWidths=[6 * cm, 3 * cm, 3 * cm, 3 * cm])
    table.setStyle(_TABLE_STYLE)
    return table


def _event_summary_table(report: AnalyticsReport) -> Table | None:
    if not report.events:
        return None
    counts: dict[str, int] = {}
    for event in report.events:
        counts[event.event_type] = counts.get(event.event_type, 0) + 1
    rows = [["Event Type", "Count"]] + [
        [event_type, str(count)] for event_type, count in sorted(counts.items())
    ]
    table = Table(rows, colWidths=[7 * cm, 8 * cm])
    table.setStyle(_TABLE_STYLE)
    return table


def _track_table(report: AnalyticsReport, max_rows: int = 25) -> Table | None:
    if not report.track_summaries:
        return None
    rows = [["ID", "Duration (s)", "Avg Speed (px/s)", "Zones", "Direction", "Quality"]]
    for track in report.track_summaries[:max_rows]:
        rows.append(
            [
                str(track.track_id),
                f"{track.duration_seconds:.2f}",
                f"{track.average_speed_px_per_second:.1f}",
                ", ".join(track.visited_zones) or "-",
                track.direction,
                f"{track.track_quality_score:.2f}",
            ]
        )
    table = Table(rows, colWidths=[1.5 * cm, 2.7 * cm, 3.3 * cm, 4 * cm, 2.5 * cm, 2 * cm])
    table.setStyle(_TABLE_STYLE)
    return table


def export_pdf(report: AnalyticsReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    story = [
        Paragraph("SmartVisionAI — Analytics Report", styles["Title"]),
        Paragraph(f"Generated {report.generated_at} · Source: {report.source}", styles["Normal"]),
        Spacer(1, 0.5 * cm),
        Paragraph("Summary", styles["Heading2"]),
        _summary_table(report),
        Spacer(1, 0.5 * cm),
    ]

    zone_table = _zone_table(report)
    if zone_table is not None:
        story += [Paragraph("Zone Occupancy", styles["Heading2"]), zone_table, Spacer(1, 0.5 * cm)]

    line_table = _line_table(report)
    if line_table is not None:
        story += [Paragraph("Line Crossings", styles["Heading2"]), line_table, Spacer(1, 0.5 * cm)]

    event_table = _event_summary_table(report)
    if event_table is not None:
        story += [Paragraph("Event Summary", styles["Heading2"]), event_table, Spacer(1, 0.5 * cm)]

    track_table = _track_table(report)
    if track_table is not None:
        heading = "Track Summaries"
        if len(report.track_summaries) > 25:
            heading += f" (first 25 of {len(report.track_summaries)})"
        story += [Paragraph(heading, styles["Heading2"]), track_table, Spacer(1, 0.5 * cm)]

    if report.heatmap_image_path and Path(report.heatmap_image_path).exists():
        story += [
            Paragraph("Movement Heatmap", styles["Heading2"]),
            Image(report.heatmap_image_path, width=15 * cm, height=15 * cm * 9 / 16, kind="proportional"),
        ]

    document = SimpleDocTemplate(str(output_path), pagesize=A4)
    document.build(story)
    return output_path
