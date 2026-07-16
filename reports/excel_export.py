"""Excel report export — one workbook, one sheet per report section."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.worksheet.worksheet import Worksheet

from reports.schemas import AnalyticsReport

_HEADER_FONT = Font(bold=True)


def _write_header(sheet: Worksheet, headers: list[str]) -> None:
    sheet.append(headers)
    for cell in sheet[sheet.max_row]:
        cell.font = _HEADER_FONT


def export_excel(report: AnalyticsReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()

    summary = workbook.active
    summary.title = "Summary"
    _write_header(summary, ["Metric", "Value"])
    summary.append(["Generated At", report.generated_at])
    summary.append(["Source", report.source])
    summary.append(["Total Frames Processed", report.total_frames_processed])
    summary.append(["Total Detections", report.total_detections])
    summary.append(["Average Confidence", round(report.average_confidence, 3)])
    summary.append(["Processing Time (s)", round(report.processing_time_seconds, 2)])
    summary.append(["Average FPS", round(report.average_fps, 1)])
    summary.append(["Unique People", report.unique_people])
    summary.append(["Active Tracks (at end)", report.active_tracks_at_end])
    if report.occupancy is not None:
        summary.append(["Peak Occupancy", report.occupancy.peak_occupancy])
        summary.append(["Average Occupancy", round(report.occupancy.average_occupancy, 2)])

    zones_sheet = workbook.create_sheet("Zone Occupancy")
    _write_header(zones_sheet, ["Zone ID", "Current Occupancy"])
    if report.occupancy is not None:
        for zone_id, count in report.occupancy.zone_occupancy.items():
            zones_sheet.append([zone_id, count])

    lines_sheet = workbook.create_sheet("Line Crossings")
    _write_header(lines_sheet, ["Line ID", "Line Name", "Entering", "Exiting", "Total"])
    for line_id, counts in report.line_crossings.items():
        lines_sheet.append([line_id, counts.line_name, counts.entering, counts.exiting, counts.total])

    events_sheet = workbook.create_sheet("Events")
    _write_header(events_sheet, ["Frame", "Timestamp (s)", "Event Type", "Track ID", "Zone ID", "Line ID"])
    for event in report.events:
        events_sheet.append(
            [
                event.frame_index,
                round(event.timestamp_seconds, 2),
                event.event_type,
                event.track_id,
                event.zone_id,
                event.line_id,
            ]
        )

    tracks_sheet = workbook.create_sheet("Track Summaries")
    _write_header(
        tracks_sheet,
        [
            "Track ID",
            "Start Time",
            "End Time",
            "Duration (s)",
            "Avg Speed (px/s)",
            "Visited Zones",
            "Direction",
            "Quality Score",
        ],
    )
    for track in report.track_summaries:
        tracks_sheet.append(
            [
                track.track_id,
                round(track.start_time, 2),
                round(track.end_time, 2),
                round(track.duration_seconds, 2),
                round(track.average_speed_px_per_second, 1),
                "; ".join(track.visited_zones),
                track.direction,
                round(track.track_quality_score, 2),
            ]
        )

    for sheet in workbook.worksheets:
        for column_cells in sheet.columns:
            length = max((len(str(cell.value)) for cell in column_cells if cell.value is not None), default=10)
            sheet.column_dimensions[column_cells[0].column_letter].width = min(40, max(10, length + 2))

    workbook.save(output_path)
    return output_path
