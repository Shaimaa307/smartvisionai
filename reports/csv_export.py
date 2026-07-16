"""
CSV report export.

A single CSV file with clearly labeled sections (a common,
spreadsheet-friendly convention for reports that mix a few summary
key/value pairs with several small tables) — a blank line separates
each section, and each table section has its own header row.
"""

from __future__ import annotations

import csv
from pathlib import Path

from reports.schemas import AnalyticsReport


def export_csv(report: AnalyticsReport, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)

        writer.writerow(["Analytics Report"])
        writer.writerow(["Generated At", report.generated_at])
        writer.writerow(["Source", report.source])
        writer.writerow([])

        writer.writerow(["Summary"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Frames Processed", report.total_frames_processed])
        writer.writerow(["Total Detections", report.total_detections])
        writer.writerow(["Average Confidence", f"{report.average_confidence:.3f}"])
        writer.writerow(["Processing Time (s)", f"{report.processing_time_seconds:.2f}"])
        writer.writerow(["Average FPS", f"{report.average_fps:.1f}"])
        writer.writerow(["Unique People", report.unique_people])
        writer.writerow(["Active Tracks (at end)", report.active_tracks_at_end])
        if report.occupancy is not None:
            writer.writerow(["Peak Occupancy", report.occupancy.peak_occupancy])
            writer.writerow(["Average Occupancy", f"{report.occupancy.average_occupancy:.2f}"])
        writer.writerow([])

        if report.occupancy is not None and report.occupancy.zone_occupancy:
            writer.writerow(["Zone Occupancy"])
            writer.writerow(["Zone ID", "Current Occupancy"])
            for zone_id, count in report.occupancy.zone_occupancy.items():
                writer.writerow([zone_id, count])
            writer.writerow([])

        if report.line_crossings:
            writer.writerow(["Line Crossings"])
            writer.writerow(["Line ID", "Entering", "Exiting", "Total"])
            for line_id, counts in report.line_crossings.items():
                writer.writerow([line_id, counts.entering, counts.exiting, counts.total])
            writer.writerow([])

        writer.writerow(["Event Summary"])
        writer.writerow(["Event Type", "Count"])
        event_type_counts: dict[str, int] = {}
        for event in report.events:
            event_type_counts[event.event_type] = event_type_counts.get(event.event_type, 0) + 1
        for event_type, count in sorted(event_type_counts.items()):
            writer.writerow([event_type, count])
        writer.writerow([])

        writer.writerow(["Track Summaries"])
        writer.writerow(
            [
                "Track ID",
                "Start Time",
                "End Time",
                "Duration (s)",
                "Avg Speed (px/s)",
                "Visited Zones",
                "Direction",
                "Quality Score",
            ]
        )
        for track in report.track_summaries:
            writer.writerow(
                [
                    track.track_id,
                    f"{track.start_time:.2f}",
                    f"{track.end_time:.2f}",
                    f"{track.duration_seconds:.2f}",
                    f"{track.average_speed_px_per_second:.1f}",
                    "; ".join(track.visited_zones),
                    track.direction,
                    f"{track.track_quality_score:.2f}",
                ]
            )

    return output_path
