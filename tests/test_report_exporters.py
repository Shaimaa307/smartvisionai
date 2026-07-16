"""Tests for reports.{json,csv,excel,pdf}_export — format-specific writers only, no analytics logic."""

from __future__ import annotations

import csv as csv_module
import json

import openpyxl
import pytest

from analytics.schemas import AnalyticsEvent, LineCrossingCounts, OccupancySnapshot, TrackSummary
from reports.csv_export import export_csv
from reports.excel_export import export_excel
from reports.json_export import export_json
from reports.pdf_export import export_pdf
from reports.schemas import AnalyticsReport


@pytest.fixture()
def sample_report() -> AnalyticsReport:
    return AnalyticsReport(
        generated_at="2026-07-14T12:00:00",
        source="camera_1.mp4",
        total_frames_processed=100,
        total_detections=250,
        average_confidence=0.87,
        processing_time_seconds=12.5,
        average_fps=8.0,
        unique_people=5,
        active_tracks_at_end=2,
        occupancy=OccupancySnapshot(
            current_count=2, peak_occupancy=4, average_occupancy=2.3,
            total_unique_visitors=5, zone_occupancy={"entrance": 1, "checkout": 1},
        ),
        line_crossings={
            "gate": LineCrossingCounts(line_id="gate", line_name="Main Gate", entering=3, exiting=2)
        },
        events=[
            AnalyticsEvent(event_type="track_created", frame_index=0, timestamp_seconds=0.0, track_id=1),
            AnalyticsEvent(event_type="zone_entered", frame_index=1, timestamp_seconds=0.1, track_id=1, zone_id="entrance"),
        ],
        track_summaries=[
            TrackSummary(
                track_id=1, start_time=0.0, end_time=5.0, duration_seconds=5.0,
                average_speed_px_per_second=12.5, visited_zones=["entrance"],
                direction="E", track_quality_score=0.95,
            )
        ],
    )


def test_export_json_writes_valid_structured_report(tmp_path, sample_report) -> None:
    output_path = export_json(sample_report, tmp_path / "report.json")

    assert output_path.exists()
    data = json.loads(output_path.read_text())
    assert data["unique_people"] == 5
    assert data["occupancy"]["peak_occupancy"] == 4
    assert len(data["track_summaries"]) == 1
    assert len(data["events"]) == 2


def test_export_csv_contains_all_sections(tmp_path, sample_report) -> None:
    output_path = export_csv(sample_report, tmp_path / "report.csv")

    assert output_path.exists()
    rows = list(csv_module.reader(output_path.open()))
    flat = [cell for row in rows for cell in row]
    assert "Summary" in flat
    assert "Zone Occupancy" in flat
    assert "Line Crossings" in flat
    assert "Event Summary" in flat
    assert "Track Summaries" in flat
    assert "entrance" in flat
    assert "gate" in flat


def test_export_csv_handles_missing_optional_sections(tmp_path) -> None:
    minimal_report = AnalyticsReport(
        generated_at="now", source="x.mp4", total_frames_processed=1,
        total_detections=0, average_confidence=0.0, processing_time_seconds=0.1,
        average_fps=1.0, unique_people=0, active_tracks_at_end=0,
    )

    output_path = export_csv(minimal_report, tmp_path / "report.csv")
    assert output_path.exists()


def test_export_excel_creates_expected_sheets(tmp_path, sample_report) -> None:
    output_path = export_excel(sample_report, tmp_path / "report.xlsx")

    assert output_path.exists()
    workbook = openpyxl.load_workbook(output_path)
    assert set(workbook.sheetnames) == {"Summary", "Zone Occupancy", "Line Crossings", "Events", "Track Summaries"}
    tracks_sheet = workbook["Track Summaries"]
    assert tracks_sheet.cell(row=2, column=1).value == 1  # track_id of the one sample track


def test_export_pdf_creates_nonempty_file(tmp_path, sample_report) -> None:
    output_path = export_pdf(sample_report, tmp_path / "report.pdf")

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    with output_path.open("rb") as handle:
        assert handle.read(5) == b"%PDF-"


def test_export_pdf_handles_report_with_no_analytics(tmp_path) -> None:
    minimal_report = AnalyticsReport(
        generated_at="now", source="x.mp4", total_frames_processed=1,
        total_detections=0, average_confidence=0.0, processing_time_seconds=0.1,
        average_fps=1.0, unique_people=0, active_tracks_at_end=0,
    )

    output_path = export_pdf(minimal_report, tmp_path / "report.pdf")
    assert output_path.exists()


def test_export_pdf_embeds_heatmap_image_when_present(tmp_path, sample_report) -> None:
    import numpy as np
    import cv2

    heatmap_path = tmp_path / "heatmap.png"
    cv2.imwrite(str(heatmap_path), np.zeros((50, 50, 3), dtype=np.uint8))
    sample_report.heatmap_image_path = str(heatmap_path)

    output_path = export_pdf(sample_report, tmp_path / "report.pdf")
    assert output_path.exists()
    assert output_path.stat().st_size > 0
