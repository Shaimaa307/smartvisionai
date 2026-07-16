"""
SmartVisionAI — Streamlit dashboard.

Run with:
    streamlit run dashboard/app.py

A thin UI layer only: every number and image shown here comes straight
from `VideoProcessor`/`AnalyticsEngine`/`TrajectoryStore` — nothing in
this file computes detections, tracks, zones, line crossings,
occupancy, or heatmaps itself. See `dashboard/live_session.py` for how
the background processing thread is wired in via `VideoProcessor`'s
existing `on_frame`/`stop_flag` hooks, and `reports/` for how the
"Export Analytics" report files are built from the same outputs.

The live video/metrics area below re-renders on a timer via
`st.fragment(run_every=...)` rather than a full-page `st.rerun()` —
only that fragment repaints, so the sidebar and the rest of the page
stay still. A full-page rerun loop was tried first and caused the
whole page to flicker on every refresh, which some browsers interpret
as motion/flashing content and offer to pause (the wheelchair "Stop"
control some users saw); fragments avoid that entirely and also cut
per-refresh work, since only a small part of the page re-renders.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import streamlit as st

from ai_engine.detection.weights_manager import ModelWeightsUnavailableError
from ai_engine.tracking.bytetrack_tracker import ByteTrackTracker
from ai_engine.tracking.tracker_factory import create_tracker
from ai_engine.video_processor import VideoProcessor
from analytics.factory import create_analytics_engine
from config.settings import settings
from dashboard.live_session import LiveSession
from reports import build_report, generate_reports

REFRESH_INTERVAL_SECONDS = 0.5  # fragment poll rate while a session is running — kept modest to stay CPU-light
LIVE_VIEW_MAX_WIDTH = 720  # live preview is resized down to this width purely for display/bandwidth, never for detection

st.set_page_config(page_title="SmartVisionAI Dashboard", layout="wide")


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

if "session" not in st.session_state:
    st.session_state.session = None
if "temp_video_path" not in st.session_state:
    st.session_state.temp_video_path = None
if "reports_generated_for" not in st.session_state:
    st.session_state.reports_generated_for = None
if "report_paths" not in st.session_state:
    st.session_state.report_paths = {}


def _build_detector(confidence_threshold: float):
    from ai_engine.detection.yolo_detector import YOLODetector

    return YOLODetector(confidence_threshold=confidence_threshold)


def _build_tracker(tracker_choice: str, scene_type: str):
    """
    `scene_type` only affects ByteTrack. Fast-moving/crowded footage
    (sports broadcasts, dense crowds) tends to fragment into many
    short-lived tracks with the retail/CCTV-tuned defaults — the same
    person keeps getting a new ID because consecutive frames overlap
    less. "Fast motion" relaxes IoU matching and extends how long a
    lost track is kept around, so genuinely-the-same person is more
    likely to keep one ID. Reuses `ByteTrackTracker`'s existing
    constructor overrides directly — no core tracking logic changes.
    """
    if tracker_choice != "bytetrack" or scene_type == "Balanced (default)":
        return create_tracker(tracker_choice)

    return ByteTrackTracker(
        minimum_matching_threshold=0.5,  # default 0.8 — more tolerant of large frame-to-frame motion
        lost_track_buffer=90,  # default 30 — survives longer occlusions/camera cuts without a new ID
    )


def _resolve_source(source_type: str, uploaded_file, webcam_index: int, rtsp_url: str):
    if source_type == "Upload Video":
        if uploaded_file is None:
            return None
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.write(uploaded_file.getbuffer())
        temp_file.close()
        st.session_state.temp_video_path = temp_file.name
        return temp_file.name

    if source_type == "Webcam":
        return webcam_index

    if source_type == "RTSP":
        return rtsp_url or None

    return None


def _for_display(frame):
    """Downscales a frame for on-screen preview only — detection already ran at full resolution."""
    height, width = frame.shape[:2]
    if width <= LIVE_VIEW_MAX_WIDTH:
        return frame
    scale = LIVE_VIEW_MAX_WIDTH / width
    return cv2.resize(frame, (LIVE_VIEW_MAX_WIDTH, int(height * scale)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Sidebar — controls
# --------------------------------------------------------------------------- #

st.sidebar.title("SmartVisionAI")
st.sidebar.caption("Detection · Tracking · Analytics")

source_type = st.sidebar.radio("Video source", ["Upload Video", "Webcam", "RTSP"])

uploaded_file = None
webcam_index = 0
rtsp_url = ""

if source_type == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])
elif source_type == "Webcam":
    webcam_index = st.sidebar.number_input("Webcam device index", min_value=0, value=0, step=1)
else:
    rtsp_url = st.sidebar.text_input("RTSP stream URL", placeholder="rtsp://...")

st.sidebar.divider()

tracker_choice = st.sidebar.selectbox("Tracker", ["bytetrack", "deepsort"], index=0)
scene_type = st.sidebar.selectbox(
    "Scene type",
    ["Balanced (default)", "Fast motion (sports / crowds)"],
    help=(
        "'Fast motion' relaxes ByteTrack's frame-to-frame matching for "
        "footage with quick camera pans or dense, fast-moving crowds "
        "(e.g. sports broadcasts), where the default retail/CCTV tuning "
        "tends to keep losing and re-creating IDs for the same people."
    ),
)
confidence_threshold = st.sidebar.slider(
    "Detection confidence", min_value=0.1, max_value=0.9,
    value=settings.yolo.confidence_threshold, step=0.05,
    help="Lower to catch more distant/partially occluded people; raise to cut false positives.",
)
enable_analytics = st.sidebar.checkbox(
    "Enable zone/line/occupancy analytics", value=settings.analytics.enabled
)
enable_heatmap = st.sidebar.checkbox("Enable movement heatmap", value=settings.analytics.heatmap_enabled)
max_frames = st.sidebar.number_input(
    "Max frames (0 = no limit)", min_value=0, value=0, step=50,
    help="Useful to cap a long file/RTSP run. Ignored for webcam unless > 0.",
)

st.sidebar.divider()

session: LiveSession | None = st.session_state.session
is_running = session is not None and session.is_running

start_col, stop_col = st.sidebar.columns(2)
start_clicked = start_col.button("▶ Start", disabled=is_running, width="stretch")
stop_clicked = stop_col.button("■ Stop", disabled=not is_running, width="stretch")

if stop_clicked and session is not None:
    session.stop()

if start_clicked:
    source = _resolve_source(source_type, uploaded_file, webcam_index, rtsp_url)
    if source is None:
        st.sidebar.error("Please provide a video file, webcam index, or RTSP URL first.")
    else:
        try:
            detector = _build_detector(confidence_threshold)
        except ModelWeightsUnavailableError as exc:
            st.sidebar.error(f"Could not load YOLO weights:\n{exc}")
        else:
            tracker = _build_tracker(tracker_choice, scene_type)
            analytics_engine = None
            if enable_analytics or enable_heatmap:
                analytics_engine = create_analytics_engine()
                analytics_engine.heatmap_enabled = enable_heatmap

            processor = VideoProcessor(detector=detector, tracker=tracker, analytics=analytics_engine)
            new_session = LiveSession(processor)
            st.session_state.session = new_session
            st.session_state.reports_generated_for = None
            st.session_state.report_paths = {}

            new_session.start(
                source,
                output_filename="dashboard_run.mp4",
                max_frames=(max_frames or None),
            )
            st.rerun()

session = st.session_state.session

# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #

st.title("Live Detection, Tracking & Analytics")

if session is None:
    st.info("Choose a video source in the sidebar and click **Start** to begin.")
    st.stop()


@st.fragment(run_every=REFRESH_INTERVAL_SECONDS)
def live_dashboard(session: LiveSession) -> None:
    """
    Everything that needs to refresh while (and right after) a run is
    active. Isolated in a fragment so only this block repaints on each
    tick — the sidebar and the rest of the page stay untouched.
    """
    state = session.snapshot()

    if state["error"]:
        st.error(f"Processing failed: {state['error']}")

    status_label = "🟢 Running" if state["running"] else ("✅ Finished" if session.has_started else "Idle")
    st.caption(f"Status: {status_label} · Frames processed: {state['frame_count']}")

    video_col, side_col = st.columns([2, 1])

    with video_col:
        st.subheader("Live annotated video")
        if state["frame"] is not None:
            st.image(_for_display(state["frame"]), channels="BGR", width="stretch")
        else:
            st.info("Waiting for the first frame…")

        if not state["running"] and state["result"] is not None and state["result"].output_video_path:
            st.subheader("Processed video")
            st.video(state["result"].output_video_path)

        engine = session.processor.analytics
        if engine is not None and engine.heatmap_enabled:
            st.subheader("Movement heatmap")
            heatmap_image = engine.render_heatmap_image()
            if heatmap_image is not None:
                st.image(_for_display(heatmap_image), channels="BGR", width="stretch")
            else:
                st.caption("No movement recorded yet.")

    with side_col:
        st.subheader("Live metrics")
        current_people = len(state["detections"])
        m1, m2 = st.columns(2)
        m1.metric("FPS", f"{state['fps']:.1f}")
        m2.metric("Current people", current_people)

        engine = session.processor.analytics
        if engine is not None:
            snapshot = engine.snapshot()
            m3, m4 = st.columns(2)
            m3.metric("Active tracks", snapshot.current_count)
            m4.metric("Unique visitors", snapshot.total_unique_visitors)
            m5, m6 = st.columns(2)
            m5.metric("Peak occupancy", snapshot.peak_occupancy)
            m6.metric("Avg occupancy", f"{snapshot.average_occupancy:.1f}")
        else:
            st.caption("Enable analytics in the sidebar to see occupancy, zones, and line crossings.")

        st.subheader("Tracking statistics")
        trajectory_store = session.processor.trajectory_store
        total_tracks = len(trajectory_store.all_trajectories())
        st.write(f"Unique tracks so far: **{trajectory_store.unique_track_count}**")
        st.write(f"Tracks with recorded history: **{total_tracks}**")

    st.divider()

    engine = session.processor.analytics
    if engine is not None:
        zone_col, line_col = st.columns(2)

        with zone_col:
            st.subheader("Zone occupancy")
            zone_occupancy = engine.snapshot().zone_occupancy
            if zone_occupancy:
                st.table(
                    [
                        {"Zone": zone_id, "Current occupancy": count}
                        for zone_id, count in zone_occupancy.items()
                    ]
                )
            else:
                st.caption("No zones configured (see config/zones.json).")

        with line_col:
            st.subheader("Line crossing counters")
            line_counts = engine.line_counts()
            if line_counts:
                st.table(
                    [
                        {
                            "Line": counts.line_name,
                            "Entering": counts.entering,
                            "Exiting": counts.exiting,
                            "Total": counts.total,
                        }
                        for counts in line_counts.values()
                    ]
                )
            else:
                st.caption("No counting lines configured (see config/zones.json).")

        st.subheader("Recent events")
        events = engine.events[-15:][::-1]
        if events:
            st.table(
                [
                    {
                        "Frame": event.frame_index,
                        "Time (s)": round(event.timestamp_seconds, 2),
                        "Event": event.event_type,
                        "Track": event.track_id,
                        "Zone": event.zone_id,
                        "Line": event.line_id,
                    }
                    for event in events
                ]
            )
        else:
            st.caption("No events yet.")

    # ----------------------------------------------------------------- #
    # Reports — auto-generated (PDF + CSV) once processing finishes,
    # plus a manual JSON export button.
    # ----------------------------------------------------------------- #

    st.divider()
    st.subheader("Analytics reports")

    if not state["running"] and state["result"] is not None:
        run_id = id(state["result"])

        if st.session_state.reports_generated_for != run_id:
            report = build_report(
                state["result"], session.processor.trajectory_store, session.processor.analytics
            )
            output_dir = settings.video.output_dir / "reports"
            paths = generate_reports(report, output_dir, formats=["pdf", "csv"])
            st.session_state.report_paths = {"pdf": paths["pdf"], "csv": paths["csv"], "report": report}
            st.session_state.reports_generated_for = run_id
            st.success("PDF and CSV reports generated automatically.")

        paths = st.session_state.report_paths
        dl1, dl2, dl3 = st.columns(3)
        if "pdf" in paths:
            dl1.download_button(
                "⬇ Download PDF report", paths["pdf"].read_bytes(),
                file_name=paths["pdf"].name, mime="application/pdf",
            )
        if "csv" in paths:
            dl2.download_button(
                "⬇ Download CSV report", paths["csv"].read_bytes(),
                file_name=paths["csv"].name, mime="text/csv",
            )
        if dl3.button("⬇ Export Analytics (JSON)"):
            from reports.json_export import export_json

            json_path = export_json(
                paths["report"], settings.video.output_dir / "reports" / "analytics_report.json"
            )
            st.session_state.report_paths["json"] = json_path
            st.rerun(scope="fragment")

        if "json" in paths:
            st.download_button(
                "Download generated JSON",
                paths["json"].read_bytes(),
                file_name=paths["json"].name,
                mime="application/json",
            )
    else:
        st.caption("Reports are generated automatically once a processing run finishes.")


live_dashboard(session)
