# SmartVisionAI

A computer vision platform for real-time person detection and multi-object
tracking on video files, RTSP streams, or a live webcam. Built on
YOLO11 for detection and ByteTrack/DeepSORT for tracking, with a
FastAPI backend and a clean, swappable architecture underneath.

It started as a retail analytics tool, but there's nothing retail-specific
about "detect people, track them, remember where they went." The same
pipeline works for:

- **Retail analytics** — footfall, dwell time, queue length
- **Smart surveillance & CCTV analytics** — perimeter and access monitoring
- **Sports analytics** — player tracking and movement patterns
- **Crowd monitoring** — density, flow, and congestion at events or transit hubs
- **Public space monitoring** — parks, plazas, campuses, stations

## Features

- **Real-time detection** — YOLO11n person detection, tuned for a good
  precision/recall balance on general surveillance footage, not just
  curated retail camera angles.
- **Persistent multi-object tracking** — ByteTrack by default (fast,
  motion-based, no extra model weights); DeepSORT available as a
  drop-in alternative for scenes with heavy occlusion, via one config
  value.
- **Trajectory history** — every track's path is recorded frame by
  frame, ready for downstream analytics (dwell time, zone visits,
  heatmaps) without re-deriving movement data.
- **Zone, line-crossing, and occupancy analytics** — define any number
  of polygonal zones and virtual counting lines; get per-track dwell
  time and visit counts, directional in/out line counts (double-count
  safe via track ID), and live occupancy (current/peak/average/unique
  visitors) — opt-in, built entirely on top of the tracking output.
- **Movement heatmaps** — an accumulated, colorized density overlay of
  where tracked people actually went, with configurable transparency
  and colormap.
- **Lightweight event detection** — structured events for zone
  entry/exit, line crossings, and track created/lost/re-identified.
- **Track history export** — per-track start/end time, duration,
  average speed, visited zones, direction, and a track-quality score,
  exportable as structured JSON.
- **Interactive Streamlit dashboard** — upload a video, use a webcam,
  or point at an RTSP stream, with live annotated video, a heatmap
  panel, and all analytics metrics in one page.
- **Automatic PDF/CSV/Excel/JSON reports** — generated from the same
  analytics outputs the dashboard displays, no recomputation.
- **Live and offline** — the same pipeline drives a live webcam window
  and a batch pass over a video file or RTSP stream; nothing about the
  detection/tracking code needs to know which one it's in.
- **Clean visual output** — "Person #12 / 91%" style labels, a stable
  color per tracked ID, and a lightweight fading motion trail behind
  each track.
- **Resilient by default** — corrupted files, dropped RTSP connections,
  a missing GUI backend, or a detector/tracker exception on a single
  frame never crash the run.
- **REST API skeleton** — FastAPI app factory, versioned routing,
  structured logging, and a health check wired up and ready for the
  detection/tracking endpoints to sit behind.

## Architecture

Each layer depends only on the one below it, and the AI engine never
imports FastAPI or vice versa — swapping the detector, the tracker, or
the API framework later touches one layer, not the whole codebase.

```
Presentation Layer     (dashboard/ — Streamlit)
        ↓
REST API Layer         (backend/api/, FastAPI)
        ↓
Business Logic Layer   (backend/services/ — planned)
        ↓
AI Engine              (ai_engine/detection/ + ai_engine/tracking/)
        ↓
Analytics Engine       (analytics/ — zones, lines, occupancy, heatmap, events)
        ↓
Reports                (reports/ — PDF/CSV/Excel/JSON, built from analytics outputs)
        ↓
Database Layer         (backend/repositories/ + SQLAlchemy models)
```

Inside the AI engine specifically:

```
frame → YOLODetector.detect() → BaseTracker.update() → [AnalyticsEngine.update()] → annotator.draw_*() → output
```

`VideoProcessor` is the only place that wires a detector, a tracker,
and an analytics engine together; all three are injected as
`BaseDetector`/`BaseTracker`/`AnalyticsEngine` collaborators, so
nothing downstream cares whether it's YOLO11 + ByteTrack or a
completely different pair of implementations. The analytics engine
itself depends only on `ai_engine.detection.schemas.Detection` — never
on YOLO or a specific tracker — so it can consume output from any
tracker that implements `BaseTracker`.

## Folder structure

```
smartvisionai/
├── ai_engine/
│   ├── video_processor.py    # orchestrates detection + optional tracking, file/RTSP/webcam
│   ├── detection/
│   │   ├── base_detector.py     # BaseDetector interface
│   │   ├── yolo_detector.py     # YOLODetector — Ultralytics YOLO11, person-only
│   │   ├── weights_manager.py   # resolves/downloads weights, clear error if unavailable
│   │   ├── annotator.py         # draws boxes, ID/confidence labels, fading trajectory trails
│   │   ├── schemas.py           # Detection / FrameDetectionResult / VideoProcessingResult
│   │   └── dataset_locator.py   # finds datasets/videos on disk at runtime
│   └── tracking/
│       ├── base_tracker.py      # BaseTracker interface
│       ├── bytetrack_tracker.py # ByteTrackTracker — motion/IoU based (default)
│       ├── deepsort_tracker.py  # DeepSortTracker — appearance-embedding based
│       ├── tracker_factory.py   # create_tracker() — reads settings.tracker.algorithm
│       ├── trajectory_store.py  # accumulates per-track position history
│       └── schemas.py           # Trajectory / TrajectoryPoint / TrackingResult
├── backend/
│   ├── core/
│   │   ├── app_factory.py       # create_app() — assembles the FastAPI app
│   │   └── exception_handlers.py
│   ├── api/
│   │   ├── router.py            # mounts /api/v1 (and future versions)
│   │   ├── middleware/logging_middleware.py
│   │   └── v1/{router.py, health.py}
│   ├── services/                # business logic (empty scaffold, wired for the API layer to use)
│   ├── repositories/            # data access layer (empty scaffold, awaiting ORM models)
│   ├── models/                  # SQLAlchemy models (empty scaffold, see database/session.py)
│   ├── database/session.py      # engine, SessionLocal, get_db, init_db
│   └── main.py                  # ASGI entrypoint (uvicorn backend.main:app)
├── analytics/                    # analytics engine (opt-in, see settings.analytics)
│   ├── engine.py                 # AnalyticsEngine — orchestrates everything below
│   ├── factory.py                # create_analytics_engine() — reads settings.analytics
│   ├── zones.py                  # ZoneAnalyzer — polygon dwell time / visit counts
│   ├── line_counter.py           # LineCrossingCounter — directional line counts
│   ├── occupancy.py              # OccupancyTracker — current/peak/average/unique visitors
│   ├── heatmap.py                # HeatmapAccumulator — movement density overlay
│   ├── events.py                 # TrackLifecycleDetector — created/lost/reidentified events
│   ├── track_history.py          # per-track summaries + JSON export
│   ├── config_loader.py          # loads config/zones.json into Zone/CountingLine objects
│   └── schemas.py                # Zone / CountingLine / OccupancySnapshot / AnalyticsEvent / ...
├── dashboard/                     # Streamlit UI, see streamlit run dashboard/app.py
│   ├── app.py                     # the dashboard itself — display-only, no analytics logic
│   └── live_session.py            # thread-safe adapter around VideoProcessor for the live view
├── reports/                       # PDF / CSV / Excel / JSON report generation
│   ├── report_builder.py          # build_report() — assembles existing outputs, computes nothing new
│   ├── schemas.py                 # AnalyticsReport
│   ├── json_export.py / csv_export.py / excel_export.py / pdf_export.py
│   └── __init__.py                # generate_reports() convenience dispatcher
├── datasets/                     # not committed — see datasets/README.md
├── config/
│   ├── settings.py               # centralized, env-driven configuration
│   ├── logging_config.py         # centralized logging setup
│   └── zones.json                # example zone/counting-line definitions for analytics
├── scripts/
│   ├── check_datasets.py         # CLI: verify what datasets are available
│   ├── verify_detection.py       # CLI: run detection against a real or synthetic video
│   ├── verify_tracking.py        # CLI: run detection + tracking, print a per-track summary
│   ├── verify_analytics.py       # CLI: run detection + tracking + analytics, print a full report
│   └── run_live_detection.py     # webcam/video with a live display window
├── tests/                        # pytest suite
├── .env.example
├── .gitignore
└── requirements.txt
```

The empty `backend/services/`, `backend/repositories/`, and
`backend/models/` packages are intentional scaffolding, not dead
weight — they're where the REST API's business-logic and persistence
layers plug in (see [Future roadmap](#future-roadmap)) without
restructuring anything already built.

## Installation

```bash
git clone <repo-url> smartvisionai
cd smartvisionai
pip install -r requirements.txt
cp .env.example .env
```

YOLO11 weights are downloaded automatically on first run (via
Ultralytics) if not already present at
`ai_engine/detection/weights/yolo11n.pt`. If your machine has no
internet access at runtime, place the weights there manually first.

## Usage

```bash
# Check what datasets/videos are available
python scripts/check_datasets.py

# Detection only, against a real or synthetic fallback video
python scripts/verify_detection.py

# Detection + tracking, with a per-track summary
python scripts/verify_tracking.py
python scripts/verify_tracking.py --tracker deepsort
python scripts/verify_tracking.py --video path/to/video.mp4 --max-frames 200

# Detection + tracking + analytics (zones, lines, occupancy, heatmap, events)
python scripts/verify_analytics.py
python scripts/verify_analytics.py --heatmap --export-json history.json

# Real-time webcam or video file with a live display window
python scripts/run_live_detection.py
python scripts/run_live_detection.py --source path/to/video.mp4 --tracker deepsort
python scripts/run_live_detection.py --no-display   # headless server, still saves output

# Start the backend
uvicorn backend.main:app --reload

# Launch the interactive dashboard
streamlit run dashboard/app.py

# Run the test suite
pytest tests/ -v
```

`VideoProcessor.process()` is the single entry point behind all of
these — it accepts a webcam index, a file path, or an `rtsp://` URL
interchangeably, and everything downstream (detection, tracking,
annotation, aggregation) is unaware of which kind of source it's
reading from.

## Tracking pipeline

```
capture.read() → YOLODetector.detect() → BaseTracker.update() → TrajectoryStore.record() → annotator → write/display
```

**Detection (`YOLODetector`)** filters to the COCO "person" class,
applies confidence and NMS-IoU thresholds tuned for noisier general
surveillance footage, and drops any leftover box smaller than
`YOLO_MIN_BOX_AREA` pixels as a cheap final false-positive filter.
`YOLO_IMAGE_SIZE` can be raised for wide-area shots with small or
distant subjects (crowd monitoring, high-mounted public-space cameras)
at a real CPU cost — it stays opt-in rather than the default.

**Tracking (`ByteTrackTracker`, default)** wraps `supervision`'s
ByteTrack. Two things specifically target ID-switch and ghost-track
stability:

- `TRACKER_HIGH_SCORE_THRESHOLD` (default `0.6`) gates which detections
  are allowed to start a brand-new track. Lower-confidence detections
  can still keep an *existing* track alive through partial occlusion,
  but they can't spawn a new ID on their own — this alone removes most
  of the flicker caused by low-confidence noise.
- `TRACKER_BYTETRACK_MINIMUM_CONSECUTIVE_FRAMES` (default `1`, instant
  activation) can be raised to 2–3 for busy or crowded scenes to
  require a track to be matched for several consecutive frames before
  it's confirmed, suppressing one-frame false-positive tracks entirely.

`DeepSortTracker` is a drop-in alternative (`TRACKER_ALGORITHM=deepsort`)
that adds a MobileNet appearance embedding, trading some speed for much
better re-identification through heavy occlusion.

**Trajectories** are recorded by `TrajectoryStore` for every tracked
point, and `annotator.draw_trajectories()` renders the last
`ANNOTATION_TRAIL_LENGTH` points as a fading, per-ID-colored trail
behind each active box — a handful of `cv2.line` calls per track, no
per-pixel blending, negligible FPS impact.

## Analytics

Opt-in (`ANALYTICS_ENABLED=true`), and consumes only tracked
`Detection` objects — `analytics/` never imports YOLO or a specific
tracker, so it works unchanged with ByteTrack, DeepSORT, or any future
`BaseTracker` implementation. Wire it in by passing an
`AnalyticsEngine` (from `analytics.factory.create_analytics_engine()`)
into `VideoProcessor(..., analytics=engine)`; omit it and nothing
changes from the plain detection/tracking behavior.

- **Zones** — any number of polygons, defined in `config/zones.json`
  (path configurable via `ANALYTICS_ZONES_CONFIG_PATH`). Per track and
  per zone: total dwell time, visit count, entry/exit time, and
  current membership — zones can overlap, and a track can be inside
  several at once.
- **Counting lines** — any number of virtual line segments in the same
  config file. Crossing detection watches for a sign change in which
  side of the line a track is on between consecutive frames; a
  crossing is only ever counted once per actual sign flip, so the same
  track can't be double-counted.
- **Occupancy** — current count, peak, running average, and total
  unique visitors, all maintained incrementally (O(1) per frame, no
  history rescans).
- **Movement heatmap** (`ANALYTICS_HEATMAP_ENABLED=true`) — positions
  accumulate into a small downscaled grid (`ANALYTICS_HEATMAP_GRID_DOWNSCALE`,
  default 8px/cell) so accumulation stays cheap over long runs; the
  colored, semi-transparent overlay (`ANALYTICS_HEATMAP_ALPHA`,
  `ANALYTICS_HEATMAP_COLORMAP`) is only rendered on frames actually
  being written or displayed.
- **Events** — structured `AnalyticsEvent` objects for zone
  entry/exit, line crossings, and track created/lost/re-identified,
  generated as a byproduct of the above with no extra bookkeeping.
- **Track history export** — `AnalyticsEngine.export_track_history()`
  builds a `TrackSummary` per track (duration, average speed, visited
  zones, direction, a continuity-based quality score) straight from
  `TrajectoryStore`'s existing points and returns structured JSON —
  computed on demand, not per frame.

## Interactive dashboard

A lightweight Streamlit UI (`dashboard/app.py`) over the same
`VideoProcessor`/`AnalyticsEngine` pipeline — it displays outputs, it
doesn't compute anything itself:

```bash
streamlit run dashboard/app.py
```

- **Sources**: upload a video file, use a webcam, or point at an RTSP
  stream, with **Start**/**Stop** controls.
- **Live view**: the same annotated frames `VideoProcessor.process()`
  already produces, streamed via its `on_frame` hook (see
  `dashboard/live_session.py`) — no separate rendering pass.
- **Live metrics**: FPS, current people, active tracks, unique
  visitors, peak/average occupancy, zone occupancy, line-crossing
  counters, and recent events — all read directly from
  `AnalyticsEngine.snapshot()` / `.line_counts()` / `.events`.
- **Movement heatmap** panel (when enabled) via
  `AnalyticsEngine.render_heatmap_image()`.
- **Scene type** preset: "Fast motion (sports / crowds)" relaxes
  ByteTrack's matching threshold and extends its lost-track buffer
  (`ByteTrackTracker(minimum_matching_threshold=0.5, lost_track_buffer=90)`)
  for footage where the default retail/CCTV tuning fragments into many
  short-lived tracks — quick camera pans or dense, fast-moving crowds
  (e.g. sports broadcasts) — plus a **Detection confidence** slider.
- The live view refreshes via `st.fragment(run_every=...)`, so only
  that section repaints on each tick — the sidebar and rest of the
  page stay still, avoiding the full-page flicker a simpler
  `st.rerun()`-per-tick loop would cause.
- Once a run finishes, PDF and CSV reports are generated automatically
  (see below), with download buttons plus an **Export Analytics
  (JSON)** button.

## Video analytics reports

`reports/` turns a finished run into downloadable reports — built
entirely from `VideoProcessingResult`, `TrajectoryStore`, and (if
used) `AnalyticsEngine` outputs; `reports/report_builder.py` only
assembles what's already been computed, it never re-derives analytics.

```python
from reports import build_report, generate_reports

report = build_report(result, processor.trajectory_store, processor.analytics)
paths = generate_reports(report, output_dir, formats=["pdf", "csv"])  # also supports "json", "excel"
```

Each report includes: total/unique visitors, active tracks, peak and
average occupancy, zone statistics, line-crossing counts, per-track
dwell time and average speed, an event-type summary, track quality
scores, and timestamps — plus the movement heatmap image (PDF) when
enabled. The dashboard generates PDF and CSV automatically after each
run; call `generate_reports(..., formats=["pdf", "csv", "json", "excel"])`
directly for the other formats (e.g. from `scripts/verify_analytics.py --export-json`).

## Performance

Everything above defaults to CPU-friendly settings: YOLO11n at 640px,
ByteTrack (no extra model weights, motion/IoU only), XVID/.avi output
encoding (more reliable across OpenCV's bundled FFmpeg builds than
mp4v/.mp4 for longer runs). On a modest CPU this comfortably sustains
real-time processing for a single camera feed; a CUDA GPU is used
automatically if available (`YOLO_DEVICE=auto`). DeepSORT and a larger
`YOLO_IMAGE_SIZE` both trade some of that speed for accuracy — enable
them per-camera where the scene actually needs it, not globally.

## Future roadmap

- **Analytics REST endpoints** — expose `AnalyticsEngine` snapshots,
  zone reports, and track-history export over `backend/api/`, once
  there's a persistence layer (Phase 8) to back them with historical
  runs rather than just the current in-memory run.
- **Historical dashboard views** — browse past runs/reports, not just
  the current live session.
- **Multi-camera configuration** — named zones/lines and per-camera
  settings, rather than one global `config/zones.json`.
- **Containerization** — a Dockerfile and compose setup are on the
  roadmap once the API surface (detection/analytics endpoints) is
  stable enough to be worth packaging; adding one earlier would just
  mean maintaining it through several breaking changes for no benefit
  yet.
- **CI pipeline** — automated test/lint runs on every push once the
  above settles.
