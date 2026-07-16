#!/usr/bin/env python3
"""
Task 4 demo — real-time object detection & tracking.

Ties together everything Task 4 asks for in one runnable script:

  1. Real-time video input from a webcam OR a video file (OpenCV).
  2. A pre-trained model (YOLO11, via YOLODetector) for object detection.
  3. Per-frame processing that detects objects and draws bounding boxes.
  4. Object tracking (ByteTrack — a SORT-family algorithm — or DeepSORT)
     that assigns persistent tracking IDs.
  5. A live window showing the output with class labels, confidence,
     and tracking IDs, updated in real time.

Usage:
    # Default webcam (device 0), ByteTrack, live window + saved output video
    python scripts/run_live_detection.py

    # A specific webcam
    python scripts/run_live_detection.py --source 1

    # A video file instead of a webcam
    python scripts/run_live_detection.py --source path/to/video.mp4

    # DeepSORT instead of the default ByteTrack
    python scripts/run_live_detection.py --tracker deepsort

    # Display only, don't write an output video file
    python scripts/run_live_detection.py --no-save

    # No GUI window (e.g. on a headless server) — still saves the video
    python scripts/run_live_detection.py --no-display

    # Stop automatically after N frames instead of waiting for 'q'/ESC
    python scripts/run_live_detection.py --max-frames 300

While the window is open, press 'q' or ESC to stop early.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_engine.detection.weights_manager import ModelWeightsUnavailableError
from ai_engine.detection.yolo_detector import YOLODetector
from ai_engine.tracking.tracker_factory import create_tracker
from ai_engine.video_processor import VideoProcessor, VideoSourceError
from config.logging_config import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Task 4: real-time object detection + tracking with live display."
    )
    parser.add_argument(
        "--source",
        default="0",
        help=(
            "Webcam device index (e.g. 0, 1) or a path to a video file. "
            "Defaults to webcam index 0."
        ),
    )
    parser.add_argument(
        "--tracker",
        choices=["bytetrack", "deepsort"],
        default=None,
        help="Tracking algorithm to use (default: settings.tracker.algorithm, 'bytetrack').",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop automatically after this many frames (default: run until 'q'/ESC or EOF).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't write an annotated output video under outputs/ — display only.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't open a live window — useful on a headless server/CI.",
    )
    args = parser.parse_args()

    configure_logging()

    try:
        detector = YOLODetector()
    except ModelWeightsUnavailableError as exc:
        print(f"\nCould not load YOLO weights:\n{exc}")
        return 1

    tracker = create_tracker(args.tracker)

    print(f"Detector: YOLODetector (device={detector.device})")
    print(f"Tracker:  {type(tracker).__name__}")
    print(f"Source:   {args.source}")
    if not args.no_display:
        print("Live window opening — press 'q' or ESC in it to stop early.")

    processor = VideoProcessor(detector=detector, tracker=tracker)

    try:
        result = processor.process(
            args.source,
            max_frames=args.max_frames,
            save_output_video=not args.no_save,
            display=not args.no_display,
        )
    except VideoSourceError as exc:
        print(f"\n{exc}")
        return 1

    print("\n--- Live Run Report ---")
    print(f"Source:                 {result.source}")
    print(f"Frames processed:       {result.total_frames_processed}")
    print(f"Total detections:       {result.total_detections}")
    print(f"Unique tracks:          {processor.trajectory_store.unique_track_count}")
    print(f"Average FPS:            {result.average_fps:.1f}")
    if result.output_video_path:
        print(f"Annotated output video: {result.output_video_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
