#!/usr/bin/env python3
"""
Detection + tracking pipeline verification script.

Same real-video-or-synthetic-fallback approach as
scripts/verify_detection.py, but wires in a tracker on top of YOLO so
you can confirm persistent track IDs and trajectories are being
produced correctly.

Usage:
    python scripts/verify_tracking.py
    python scripts/verify_tracking.py --video path/to/video.mp4
    python scripts/verify_tracking.py --tracker deepsort
    python scripts/verify_tracking.py --max-frames 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_engine.detection.weights_manager import ModelWeightsUnavailableError
from ai_engine.tracking.tracker_factory import create_tracker
from ai_engine.video_processor import VideoProcessor
from config.logging_config import configure_logging
from scripts._verification_common import find_real_video, generate_synthetic_demo_clip


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the detection + tracking pipeline.")
    parser.add_argument("--video", help="Explicit path to a video file to test against.")
    parser.add_argument("--tracker", choices=["bytetrack", "deepsort"], default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    configure_logging()

    real_video = find_real_video(args.video)
    used_synthetic_fallback = False

    if real_video is not None:
        video_path = real_video
        print(f"Using real video: {video_path}")
    else:
        print(
            "No real video found under datasets/custom_videos/. "
            "Generating a synthetic clip to verify the PIPELINE only.\n"
            "Place a real video there and re-run to verify real tracking."
        )
        video_path = generate_synthetic_demo_clip()
        used_synthetic_fallback = True

    try:
        from ai_engine.detection.yolo_detector import YOLODetector

        detector = YOLODetector()
    except ModelWeightsUnavailableError as exc:
        print(f"\nCould not load YOLO weights:\n{exc}")
        return 1

    tracker = create_tracker(args.tracker)
    print(f"Using tracker: {type(tracker).__name__}")

    processor = VideoProcessor(detector=detector, tracker=tracker)
    result = processor.process(video_path, max_frames=args.max_frames)

    print("\n--- Tracking Report ---")
    print(f"Source:                 {result.source}")
    print(f"Synthetic fallback used: {used_synthetic_fallback}")
    print(f"Frames processed:       {result.total_frames_processed}")
    print(f"Total detections:       {result.total_detections}")
    print(f"Unique tracks (people): {processor.trajectory_store.unique_track_count}")
    print(f"Average FPS:            {result.average_fps:.1f}")
    print(f"Annotated output video: {result.output_video_path}")

    print("\nPer-track summary:")
    for track_id, trajectory in sorted(processor.trajectory_store.all_trajectories().items()):
        print(
            f"  Track {track_id}: {len(trajectory.points)} point(s), "
            f"frames {trajectory.first_seen_frame}-{trajectory.last_seen_frame}, "
            f"duration {trajectory.duration_seconds:.2f}s"
        )

    if used_synthetic_fallback:
        video_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
