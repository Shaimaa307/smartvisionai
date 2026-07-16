#!/usr/bin/env python3
"""
Detection pipeline verification script.

Looks for a real video under datasets/custom_videos/ (via
DatasetLocator, same mechanism used for MOT17/MOT20). If found, runs
the real YOLODetector against it. If nothing is found, generates a
synthetic demo clip purely so the pipeline itself can still be proven
end-to-end, and says so clearly.

Usage:
    python scripts/verify_detection.py
    python scripts/verify_detection.py --video path/to/video.mp4
    python scripts/verify_detection.py --max-frames 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_engine.detection.weights_manager import ModelWeightsUnavailableError
from ai_engine.video_processor import VideoProcessor
from config.logging_config import configure_logging
from scripts._verification_common import find_real_video, generate_synthetic_demo_clip


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the YOLO detection pipeline.")
    parser.add_argument("--video", help="Explicit path to a video file to test against.")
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
            "Generating a synthetic clip to verify the PIPELINE only "
            "(this will not demonstrate real person detection accuracy).\n"
            "Place a real .mp4/.avi/.mov/.mkv there and re-run this script "
            "to verify actual detection."
        )
        video_path = generate_synthetic_demo_clip()
        used_synthetic_fallback = True

    try:
        from ai_engine.detection.yolo_detector import YOLODetector

        detector = YOLODetector()
    except ModelWeightsUnavailableError as exc:
        print(f"\nCould not load YOLO weights:\n{exc}")
        return 1

    processor = VideoProcessor(detector=detector)
    result = processor.process(video_path, max_frames=args.max_frames)

    print("\n--- Detection Report ---")
    print(f"Source:                 {result.source}")
    print(f"Synthetic fallback used: {used_synthetic_fallback}")
    print(f"Frames processed:       {result.total_frames_processed}")
    print(f"Frames with detections: {result.frames_with_detections}")
    print(f"Total detections:       {result.total_detections}")
    print(f"Average confidence:     {result.average_confidence:.2f}")
    print(f"Processing time:        {result.processing_time_seconds:.2f}s")
    print(f"Average FPS:            {result.average_fps:.1f}")
    print(f"Annotated output video: {result.output_video_path}")

    if used_synthetic_fallback:
        video_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
