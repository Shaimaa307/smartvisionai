#!/usr/bin/env python3
"""
Detection + tracking + analytics pipeline verification script.

Same real-video-or-synthetic-fallback approach as
scripts/verify_tracking.py, with an AnalyticsEngine wired in on top so
you can confirm zone dwell time, line-crossing counts, occupancy
stats, events, and the movement heatmap are all being produced.

Usage:
    python scripts/verify_analytics.py
    python scripts/verify_analytics.py --video path/to/video.mp4
    python scripts/verify_analytics.py --heatmap
    python scripts/verify_analytics.py --export-json history.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_engine.detection.weights_manager import ModelWeightsUnavailableError
from ai_engine.tracking.tracker_factory import create_tracker
from ai_engine.video_processor import VideoProcessor
from analytics.factory import create_analytics_engine
from config.logging_config import configure_logging
from config.settings import settings
from scripts._verification_common import find_real_video, generate_synthetic_demo_clip


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the detection + tracking + analytics pipeline.")
    parser.add_argument("--video", help="Explicit path to a video file to test against.")
    parser.add_argument("--tracker", choices=["bytetrack", "deepsort"], default=None)
    parser.add_argument("--heatmap", action="store_true", help="Force-enable the movement heatmap overlay.")
    parser.add_argument("--export-json", help="Write the track-history JSON export to this path.")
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
            "Generating a synthetic clip to verify the PIPELINE only."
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
    analytics = create_analytics_engine()
    if args.heatmap:
        analytics.heatmap_enabled = True  # explicit CLI override

    print(f"Using tracker: {type(tracker).__name__}")
    print(f"Zones configured: {[z.id for z in analytics.zones]}")
    print(f"Lines configured: {[line.id for line in analytics.lines]}")
    print(f"Heatmap enabled: {analytics.heatmap_enabled}")

    processor = VideoProcessor(detector=detector, tracker=tracker, analytics=analytics)
    result = processor.process(video_path, max_frames=args.max_frames)

    print("\n--- Analytics Report ---")
    print(f"Frames processed:        {result.total_frames_processed}")

    snapshot = analytics.snapshot()
    print(f"Current occupancy:       {snapshot.current_count}")
    print(f"Peak occupancy:          {snapshot.peak_occupancy}")
    print(f"Average occupancy:       {snapshot.average_occupancy:.2f}")
    print(f"Total unique visitors:   {snapshot.total_unique_visitors}")
    print(f"Zone occupancy:          {snapshot.zone_occupancy}")

    print("\nLine crossing counts:")
    for line_id, counts in analytics.line_counts().items():
        print(f"  {line_id}: entering={counts.entering}, exiting={counts.exiting}, total={counts.total}")

    print(f"\nEvents generated: {len(analytics.events)}")
    for event in analytics.events[:10]:
        print(f"  {event.event_type} track={event.track_id} zone={event.zone_id} line={event.line_id}")
    if len(analytics.events) > 10:
        print(f"  ... and {len(analytics.events) - 10} more")

    if args.export_json:
        output_path = Path(args.export_json)
        analytics.export_track_history(processor.trajectory_store, output_path=output_path)
        print(f"\nTrack history exported to: {output_path}")

    if used_synthetic_fallback:
        video_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
