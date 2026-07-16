"""
Centralized application configuration.

Every configurable value in the platform (paths, thresholds, DB settings,
tracker parameters, dataset locations, etc.) is defined here and sourced
from environment variables / a .env file. Nothing in the rest of the
codebase should hardcode a path, threshold, or credential — it should
import `settings` from this module instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class DatasetSettings(BaseSettings):
    """Configuration for the datasets/ directory and auto-detection."""

    model_config = SettingsConfigDict(env_prefix="DATASET_")

    root_dir: Path = Field(default=BASE_DIR / "datasets")
    mot17_subdir: str = Field(default="MOT17")
    mot20_subdir: str = Field(default="MOT20")
    custom_videos_subdir: str = Field(default="custom_videos")

    supported_video_extensions: tuple[str, ...] = Field(
        default=(".mp4", ".avi", ".mov", ".mkv")
    )


class YoloSettings(BaseSettings):
    """AI detection engine configuration."""

    model_config = SettingsConfigDict(env_prefix="YOLO_")

    model_path: Path = Field(default=BASE_DIR / "ai_engine" / "detection" / "weights" / "yolo11n.pt")
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum detection confidence kept. Raised from the original "
            "0.45 to cut down false positives (shadows, reflections, "
            "partial objects) on general CCTV/surveillance footage, which "
            "tends to be noisier than curated retail camera angles."
        ),
    )
    iou_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "NMS IoU threshold: boxes overlapping more than this are "
            "merged into one. Slightly higher than the original 0.45 so "
            "people standing close together in crowded scenes are less "
            "likely to be collapsed into a single detection."
        ),
    )
    target_classes: tuple[str, ...] = Field(default=("person",))
    device: Literal["cpu", "cuda", "auto"] = Field(default="auto")
    image_size: int = Field(
        default=640,
        description=(
            "Inference resolution (imgsz) YOLO resizes frames to. 640 is "
            "the fast CPU-friendly default. Raise to 960/1280 for wide-area "
            "shots with small/distant subjects (crowd monitoring, public "
            "space cameras mounted high up) — improves small-object recall "
            "at a real CPU cost, so it's opt-in rather than the default."
        ),
    )
    max_detections: int = Field(
        default=300,
        description="Upper bound on detections returned per frame (Ultralytics max_det).",
    )
    agnostic_nms: bool = Field(
        default=True,
        description=(
            "Class-agnostic NMS. With a single target class (person) this "
            "is a no-op today, but keeps false-positive suppression correct "
            "if additional classes are ever enabled."
        ),
    )
    min_box_area: float = Field(
        default=300.0,
        ge=0.0,
        description=(
            "Detections smaller than this many square pixels are dropped "
            "after NMS. Cheap final filter for the tiny, low-confidence "
            "boxes (background clutter, motion noise) that confidence "
            "thresholding alone doesn't always catch. Set to 0 to disable."
        ),
    )


class TrackerSettings(BaseSettings):
    """Multi-object tracking configuration (DeepSORT / ByteTrack)."""

    model_config = SettingsConfigDict(env_prefix="TRACKER_")

    algorithm: Literal["deepsort", "bytetrack"] = Field(default="bytetrack")
    max_age: int = Field(
        default=30,
        description=(
            "Frames a track is kept alive with no matching detection before "
            "being dropped (ByteTrack: lost_track_buffer; DeepSORT: max_age). "
            "Higher values survive longer occlusions but risk re-using a "
            "stale track's ID for an unrelated object that later appears in "
            "roughly the same place."
        ),
    )
    min_hits: int = Field(
        default=3,
        description=(
            "DeepSORT only (n_init): consecutive matched frames required "
            "before a new track is confirmed and returned to callers. "
            "Filters out one-off false-positive detections before they ever "
            "get an ID."
        ),
    )
    iou_threshold: float = Field(default=0.3)
    high_score_threshold: float = Field(
        default=0.6,
        description=(
            "ByteTrack's track_activation_threshold: detections at/above "
            "this confidence are matched first (stage 1) and are eligible "
            "to start brand-new tracks. Detections below it (but still "
            "above the detector's own confidence_threshold) are only used "
            "in stage 2, to recover tracks — e.g. partially occluded people "
            "— that stage 1 missed; they can never spawn a new ID on their "
            "own. Raising this value is the single biggest lever for "
            "cutting down spurious tracks caused by low-confidence noise."
        ),
    )
    minimum_matching_threshold: float = Field(
        default=0.8,
        description=(
            "ByteTrack's minimum IoU required to associate a detection with "
            "an existing track between frames. Lower it a little (e.g. 0.7) "
            "for fast-moving subjects whose boxes shift a lot frame-to-frame "
            "and are otherwise losing their ID and re-appearing as a new one."
        ),
    )
    bytetrack_minimum_consecutive_frames: int = Field(
        default=1,
        description=(
            "ByteTrack only: consecutive matched frames required before a "
            "new track is activated and returned to callers (mirrors "
            "DeepSORT's min_hits). Default of 1 activates instantly, "
            "matching the original behavior. Raise to 2-3 for noisy or "
            "crowded scenes (e.g. crowd monitoring, busy CCTV) to suppress "
            "flickering, one-frame false-positive tracks — at the cost of a "
            "short delay before a genuinely new person gets an ID."
        ),
    )


class DatabaseSettings(BaseSettings):
    """Database connection configuration."""

    model_config = SettingsConfigDict(env_prefix="DB_")

    driver: Literal["sqlite", "postgresql"] = Field(default="sqlite")
    sqlite_path: Path = Field(default=BASE_DIR / "backend" / "database" / "app.db")
    host: str = Field(default="localhost")
    port: int = Field(default=5432)
    name: str = Field(default="smartvisionai")
    user: str = Field(default="postgres")
    password: str = Field(default="")

    @property
    def url(self) -> str:
        if self.driver == "sqlite":
            return f"sqlite:///{self.sqlite_path}"
        return f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


class AuthSettings(BaseSettings):
    """JWT authentication configuration."""

    model_config = SettingsConfigDict(env_prefix="AUTH_")

    secret_key: str = Field(default="CHANGE_ME_IN_PRODUCTION")
    algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=60)


class VideoSettings(BaseSettings):
    """Video / stream ingestion configuration."""

    model_config = SettingsConfigDict(env_prefix="VIDEO_")

    default_fps: int = Field(default=25)
    frame_resize_width: int = Field(default=960)
    rtsp_reconnect_seconds: int = Field(default=5)
    rtsp_max_reconnect_attempts: int = Field(default=3)
    output_dir: Path = Field(default=BASE_DIR / "outputs")
    output_codec: str = Field(
        default="XVID",
        description=(
            "FourCC codec for annotated output videos. XVID (paired with "
            "a .avi container, see VideoProcessor) is far more reliable "
            "across OpenCV's bundled FFmpeg builds — especially on Windows "
            "— than mp4v/.mp4 for longer videos, which can silently fail "
            "to write frames partway through."
        ),
    )
    output_extension: str = Field(default=".avi")


class AnnotationSettings(BaseSettings):
    """Frame-annotation and trajectory-trail rendering configuration."""

    model_config = SettingsConfigDict(env_prefix="ANNOTATION_")

    show_trails: bool = Field(
        default=True,
        description="Draw a fading per-track motion trail behind each tracked box.",
    )
    trail_length: int = Field(
        default=30,
        ge=0,
        description=(
            "Number of recent trajectory points kept visible per track "
            "(older points fade out and drop off). 0 disables trails "
            "without needing show_trails=False. Larger values show a "
            "longer path history at a small, constant per-frame draw cost."
        ),
    )
    box_thickness: int = Field(default=2, ge=1)
    font_scale: float = Field(default=0.55, gt=0.0)


class AnalyticsSettings(BaseSettings):
    """Zone/line/occupancy/event analytics and movement-heatmap configuration."""

    model_config = SettingsConfigDict(env_prefix="ANALYTICS_")

    enabled: bool = Field(
        default=False,
        description=(
            "Master switch for zone analytics, line-crossing counting, "
            "occupancy tracking, and event detection. Off by default "
            "since it's only useful once zones/lines are actually "
            "configured (see zones_config_path). The movement heatmap "
            "has its own separate switch (heatmap_enabled) since it's "
            "useful with zero zones/lines configured."
        ),
    )
    zones_config_path: Path = Field(
        default=BASE_DIR / "config" / "zones.json",
        description="JSON file defining polygonal zones and counting lines. See config/zones.json.",
    )
    heatmap_enabled: bool = Field(
        default=False, description="Accumulate and overlay a movement density heatmap."
    )
    heatmap_alpha: float = Field(
        default=0.45, ge=0.0, le=1.0, description="Heatmap overlay transparency (0=invisible, 1=opaque)."
    )
    heatmap_colormap: str = Field(
        default="JET",
        description="Any OpenCV colormap name, e.g. JET, HOT, TURBO, VIRIDIS (maps to cv2.COLORMAP_<NAME>).",
    )
    heatmap_grid_downscale: int = Field(
        default=8,
        ge=1,
        description=(
            "Heatmap accumulates into a grid downscaled by this factor "
            "relative to the source frame (e.g. 8 -> a 1920x1080 frame "
            "uses a 240x135 grid) to keep accumulation and normalization "
            "cheap regardless of run length."
        ),
    )
    heatmap_decay: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Per-frame multiplicative decay applied to the heatmap grid "
            "before recording new points. 1.0 (default) is pure lifetime "
            "accumulation; lower values (e.g. 0.995) make the heatmap "
            "favor recent activity over the full run's history."
        ),
    )


class Settings(BaseSettings):
    """Root settings object aggregating all sub-configurations."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "SmartVisionAI"
    environment: Literal["development", "production", "testing"] = "development"
    log_level: str = "INFO"
    log_dir: Path = BASE_DIR / "logs"

    dataset: DatasetSettings = DatasetSettings()
    yolo: YoloSettings = YoloSettings()
    tracker: TrackerSettings = TrackerSettings()
    database: DatabaseSettings = DatabaseSettings()
    auth: AuthSettings = AuthSettings()
    video: VideoSettings = VideoSettings()
    annotation: AnnotationSettings = AnnotationSettings()
    analytics: AnalyticsSettings = AnalyticsSettings()


settings = Settings()
