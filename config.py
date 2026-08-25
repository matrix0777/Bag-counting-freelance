"""Configuration management for bag counting system."""
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Central configuration class."""

    # Project paths
    BASE_DIR = Path(__file__).parent
    OUTPUT_DIR = BASE_DIR / "output"
    LOGS_DIR = BASE_DIR / "logs"
    MODELS_DIR = BASE_DIR / "models"

    # Video source
    VIDEO_SOURCE: str | int = os.getenv("VIDEO_SOURCE", "0")
    if VIDEO_SOURCE.isdigit():
        VIDEO_SOURCE = int(VIDEO_SOURCE)

    VIDEO_WIDTH: int = int(os.getenv("VIDEO_WIDTH", "1280"))
    VIDEO_HEIGHT: int = int(os.getenv("VIDEO_HEIGHT", "720"))
    VIDEO_FPS: int = int(os.getenv("VIDEO_FPS", "30"))

    # Detection parameters
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
    IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
    MODEL_PATH: str = os.getenv("MODEL_PATH", "yolov8n.pt")

    # Tracking parameters
    MAX_DISAPPEARED: int = int(os.getenv("MAX_DISAPPEARED", "30"))
    MIN_TRACK_LENGTH: int = int(os.getenv("MIN_TRACK_LENGTH", "5"))

    # Conveyor belt settings
    DETECTION_LINE_POSITION: float = float(os.getenv("DETECTION_LINE_POSITION", "0.5"))
    DIRECTION: str = os.getenv("DIRECTION", "horizontal").lower()
    COUNTING_DIRECTION: str = os.getenv("COUNTING_DIRECTION", "right").lower()

    # Output settings
    SAVE_OUTPUT_VIDEO: bool = os.getenv("SAVE_OUTPUT_VIDEO", "false").lower() == "true"
    OUTPUT_VIDEO_PATH: str = os.getenv("OUTPUT_VIDEO_PATH", "output/counted_bags.mp4")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    SHOW_VISUALIZATION: bool = os.getenv("SHOW_VISUALIZATION", "true").lower() == "true"

    # Performance settings
    SKIP_FRAMES: int = int(os.getenv("SKIP_FRAMES", "1"))
    USE_GPU: bool = os.getenv("USE_GPU", "true").lower() == "true"

    @classmethod
    def create_directories(cls) -> None:
        """Create necessary directories if they don't exist."""
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        cls.LOGS_DIR.mkdir(exist_ok=True)
        cls.MODELS_DIR.mkdir(exist_ok=True)

    @classmethod
    def validate(cls) -> None:
        """Validate configuration parameters."""
        errors = []

        if not 0.0 <= cls.CONFIDENCE_THRESHOLD <= 1.0:
            errors.append("CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")

        if not 0.0 <= cls.IOU_THRESHOLD <= 1.0:
            errors.append("IOU_THRESHOLD must be between 0.0 and 1.0")

        if not 0.0 <= cls.DETECTION_LINE_POSITION <= 1.0:
            errors.append("DETECTION_LINE_POSITION must be between 0.0 and 1.0")

        if cls.DIRECTION not in ["horizontal", "vertical"]:
            errors.append("DIRECTION must be 'horizontal' or 'vertical'")

        valid_directions = ["right", "left", "up", "down"]
        if cls.COUNTING_DIRECTION not in valid_directions:
            errors.append(f"COUNTING_DIRECTION must be one of {valid_directions}")

        if cls.SKIP_FRAMES < 1:
            errors.append("SKIP_FRAMES must be at least 1")

        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(errors))
