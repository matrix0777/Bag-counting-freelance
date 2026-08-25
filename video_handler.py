"""Video capture and output handling."""
import cv2
import numpy as np
from typing import Optional, Tuple
from pathlib import Path
from logger import setup_logger

logger = setup_logger(__name__)

class VideoHandler:
    """
    Handle video input and output operations.
    """

    def __init__(self,
                 source: str | int,
                 width: int = 1280,
                 height: int = 720,
                 fps: int = 30):
        """
        Initialize video handler.

        Args:
            source: Video source (camera index, file path, or RTSP URL)
            width: Desired frame width
            height: Desired frame height
            fps: Desired frame rate
        """
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.cap: Optional[cv2.VideoCapture] = None
        self.out: Optional[cv2.VideoWriter] = None
        self.frame_count = 0

        logger.info(f"VideoHandler initialized (source={source}, size={width}x{height}, fps={fps})")

    def open(self) -> bool:
        """
        Open the video source.

        Returns:
            True if successful, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.source)

            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {self.source}")
                return False

            # Set camera properties (only works for camera sources)
            if isinstance(self.source, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap.set(cv2.CAP_PROP_FPS, self.fps)

            # Get actual properties
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

            logger.info(f"Video opened: {actual_width}x{actual_height} @ {actual_fps:.1f} fps")

            return True

        except Exception as e:
            logger.error(f"Error opening video source: {e}", exc_info=True)
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the video source.

        Returns:
            (success, frame) tuple
        """
        if self.cap is None:
            logger.error("Video capture not initialized")
            return False, None

        try:
            ret, frame = self.cap.read()

            if ret:
                self.frame_count += 1

            return ret, frame

        except Exception as e:
            logger.error(f"Error reading frame: {e}", exc_info=True)
            return False, None

    def create_output_writer(self, output_path: str) -> bool:
        """
        Create a video writer for saving output.

        Args:
            output_path: Path to output video file

        Returns:
            True if successful, False otherwise
        """
        try:
            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

            # Use actual frame dimensions from capture
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self.cap else self.width
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self.cap else self.height
            fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap else self.fps

            # Use appropriate codec
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')

            self.out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            if not self.out.isOpened():
                logger.error(f"Failed to create video writer: {output_path}")
                return False

            logger.info(f"Output video writer created: {output_path}")
            return True

        except Exception as e:
            logger.error(f"Error creating video writer: {e}", exc_info=True)
            return False

    def write_frame(self, frame: np.ndarray) -> bool:
        """
        Write a frame to the output video.

        Args:
            frame: Frame to write

        Returns:
            True if successful, False otherwise
        """
        if self.out is None:
            return False

        try:
            self.out.write(frame)
            return True
        except Exception as e:
            logger.error(f"Error writing frame: {e}", exc_info=True)
            return False

    def release(self) -> None:
        """Release video resources."""
        try:
            if self.cap is not None:
                self.cap.release()
                logger.info(f"Released video capture (processed {self.frame_count} frames)")

            if self.out is not None:
                self.out.release()
                logger.info("Released video writer")

            cv2.destroyAllWindows()

        except Exception as e:
            logger.error(f"Error releasing resources: {e}", exc_info=True)

    def get_frame_dimensions(self) -> Tuple[int, int]:
        """
        Get actual frame dimensions.

        Returns:
            (width, height) tuple
        """
        if self.cap is None:
            return (self.width, self.height)

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)
