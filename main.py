"""Main application for bag counting system."""
import cv2
import time
import signal
import sys
from config import Config
from logger import setup_logger
from video_handler import VideoHandler
from detector import BagDetector
from tracker import CentroidTracker, BagCounter
from visualizer import Visualizer

logger = setup_logger(__name__)

class BagCountingSystem:
    """
    Main bag counting system orchestrator.
    """

    def __init__(self):
        """Initialize the bag counting system."""
        self.running = False
        self.video_handler: VideoHandler = None
        self.detector: BagDetector = None
        self.tracker: CentroidTracker = None
        self.counter: BagCounter = None
        self.frame_skip_counter = 0

        # Performance metrics
        self.fps = 0.0
        self.frame_times = []

        logger.info("=" * 60)
        logger.info("BAG COUNTING SYSTEM INITIALIZED")
        logger.info("=" * 60)

    def setup(self) -> bool:
        """
        Set up all components of the system.

        Returns:
            True if setup successful, False otherwise
        """
        try:
            # Create necessary directories
            Config.create_directories()

            # Validate configuration
            Config.validate()
            logger.info("Configuration validated successfully")

            # Initialize video handler
            self.video_handler = VideoHandler(
                source=Config.VIDEO_SOURCE,
                width=Config.VIDEO_WIDTH,
                height=Config.VIDEO_HEIGHT,
                fps=Config.VIDEO_FPS
            )

            if not self.video_handler.open():
                logger.error("Failed to open video source")
                return False

            # Initialize detector
            self.detector = BagDetector(
                model_path=Config.MODEL_PATH,
                confidence_threshold=Config.CONFIDENCE_THRESHOLD,
                iou_threshold=Config.IOU_THRESHOLD,
                use_gpu=Config.USE_GPU
            )

            # Initialize tracker
            self.tracker = CentroidTracker(
                max_disappeared=Config.MAX_DISAPPEARED,
                min_track_length=Config.MIN_TRACK_LENGTH
            )

            # Initialize counter
            self.counter = BagCounter(
                line_position=Config.DETECTION_LINE_POSITION,
                direction=Config.DIRECTION,
                counting_direction=Config.COUNTING_DIRECTION
            )

            # Set up output video writer if needed
            if Config.SAVE_OUTPUT_VIDEO:
                output_path = Config.OUTPUT_DIR / Config.OUTPUT_VIDEO_PATH
                if not self.video_handler.create_output_writer(str(output_path)):
                    logger.warning("Failed to create output video writer, continuing without saving")

            logger.info("✓ All components initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Setup failed: {e}", exc_info=True)
            return False

    def process_frame(self, frame):
        """
        Process a single frame.

        Args:
            frame: Input frame

        Returns:
            Processed frame with visualizations
        """
        frame_height, frame_width = frame.shape[:2]

        # Skip frames if configured
        self.frame_skip_counter += 1
        if self.frame_skip_counter % Config.SKIP_FRAMES != 0:
            return frame

        # Detect objects
        detections = self.detector.detect_all_objects(frame)

        # Update tracker
        tracked_objects = self.tracker.update(detections)

        # Check for line crossings and count
        for object_id, centroid in tracked_objects.items():
            is_valid = self.tracker.is_valid_track(object_id)
            self.counter.check_crossing(
                object_id=object_id,
                centroid=centroid,
                frame_shape=frame.shape,
                is_valid_track=is_valid
            )

        # Visualization
        if Config.SHOW_VISUALIZATION:
            # Draw counting line
            line_coords = self.counter.get_line_coordinates(frame.shape)
            frame = Visualizer.draw_detection_line(frame, line_coords)

            # Draw tracked objects
            frame = Visualizer.draw_detections(
                frame,
                tracked_objects,
                self.counter.counted_ids,
                self.tracker
            )

            # Draw stats
            frame = Visualizer.draw_stats(
                frame,
                total_count=self.counter.total_count,
                fps=self.fps,
                active_tracks=len(tracked_objects)
            )

        return frame

    def update_fps(self, frame_time: float) -> None:
        """
        Update FPS calculation.

        Args:
            frame_time: Time taken to process the frame
        """
        self.frame_times.append(frame_time)

        # Keep last 30 frames for averaging
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)

        avg_time = sum(self.frame_times) / len(self.frame_times)
        self.fps = 1.0 / avg_time if avg_time > 0 else 0.0

    def run(self) -> None:
        """Run the main processing loop."""
        self.running = True
        logger.info("Starting main processing loop...")
        logger.info("Press 'q' to quit, 'r' to reset counter, 's' to save screenshot")

        try:
            while self.running:
                start_time = time.time()

                # Read frame
                ret, frame = self.video_handler.read_frame()
                if not ret:
                    logger.warning("Failed to read frame, ending...")
                    break

                # Process frame
                processed_frame = self.process_frame(frame)

                # Calculate FPS
                frame_time = time.time() - start_time
                self.update_fps(frame_time)

                # Save to output video if configured
                if Config.SAVE_OUTPUT_VIDEO:
                    self.video_handler.write_frame(processed_frame)

                # Display frame
                if Config.SHOW_VISUALIZATION:
                    cv2.imshow("Bag Counting System", processed_frame)

                    # Handle keyboard input
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        logger.info("User requested quit")
                        break
                    elif key == ord('r'):
                        logger.info("User requested counter reset")
                        self.counter.reset()
                    elif key == ord('s'):
                        screenshot_path = Config.OUTPUT_DIR / f"screenshot_{int(time.time())}.jpg"
                        cv2.imwrite(str(screenshot_path), processed_frame)
                        logger.info(f"Screenshot saved: {screenshot_path}")

        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")

        except Exception as e:
            logger.error(f"Error in main loop: {e}", exc_info=True)

        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Clean up resources."""
        logger.info("Cleaning up resources...")

        if self.video_handler:
            self.video_handler.release()

        logger.info("=" * 60)
        logger.info(f"FINAL COUNT: {self.counter.total_count if self.counter else 0}")
        logger.info("=" * 60)
        logger.info("System shut down successfully")

    def signal_handler(self, signum, frame) -> None:
        """Handle system signals for graceful shutdown."""
        logger.info(f"Received signal {signum}")
        self.running = False


def main():
    """Main entry point."""
    system = BagCountingSystem()

    # Set up signal handlers
    signal.signal(signal.SIGINT, system.signal_handler)
    signal.signal(signal.SIGTERM, system.signal_handler)

    # Set up and run
    if system.setup():
        system.run()
    else:
        logger.error("System setup failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
