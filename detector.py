"""YOLO-based object detection for bags."""
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path
from logger import setup_logger
from config import Config

logger = setup_logger(__name__)

class BagDetector:
    """
    YOLO-based detector for bags on conveyor belts.
    """

    def __init__(self,
                 model_path: str,
                 confidence_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 use_gpu: bool = True):
        """
        Initialize the bag detector.

        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            use_gpu: Whether to use GPU if available
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        # Check GPU availability
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

        if use_gpu and self.device == "cpu":
            logger.warning("GPU requested but not available, using CPU")

        logger.info(f"Using device: {self.device}")

        # Load model
        try:
            self.model = YOLO(model_path)
            self.model.to(self.device)
            logger.info(f"Loaded YOLO model: {model_path}")
            logger.info(f"Model classes: {self.model.names}")
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            raise

        # Define target classes for bags
        # COCO classes that represent bags: backpack (24), handbag (26), suitcase (28)
        self.target_classes = [24, 26, 28]
        logger.info(f"Target detection classes: {[self.model.names[c] for c in self.target_classes]}")

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect bags in a frame.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Array of shape (N, 4) with [x1, y1, x2, y2] bounding boxes
        """
        try:
            # Run inference
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False,
                device=self.device
            )[0]

            # Extract bounding boxes for target classes
            detections = []

            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                confidences = results.boxes.conf.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls in zip(boxes, confidences, classes):
                    # Accept all classes (for generic object counting)
                    # Or filter for specific bag classes: if cls in self.target_classes
                    detections.append(box)
                    logger.debug(f"Detected {self.model.names.get(cls, 'object')} "
                               f"with confidence {conf:.2f}")

            return np.array(detections) if detections else np.array([])

        except Exception as e:
            logger.error(f"Detection error: {e}", exc_info=True)
            return np.array([])

    def detect_all_objects(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect all objects (not just bags) in a frame.
        Useful for counting generic items on conveyor belts.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Array of shape (N, 4) with [x1, y1, x2, y2] bounding boxes
        """
        try:
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False,
                device=self.device
            )[0]

            detections = []

            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                detections = boxes.tolist()

            return np.array(detections) if detections else np.array([])

        except Exception as e:
            logger.error(f"Detection error: {e}", exc_info=True)
            return np.array([])
