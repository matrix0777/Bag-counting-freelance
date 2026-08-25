"""Visualization utilities for bag counting."""
import cv2
import numpy as np
from typing import Dict, Tuple
from collections import OrderedDict

class Visualizer:
    """
    Handle visualization of detections, tracking, and counting.
    """

    # Color scheme
    COLOR_LINE = (0, 255, 255)  # Yellow
    COLOR_BBOX = (0, 255, 0)  # Green
    COLOR_COUNTED = (255, 0, 0)  # Blue
    COLOR_TEXT_BG = (0, 0, 0)  # Black
    COLOR_TEXT = (255, 255, 255)  # White
    COLOR_STATS_BG = (50, 50, 50)  # Dark gray

    @staticmethod
    def draw_detection_line(frame: np.ndarray,
                           line_coords: Tuple[Tuple[int, int], Tuple[int, int]],
                           thickness: int = 3) -> np.ndarray:
        """
        Draw the counting line on the frame.

        Args:
            frame: Input frame
            line_coords: ((x1, y1), (x2, y2)) line coordinates
            thickness: Line thickness

        Returns:
            Frame with line drawn
        """
        pt1, pt2 = line_coords
        cv2.line(frame, pt1, pt2, Visualizer.COLOR_LINE, thickness)

        # Add label
        label_pos = (pt1[0] + 10, pt1[1] - 10 if pt1[1] > 30 else pt1[1] + 30)
        Visualizer._draw_text_with_background(
            frame,
            "COUNTING LINE",
            label_pos,
            Visualizer.COLOR_LINE,
            scale=0.6
        )

        return frame

    @staticmethod
    def draw_detections(frame: np.ndarray,
                       tracked_objects: OrderedDict[int, np.ndarray],
                       counted_ids: set,
                       tracker) -> np.ndarray:
        """
        Draw bounding boxes and IDs for tracked objects.

        Args:
            frame: Input frame
            tracked_objects: Dict mapping object IDs to centroids
            counted_ids: Set of IDs that have been counted
            tracker: CentroidTracker instance for track history

        Returns:
            Frame with detections drawn
        """
        for object_id, centroid in tracked_objects.items():
            # Choose color based on counted status
            color = Visualizer.COLOR_COUNTED if object_id in counted_ids else Visualizer.COLOR_BBOX

            # Draw centroid
            cx, cy = int(centroid[0]), int(centroid[1])
            cv2.circle(frame, (cx, cy), 5, color, -1)

            # Draw tracking trail if available
            if object_id in tracker.track_history and len(tracker.track_history[object_id]) > 1:
                points = tracker.track_history[object_id]
                for i in range(1, len(points)):
                    if i >= len(points):
                        break
                    pt1 = tuple(map(int, points[i - 1]))
                    pt2 = tuple(map(int, points[i]))
                    cv2.line(frame, pt1, pt2, color, 2)

            # Draw ID label
            label = f"ID: {object_id}"
            if object_id in counted_ids:
                label += " ✓"

            # Position label above centroid
            label_pos = (cx - 30, cy - 15)
            Visualizer._draw_text_with_background(frame, label, label_pos, color, scale=0.5)

        return frame

    @staticmethod
    def draw_stats(frame: np.ndarray,
                  total_count: int,
                  fps: float,
                  active_tracks: int) -> np.ndarray:
        """
        Draw statistics overlay on the frame.

        Args:
            frame: Input frame
            total_count: Total bags counted
            fps: Current FPS
            active_tracks: Number of active tracks

        Returns:
            Frame with stats overlay
        """
        height = frame.shape[0]

        # Create semi-transparent overlay for stats panel
        overlay = frame.copy()
        panel_height = 120
        cv2.rectangle(overlay, (10, height - panel_height - 10),
                     (350, height - 10), Visualizer.COLOR_STATS_BG, -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Draw stats text
        stats = [
            f"TOTAL COUNT: {total_count}",
            f"FPS: {fps:.1f}",
            f"ACTIVE TRACKS: {active_tracks}"
        ]

        y_offset = height - panel_height + 10
        for stat in stats:
            Visualizer._draw_text(frame, stat, (20, y_offset),
                                Visualizer.COLOR_TEXT, scale=0.8, thickness=2)
            y_offset += 35

        return frame

    @staticmethod
    def draw_bounding_boxes(frame: np.ndarray,
                           detections: np.ndarray,
                           color: Tuple[int, int, int] = None) -> np.ndarray:
        """
        Draw bounding boxes for raw detections.

        Args:
            frame: Input frame
            detections: Array of [x1, y1, x2, y2] boxes
            color: Box color (default: green)

        Returns:
            Frame with boxes drawn
        """
        if color is None:
            color = Visualizer.COLOR_BBOX

        for box in detections:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        return frame

    @staticmethod
    def _draw_text_with_background(frame: np.ndarray,
                                  text: str,
                                  position: Tuple[int, int],
                                  text_color: Tuple[int, int, int],
                                  bg_color: Tuple[int, int, int] = None,
                                  scale: float = 0.6,
                                  thickness: int = 1) -> None:
        """Draw text with a background rectangle."""
        if bg_color is None:
            bg_color = Visualizer.COLOR_TEXT_BG

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)

        # Draw background rectangle
        x, y = position
        cv2.rectangle(frame,
                     (x - 5, y - text_height - 5),
                     (x + text_width + 5, y + baseline + 5),
                     bg_color, -1)

        # Draw text
        cv2.putText(frame, text, position, font, scale, text_color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_text(frame: np.ndarray,
                  text: str,
                  position: Tuple[int, int],
                  color: Tuple[int, int, int],
                  scale: float = 0.6,
                  thickness: int = 1) -> None:
        """Draw text without background."""
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                   scale, color, thickness, cv2.LINE_AA)
