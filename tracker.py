"""Object tracking and counting logic."""
from typing import Dict, List, Tuple, Set
from collections import OrderedDict
import numpy as np
from scipy.spatial import distance as dist
from logger import setup_logger

logger = setup_logger(__name__)

class CentroidTracker:
    """
    Track objects using centroid tracking algorithm.
    Assigns unique IDs to detected objects and tracks them across frames.
    """

    def __init__(self, max_disappeared: int = 30, min_track_length: int = 5):
        """
        Initialize the centroid tracker.

        Args:
            max_disappeared: Maximum consecutive frames an object can be missing
            min_track_length: Minimum frames an object must be tracked to be valid
        """
        self.next_object_id = 0
        self.objects: OrderedDict[int, np.ndarray] = OrderedDict()
        self.disappeared: Dict[int, int] = {}
        self.track_history: Dict[int, List[np.ndarray]] = {}
        self.max_disappeared = max_disappeared
        self.min_track_length = min_track_length

        logger.info(f"CentroidTracker initialized (max_disappeared={max_disappeared}, "
                   f"min_track_length={min_track_length})")

    def register(self, centroid: np.ndarray) -> int:
        """
        Register a new object with the next available ID.

        Args:
            centroid: (x, y) coordinates of object center

        Returns:
            Assigned object ID
        """
        object_id = self.next_object_id
        self.objects[object_id] = centroid
        self.disappeared[object_id] = 0
        self.track_history[object_id] = [centroid]
        self.next_object_id += 1

        logger.debug(f"Registered new object ID {object_id} at {centroid}")
        return object_id

    def deregister(self, object_id: int) -> None:
        """
        Deregister an object that has disappeared.

        Args:
            object_id: ID of object to deregister
        """
        logger.debug(f"Deregistering object ID {object_id} "
                    f"(track_length={len(self.track_history.get(object_id, []))})")

        del self.objects[object_id]
        del self.disappeared[object_id]
        # Keep track history for analysis

    def update(self, detections: np.ndarray) -> OrderedDict[int, np.ndarray]:
        """
        Update tracked objects with new detections.

        Args:
            detections: Array of shape (N, 4) with [x1, y1, x2, y2] bounding boxes

        Returns:
            OrderedDict mapping object IDs to their centroids
        """
        # Handle case with no detections
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            return self.objects

        # Calculate centroids from bounding boxes
        input_centroids = np.zeros((len(detections), 2), dtype="float")
        for i, (x1, y1, x2, y2) in enumerate(detections):
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            input_centroids[i] = (cx, cy)

        # Handle case with no existing objects
        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid)
        else:
            # Match existing objects to new detections
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Compute distance matrix
            D = dist.cdist(np.array(object_centroids), input_centroids)

            # Find minimum distances
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows: Set[int] = set()
            used_cols: Set[int] = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                # Update existing object
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                self.track_history[object_id].append(input_centroids[col])

                used_rows.add(row)
                used_cols.add(col)

            # Handle disappeared objects
            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            # Register new objects
            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self.register(input_centroids[col])

        return self.objects

    def get_track_length(self, object_id: int) -> int:
        """
        Get the tracking history length for an object.

        Args:
            object_id: Object ID

        Returns:
            Number of frames the object has been tracked
        """
        return len(self.track_history.get(object_id, []))

    def is_valid_track(self, object_id: int) -> bool:
        """
        Check if an object has been tracked long enough to be valid.

        Args:
            object_id: Object ID

        Returns:
            True if track length meets minimum requirement
        """
        return self.get_track_length(object_id) >= self.min_track_length


class BagCounter:
    """
    Count bags crossing a detection line on a conveyor belt.
    """

    def __init__(self,
                 line_position: float,
                 direction: str = "horizontal",
                 counting_direction: str = "right"):
        """
        Initialize the bag counter.

        Args:
            line_position: Position of counting line (0.0 to 1.0)
            direction: "horizontal" or "vertical" line orientation
            counting_direction: "right", "left", "up", or "down"
        """
        self.line_position = line_position
        self.direction = direction
        self.counting_direction = counting_direction
        self.counted_ids: Set[int] = set()
        self.total_count = 0
        self.previous_positions: Dict[int, Tuple[float, float]] = {}

        logger.info(f"BagCounter initialized (line_pos={line_position}, "
                   f"direction={direction}, counting={counting_direction})")

    def get_line_coordinates(self, frame_shape: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        Get start and end coordinates of the counting line.

        Args:
            frame_shape: (height, width) of frame

        Returns:
            ((x1, y1), (x2, y2)) line coordinates
        """
        height, width = frame_shape[:2]

        if self.direction == "horizontal":
            y = int(height * self.line_position)
            return ((0, y), (width, y))
        else:  # vertical
            x = int(width * self.line_position)
            return ((x, 0), (x, height))

    def check_crossing(self,
                      object_id: int,
                      centroid: np.ndarray,
                      frame_shape: Tuple[int, int],
                      is_valid_track: bool) -> bool:
        """
        Check if an object has crossed the counting line.

        Args:
            object_id: Tracked object ID
            centroid: Current (x, y) position
            frame_shape: (height, width) of frame
            is_valid_track: Whether the track is valid for counting

        Returns:
            True if object crossed the line and should be counted
        """
        if not is_valid_track or object_id in self.counted_ids:
            return False

        height, width = frame_shape[:2]
        cx, cy = centroid

        # Get previous position
        if object_id not in self.previous_positions:
            self.previous_positions[object_id] = (cx, cy)
            return False

        prev_cx, prev_cy = self.previous_positions[object_id]
        self.previous_positions[object_id] = (cx, cy)

        # Check if crossed the line
        crossed = False

        if self.direction == "horizontal":
            line_y = height * self.line_position

            if self.counting_direction == "down":
                crossed = prev_cy < line_y <= cy
            else:  # up
                crossed = prev_cy > line_y >= cy

        else:  # vertical
            line_x = width * self.line_position

            if self.counting_direction == "right":
                crossed = prev_cx < line_x <= cx
            else:  # left
                crossed = prev_cx > line_x >= cx

        if crossed:
            self.counted_ids.add(object_id)
            self.total_count += 1
            logger.info(f"✓ Bag #{self.total_count} counted (ID: {object_id})")
            return True

        return False

    def reset(self) -> None:
        """Reset the counter."""
        self.counted_ids.clear()
        self.total_count = 0
        self.previous_positions.clear()
        logger.info("Counter reset")
