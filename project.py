import os
import zipfile
from pathlib import Path
import tempfile
import shutil

def create_bag_counting_system_zip():
    """Create a complete zip file of the bag counting system"""
    
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    project_dir = Path(temp_dir) / "bag_counting_system"
    project_dir.mkdir(parents=True)
    
    # Create subdirectories
    (project_dir / "models").mkdir(exist_ok=True)
    (project_dir / "output" / "csv").mkdir(parents=True, exist_ok=True)
    (project_dir / "output" / "logs").mkdir(parents=True, exist_ok=True)
    (project_dir / "output" / "frames").mkdir(parents=True, exist_ok=True)
    (project_dir / "tests").mkdir(exist_ok=True)
    
    # File contents
    files = {
        # Main files
        "main.py": '''#!/usr/bin/env python3
"""
Main entry point for the Bag Counting System
Real-time bag counting on conveyor belt using YOLO
"""

import sys
import signal
import time
from pathlib import Path
import threading
from datetime import datetime

import cv2
import yaml
from loguru import logger

from bag_counter import BagCounter
from camera_handler import CameraHandler
from data_logger import DataLogger
from utils import setup_directories, load_config


class BagCountingSystem:
    """Main system class orchestrating the bag counting process"""
    
    def __init__(self, config_path='config.yaml'):
        """Initialize the system with configuration"""
        self.config = load_config(config_path)
        self.running = False
        self.frame_count = 0
        
        # Setup directories
        setup_directories()
        
        # Initialize components
        self.camera = CameraHandler(self.config['camera'])
        self.bag_counter = BagCounter(self.config['yolo'], self.config['counting'])
        self.data_logger = DataLogger(self.config['output'])
        
        # Setup logging
        logger.add(self.config['output']['log_path'], rotation="500 MB")
        logger.info("Bag Counting System initialized successfully")
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
    
    def start(self):
        """Start the bag counting system"""
        if self.running:
            logger.warning("System is already running")
            return
        
        logger.info("Starting bag counting system...")
        self.running = True
        
        # Start camera
        if not self.camera.start():
            logger.error("Failed to start camera")
            self.running = False
            return
        
        # Initialize counting
        self.bag_counter.initialize()
        
        # Main processing loop
        try:
            while self.running:
                # Capture frame
                frame = self.camera.capture()
                if frame is None:
                    logger.warning("Failed to capture frame")
                    time.sleep(0.01)
                    continue
                
                # Process frame for bag detection and counting
                processed_frame, count = self.bag_counter.process_frame(frame)
                
                # Log count if detected
                if count > 0:
                    self.data_logger.log_bag_count(count, 
                                                  timestamp=datetime.now(),
                                                  frame_num=self.frame_count)
                    logger.info(f"Bag detected! Count: {count}")
                
                # Optional: Save frame with annotations
                if self.config['output']['save_frames'] and self.frame_count % 10 == 0:
                    self.save_annotated_frame(processed_frame)
                
                # Display frame (optional)
                if self.config['camera'].get('display', True):
                    cv2.imshow('Bag Counter', processed_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("User requested shutdown via 'q' key")
                        break
                
                self.frame_count += 1
                
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
        finally:
            self.stop()
    
    def stop(self):
        """Stop the system and cleanup resources"""
        if not self.running:
            return
        
        logger.info("Stopping bag counting system...")
        self.running = False
        
        # Stop camera
        if hasattr(self, 'camera'):
            self.camera.stop()
        
        # Save final data
        if hasattr(self, 'data_logger'):
            self.data_logger.close()
        
        # Release resources
        cv2.destroyAllWindows()
        
        logger.info("System stopped successfully")
        
        # Generate summary report
        self.generate_report()
    
    def save_annotated_frame(self, frame):
        """Save annotated frame to disk"""
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{self.config['output']['frames_path']}/frame_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            logger.debug(f"Saved frame: {filename}")
        except Exception as e:
            logger.error(f"Error saving frame: {e}")
    
    def generate_report(self):
        """Generate summary report"""
        try:
            summary = self.data_logger.get_summary()
            logger.info("=" * 50)
            logger.info("SYSTEM SUMMARY REPORT")
            logger.info("=" * 50)
            logger.info(f"Total bags counted: {summary['total_bags']}")
            logger.info(f"Total processing time: {summary['total_time']:.2f} seconds")
            logger.info(f"Average count per frame: {summary['avg_per_frame']:.2f}")
            logger.info(f"Peak count: {summary['peak_count']}")
            logger.info(f"CSV file: {self.config['output']['csv_path']}")
            logger.info("=" * 50)
        except Exception as e:
            logger.error(f"Error generating report: {e}")


def main():
    """Main entry point"""
    try:
        # Check for config file
        config_path = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
        
        if not Path(config_path).exists():
            logger.error(f"Configuration file not found: {config_path}")
            sys.exit(1)
        
        # Create and start system
        system = BagCountingSystem(config_path)
        system.start()
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
''',

        "bag_counter.py": '''"""
Bag detection and counting module using YOLO
"""

import cv2
import numpy as np
from ultralytics import YOLO
from loguru import logger
import time
from collections import deque


class BagCounter:
    """Handles bag detection and counting using YOLO"""
    
    def __init__(self, yolo_config, counting_config):
        self.yolo_config = yolo_config
        self.counting_config = counting_config
        self.model = None
        self.class_names = []
        
        # Counting state
        self.initialized = False
        self.counted_ids = set()
        self.tracked_objects = {}
        self.frame_width = 0
        self.frame_height = 0
        self.counter_line = 0
        
        # Performance tracking
        self.fps = 0
        self.last_time = time.time()
        self.frame_times = deque(maxlen=30)
    
    def initialize(self):
        """Initialize YOLO model and counting parameters"""
        try:
            # Load YOLO model
            model_path = self.yolo_config.get('model', 'yolov8n.pt')
            logger.info(f"Loading YOLO model: {model_path}")
            
            self.model = YOLO(model_path)
            self.class_names = self.model.names
            
            self.initialized = True
            logger.info("YOLO model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error initializing YOLO model: {e}")
            raise
    
    def process_frame(self, frame):
        """
        Process a single frame for bag detection and counting
        
        Args:
            frame: Input image frame
        
        Returns:
            tuple: (annotated_frame, count)
        """
        if not self.initialized:
            logger.error("Bag counter not initialized")
            return frame, 0
        
        self.frame_height, self.frame_width = frame.shape[:2]
        
        # Define Region of Interest (ROI)
        roi = self.get_roi(frame)
        
        # Run YOLO detection on ROI
        results = self.model(roi, 
                            conf=self.yolo_config['confidence_threshold'],
                            iou=self.yolo_config['iou_threshold'],
                            verbose=False)
        
        # Process detections
        detections = self.process_detections(results, roi)
        
        # Update tracking and counting
        count = self.update_tracking(detections)
        
        # Annotate frame
        annotated_frame = self.annotate_frame(frame, detections, count)
        
        # Update FPS
        self.update_fps()
        
        return annotated_frame, count
    
    def get_roi(self, frame):
        """Extract region of interest from frame"""
        h, w = frame.shape[:2]
        config = self.counting_config['region_of_interest']
        
        x1 = int(w * config['x1'])
        y1 = int(h * config['y1'])
        x2 = int(w * config['x2'])
        y2 = int(h * config['y2'])
        
        # Store ROI coordinates for annotation
        self.roi_coords = (x1, y1, x2, y2)
        
        # Set counter line position
        self.counter_line = int(h * self.counting_config['line_position'])
        
        return frame[y1:y2, x1:x2]
    
    def process_detections(self, results, roi):
        """
        Process YOLO detection results
        
        Returns:
            list: List of detection dictionaries
        """
        detections = []
        
        if len(results) == 0 or results[0].boxes is None:
            return detections
        
        boxes = results[0].boxes
        roi_offset_x = self.roi_coords[0]
        roi_offset_y = self.roi_coords[1]
        
        for box in boxes:
            # Get box coordinates in ROI space
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            
            # Convert to global coordinates
            x1 += roi_offset_x
            y1 += roi_offset_y
            x2 += roi_offset_x
            y2 += roi_offset_y
            
            # Calculate area
            area = (x2 - x1) * (y2 - y1)
            
            # Filter by size (only bags)
            min_size = self.counting_config['min_bag_size']
            max_size = self.counting_config['max_bag_size']
            
            if min_size < area < max_size:
                detection = {
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'class': cls,
                    'class_name': self.class_names.get(cls, 'unknown'),
                    'center': (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                    'area': area,
                    'track_id': None  # Will be assigned in tracking
                }
                detections.append(detection)
        
        return detections
    
    def update_tracking(self, detections):
        """
        Update object tracking and count bags crossing the line
        
        Returns:
            int: Number of bags counted in this frame
        """
        new_count = 0
        current_ids = set()
        
        # Simple centroid tracking
        for detection in detections:
            center = detection['center']
            
            # Find existing track or create new
            track_id = self.find_track(center)
            if track_id is None:
                track_id = self.assign_new_id()
            
            detection['track_id'] = track_id
            current_ids.add(track_id)
            
            # Update tracked object
            self.tracked_objects[track_id] = {
                'center': center,
                'bbox': detection['bbox'],
                'last_seen': time.time()
            }
            
            # Check if bag crossed the counter line
            if track_id not in self.counted_ids:
                prev_position = self.tracked_objects.get(track_id, {}).get('prev_center', center)
                
                # Check if crossed the line (from above to below or vice versa)
                if (prev_position[1] < self.counter_line < center[1] or 
                    prev_position[1] > self.counter_line > center[1]):
                    self.counted_ids.add(track_id)
                    new_count += 1
                    logger.debug(f"Bag {track_id} counted at {center}")
            
            # Store previous position
            self.tracked_objects[track_id]['prev_center'] = center
        
        # Remove old tracks
        self.cleanup_tracks()
        
        return new_count
    
    def find_track(self, center):
        """
        Find existing track for a detection using proximity
        
        Returns:
            int or None: Track ID if found
        """
        max_distance = 50  # Maximum pixel distance for matching
        
        for track_id, track in self.tracked_objects.items():
            if track_id in self.counted_ids:
                continue  # Don't reassign counted objects
            
            prev_center = track.get('center')
            if prev_center is None:
                continue
            
            distance = np.sqrt((center[0] - prev_center[0])**2 + 
                              (center[1] - prev_center[1])**2)
            
            if distance < max_distance:
                return track_id
        
        return None
    
    def assign_new_id(self):
        """Assign a new unique track ID"""
        if not self.tracked_objects:
            return 1
        return max(self.tracked_objects.keys()) + 1
    
    def cleanup_tracks(self):
        """Remove old tracks that haven't been seen recently"""
        current_time = time.time()
        timeout = 1.0  # Remove tracks older than 1 second
        
        to_remove = [track_id for track_id, track in self.tracked_objects.items()
                    if current_time - track.get('last_seen', 0) > timeout]
        
        for track_id in to_remove:
            del self.tracked_objects[track_id]
            if track_id in self.counted_ids:
                self.counted_ids.remove(track_id)
    
    def annotate_frame(self, frame, detections, count):
        """
        Annotate frame with detection results and counting information
        
        Args:
            frame: Input frame
            detections: List of detections
            count: Current count
        
        Returns:
            np.ndarray: Annotated frame
        """
        annotated = frame.copy()
        
        # Draw ROI
        x1, y1, x2, y2 = self.roi_coords
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw counter line
        cv2.line(annotated, (x1, self.counter_line), 
                (x2, self.counter_line), (0, 0, 255), 2)
        
        # Draw detections
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            track_id = detection.get('track_id')
            
            # Determine color based on whether counted
            if track_id in self.counted_ids:
                color = (0, 255, 0)  # Green for counted
            else:
                color = (0, 255, 255)  # Yellow for tracking
            
            # Draw bounding box
            cv2.rectangle(annotated, (bbox[0], bbox[1]), 
                         (bbox[2], bbox[3]), color, 2)
            
            # Draw label
            label = f"Bag {track_id} ({confidence:.2f})"
            cv2.putText(annotated, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw center
            center = detection['center']
            cv2.circle(annotated, center, 4, (0, 0, 255), -1)
        
        # Draw count info
        info_text = [
            f"Total Count: {len(self.counted_ids)}",
            f"New Count: {count}",
            f"FPS: {self.fps:.1f}",
            f"Tracking: {len(self.tracked_objects)}"
        ]
        
        y_offset = 30
        for text in info_text:
            cv2.putText(annotated, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        return annotated
    
    def update_fps(self):
        """Update FPS calculation"""
        current_time = time.time()
        self.frame_times.append(current_time - self.last_time)
        self.last_time = current_time
        
        if len(self.frame_times) > 0:
            self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times))
    
    def get_count(self):
        """Get current total count"""
        return len(self.counted_ids)
    
    def reset_count(self):
        """Reset the counter"""
        self.counted_ids.clear()
        self.tracked_objects.clear()
        logger.info("Counter reset")
''',

        "camera_handler.py": '''"""
Camera handling module for capturing frames from IP camera
"""

import cv2
import numpy as np
from loguru import logger
import time
from threading import Lock


class CameraHandler:
    """Handles camera operations for frame capture"""
    
    def __init__(self, config):
        self.config = config
        self.cap = None
        self.is_running = False
        self.lock = Lock()
        self.last_frame = None
        self.frame_count = 0
        self.error_count = 0
        self.max_retries = 5
        
        # For IP camera reconnection
        self.reconnect_delay = 2  # seconds
    
    def start(self):
        """Initialize and start camera capture"""
        try:
            source = self.config.get('source', 0)
            width = self.config.get('width', 1280)
            height = self.config.get('height', 720)
            
            logger.info(f"Opening camera source: {source}")
            
            # For IP cameras (RTSP/HTTP)
            if isinstance(source, str) and (source.startswith('rtsp://') or 
                                           source.startswith('http://')):
                logger.info(f"Connecting to IP camera: {source}")
                self.cap = cv2.VideoCapture(source)
            else:
                # For local webcam
                self.cap = cv2.VideoCapture(int(source))
            
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, self.config.get('fps', 30))
            
            # Warm up camera
            for _ in range(5):
                ret, _ = self.cap.read()
                if ret:
                    break
                time.sleep(0.1)
            
            self.is_running = True
            logger.info(f"Camera started successfully: {width}x{height}")
            return True
            
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            return False
    
    def capture(self):
        """
        Capture a single frame from camera
        
        Returns:
            np.ndarray or None: Captured frame
        """
        if not self.is_running or self.cap is None:
            logger.warning("Camera not running")
            return None
        
        with self.lock:
            try:
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    self.error_count += 1
                    logger.warning(f"Failed to capture frame (error {self.error_count})")
                    
                    # Attempt to reconnect if too many errors
                    if self.error_count >= self.max_retries:
                        logger.error("Too many capture errors, attempting reconnect...")
                        self.reconnect()
                    
                    return None
                
                # Reset error count on successful capture
                self.error_count = 0
                self.frame_count += 1
                self.last_frame = frame
                
                return frame
                
            except Exception as e:
                logger.error(f"Error capturing frame: {e}")
                return None
    
    def reconnect(self):
        """Reconnect to camera after failure"""
        logger.info("Attempting to reconnect to camera...")
        self.stop()
        time.sleep(self.reconnect_delay)
        self.start()
    
    def stop(self):
        """Stop camera and release resources"""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        logger.info("Camera stopped")
    
    def get_frame_size(self):
        """Get current frame dimensions"""
        if self.cap is not None:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return width, height
        return (0, 0)
    
    def set_roi(self, x, y, w, h):
        """Set region of interest for cropping"""
        self.roi = (x, y, w, h)
    
    def get_fps(self):
        """Get current FPS"""
        if self.cap is not None:
            return self.cap.get(cv2.CAP_PROP_FPS)
        return 0
''',

        "data_logger.py": '''"""
Data logging module for CSV output and system integration
"""

import csv
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
import threading
from loguru import logger
import time
from collections import deque


class DataLogger:
    """Handles data logging to CSV and integration with other systems"""
    
    def __init__(self, config):
        self.config = config
        self.csv_path = config.get('csv_path', 'output/csv/bag_counts.csv')
        self.cache_size = 100  # Batch size for writing
        self.data_cache = []
        self.total_count = 0
        self.count_history = deque(maxlen=1000)
        self.lock = threading.Lock()
        self.is_running = True
        self.last_write_time = time.time()
        self.write_interval = 5  # Write every 5 seconds
        
        # Initialize CSV file
        self.initialize_csv()
        
        # Start background writer thread
        self.writer_thread = threading.Thread(target=self.background_writer, daemon=True)
        self.writer_thread.start()
    
    def initialize_csv(self):
        """Create CSV file with headers if it doesn't exist"""
        try:
            # Create directory if it doesn't exist
            Path(self.csv_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Check if file exists
            if not Path(self.csv_path).exists():
                with open(self.csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'timestamp',
                        'frame_number',
                        'count',
                        'total_count',
                        'batch_id',
                        'camera_id'
                    ])
                logger.info(f"Created CSV file: {self.csv_path}")
            
        except Exception as e:
            logger.error(f"Error initializing CSV: {e}")
    
    def log_bag_count(self, count, timestamp=None, frame_num=None, 
                     batch_id=None, camera_id='camera_1'):
        """
        Log a bag count event
        
        Args:
            count: Number of bags counted
            timestamp: Timestamp of count
            frame_num: Frame number
            batch_id: Batch identifier
            camera_id: Camera identifier
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        with self.lock:
            self.total_count += count
            self.count_history.append({
                'timestamp': timestamp,
                'count': count,
                'total': self.total_count
            })
            
            # Cache data for batch writing
            self.data_cache.append({
                'timestamp': timestamp.isoformat(),
                'frame_number': frame_num,
                'count': count,
                'total_count': self.total_count,
                'batch_id': batch_id or f"BATCH_{timestamp.strftime('%Y%m%d')}",
                'camera_id': camera_id
            })
            
            # Write if cache is full
            if len(self.data_cache) >= self.cache_size:
                self.write_cache()
    
    def write_cache(self):
        """Write cached data to CSV"""
        if not self.data_cache:
            return
        
        with self.lock:
            try:
                # Read existing data or create new
                data_to_write = self.data_cache.copy()
                self.data_cache.clear()
                
                # Write to CSV
                with open(self.csv_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    for entry in data_to_write:
                        writer.writerow([
                            entry['timestamp'],
                            entry['frame_number'],
                            entry['count'],
                            entry['total_count'],
                            entry['batch_id'],
                            entry['camera_id']
                        ])
                
                logger.debug(f"Wrote {len(data_to_write)} records to CSV")
                
            except Exception as e:
                logger.error(f"Error writing to CSV: {e}")
                # Restore data to cache
                self.data_cache.extend(data_to_write)
    
    def background_writer(self):
        """Background thread for periodic CSV writes"""
        while self.is_running:
            time.sleep(self.write_interval)
            if self.data_cache:
                self.write_cache()
    
    def get_summary(self):
        """
        Get summary statistics
        
        Returns:
            dict: Summary statistics
        """
        if not self.count_history:
            return {
                'total_bags': 0,
                'avg_per_frame': 0,
                'peak_count': 0,
                'total_time': 0
            }
        
        total_bags = self.total_count
        avg_count = sum(item['count'] for item in self.count_history) / len(self.count_history)
        peak_count = max(item['count'] for item in self.count_history)
        
        # Calculate total time from first to last entry
        if len(self.count_history) > 1:
            first_time = self.count_history[0]['timestamp']
            last_time = self.count_history[-1]['timestamp']
            total_time = (last_time - first_time).total_seconds()
        else:
            total_time = 0
        
        return {
            'total_bags': total_bags,
            'avg_per_frame': avg_count,
            'peak_count': peak_count,
            'total_time': total_time
        }
    
    def export_to_json(self, output_path=None):
        """
        Export data to JSON format for integration
        
        Args:
            output_path: Optional output path for JSON file
        """
        try:
            # Read all CSV data
            df = pd.read_csv(self.csv_path)
            data = df.to_dict(orient='records')
            
            if output_path is None:
                output_path = self.csv_path.replace('.csv', '.json')
            
            with open(output_path, 'w') as f:
                json.dump({
                    'summary': self.get_summary(),
                    'data': data
                }, f, indent=2, default=str)
            
            logger.info(f"Exported data to JSON: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error exporting to JSON: {e}")
            return None
    
    def close(self):
        """Clean shutdown - write remaining data"""
        self.is_running = False
        if self.writer_thread.is_alive():
            self.writer_thread.join(timeout=2)
        
        # Write remaining cache
        if self.data_cache:
            self.write_cache()
        
        logger.info("Data logger closed successfully")
''',

        "utils.py": '''"""
Utility functions for the bag counting system
"""

import yaml
import os
from pathlib import Path
from loguru import logger
import json
import cv2
import numpy as np


def load_config(config_path):
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        dict: Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from: {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        raise


def setup_directories():
    """Create necessary directories for the system"""
    directories = [
        'output',
        'output/csv',
        'output/logs',
        'output/frames',
        'models'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logger.info("Directories created successfully")


def check_requirements():
    """Check if all required packages are installed"""
    required_packages = [
        'cv2',
        'ultralytics',
        'numpy',
        'pandas',
        'yaml',
        'loguru'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        logger.warning(f"Missing packages: {missing}")
        return False
    
    return True


def draw_text_with_background(image, text, position, font_scale=0.6, 
                            color=(255, 255, 255), background=(0, 0, 0)):
    """
    Draw text with background for better visibility
    
    Args:
        image: Input image
        text: Text to draw
        position: (x, y) position
        font_scale: Font size
        color: Text color
        background: Background color
    
    Returns:
        np.ndarray: Image with text
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Draw background rectangle
    x, y = position
    cv2.rectangle(image, (x, y - text_height - baseline), 
                 (x + text_width, y + baseline), background, -1)
    
    # Draw text
    cv2.putText(image, text, (x, y), font, font_scale, color, thickness)
    
    return image


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two boxes
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        float: IoU value
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def save_frame_with_timestamp(frame, base_path, prefix='frame'):
    """
    Save frame with timestamp filename
    
    Args:
        frame: Image to save
        base_path: Base directory for saving
        prefix: Filename prefix
    
    Returns:
        str: Saved file path
    """
    from datetime import datetime
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    filename = f"{prefix}_{timestamp}.jpg"
    filepath = os.path.join(base_path, filename)
    
    cv2.imwrite(filepath, frame)
    return filepath


class PerformanceMonitor:
    """Monitor system performance metrics"""
    
    def __init__(self):
        self.metrics = {
            'fps': [],
            'detection_time': [],
            'frame_process_time': [],
            'memory_usage': [],
            'cpu_usage': []
        }
    
    def add_metric(self, name, value):
        """Add a performance metric"""
        if name in self.metrics:
            self.metrics[name].append(value)
            # Keep only last 1000 values
            if len(self.metrics[name]) > 1000:
                self.metrics[name] = self.metrics[name][-1000:]
    
    def get_average(self, name):
        """Get average of a metric"""
        if name in self.metrics and self.metrics[name]:
            return sum(self.metrics[name]) / len(self.metrics[name])
        return 0
    
    def get_summary(self):
        """Get summary of all metrics"""
        summary = {}
        for name, values in self.metrics.items():
            if values:
                summary[name] = {
                    'avg': sum(values) / len(values),
                    'min': min(values),
                    'max': max(values),
                    'count': len(values)
                }
        return summary
''',

        "config.yaml": '''# Camera Configuration
camera:
  source: 0  # 0 for webcam, or RTSP URL for IP camera
  width: 1280
  height: 720
  fps: 30
  display: true  # Show video window

# YOLO Model Configuration
yolo:
  model: 'yolov8n.pt'  # or 'yolov8s.pt' for better accuracy
  confidence_threshold: 0.5
  iou_threshold: 0.45
  device: 'cpu'  # or 'cuda' for GPU

# Counting Configuration
counting:
  region_of_interest:
    x1: 0.1  # Left (0-1)
    y1: 0.3  # Top (0-1)
    x2: 0.9  # Right (0-1)
    y2: 0.7  # Bottom (0-1)
  line_position: 0.5  # vertical position for counting line (0-1)
  min_bag_size: 100  # minimum area to count as bag
  max_bag_size: 5000  # maximum area to count as bag

# Output Configuration
output:
  csv_path: 'output/csv/bag_counts.csv'
  log_path: 'output/logs/system.log'
  save_frames: true
  frames_path: 'output/frames/'

# Integration
integration:
  enable_api: true
  api_port: 5000
  webhook_url: ''
''',

        "requirements.txt": '''opencv-python==4.8.1.78
ultralytics==8.0.200
numpy==1.24.3
pandas==2.0.3
pyyaml==6.0.1
loguru==0.7.2
schedule==1.2.0
pytest==7.4.0
''',

        "README.md": '''# Bag Counting System for Conveyor Belt

Real-time bag counting system using YOLO object detection with IP camera support.

## Features

- Real-time bag detection and counting on conveyor belts
- Support for IP cameras (RTSP/HTTP) and webcams
- YOLOv8 object detection for accurate bag identification
- CSV output with timestamp and count data
- Automatic camera reconnection
- Performance monitoring (FPS tracking)
- Region of Interest (ROI) configuration
- Bag tracking to avoid double-counting
- JSON export for system integration
- Docker support for easy deployment

## System Requirements

- Python 3.8 or higher
- Webcam or IP camera
- 4GB RAM''' }