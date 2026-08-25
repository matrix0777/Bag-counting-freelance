# Bag Counting System 🎒

A production-ready computer vision system for counting bags on high-speed conveyor belts using YOLOv8 and advanced object tracking.

## Features

✅ **Real-time Object Detection** - YOLOv8 powered detection optimized for speed  
✅ **Robust Object Tracking** - Centroid-based tracking with ID assignment  
✅ **Accurate Counting** - Configurable detection line with crossing detection  
✅ **High Performance** - GPU acceleration support, frame skipping options  
✅ **Complete Error Handling** - Comprehensive logging and exception handling  
✅ **Flexible Configuration** - Environment-based configuration system  
✅ **Visual Feedback** - Real-time visualization with tracking trails  
✅ **Video Recording** - Optional output video saving  

## System Requirements

- Python 3.9 or higher
- CUDA-capable GPU (optional, for acceleration)
- Webcam or video file input

## Installation

### 1. Clone or navigate to the project directory

```bash
cd Bag-counting-freelance
```

### 2. Create and activate virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the system

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
```

## Configuration

Edit the `.env` file to customize the system:

### Video Source
```env
VIDEO_SOURCE=0              # 0 for webcam, or video file path
VIDEO_WIDTH=1280
VIDEO_HEIGHT=720
```

### Detection Settings
```env
CONFIDENCE_THRESHOLD=0.5    # Detection confidence (0.0-1.0)
MODEL_PATH=yolov8n.pt      # yolov8n/s/m/l/x.pt
```

### Counting Configuration
```env
DETECTION_LINE_POSITION=0.5  # Line position (0.0-1.0)
DIRECTION=horizontal         # horizontal or vertical
COUNTING_DIRECTION=right     # right, left, up, down
```

### Performance
```env
USE_GPU=true               # Enable GPU acceleration
SKIP_FRAMES=1             # Process every Nth frame
```

## Usage

### Basic Usage

```bash
python main.py
```

### Keyboard Controls

- **Q** - Quit the application
- **R** - Reset the counter
- **S** - Save screenshot

### Using Different Video Sources

```bash
# Use webcam
VIDEO_SOURCE=0 python main.py

# Use video file
VIDEO_SOURCE=path/to/video.mp4 python main.py

# Use RTSP stream
VIDEO_SOURCE=rtsp://camera_ip:port/stream python main.py
```

## Output

The system provides:

1. **Real-time Display** - Live visualization with:
   - Bounding boxes around detected bags
   - Tracking IDs
   - Movement trails
   - Counting line
   - Statistics overlay (count, FPS, active tracks)

2. **Console Logs** - Colored terminal output with:
   - System status
   - Counting events
   - Performance metrics

3. **Log Files** - Detailed logs saved to `logs/` directory

4. **Video Output** (optional) - Processed video saved to `output/` directory

## Architecture

```
┌─────────────────┐
│  Video Source   │
└────────┬────────┘
         │
┌────────▼────────┐
│  Video Handler  │  ← Capture & Output
└────────┬────────┘
         │
┌────────▼────────┐
│  Bag Detector   │  ← YOLOv8 Detection
└────────┬────────┘
         │
┌────────▼────────┐
│ Centroid        │  ← Object Tracking
│ Tracker         │
└────────┬────────┘
         │
┌────────▼────────┐
│  Bag Counter    │  ← Line Crossing Detection
└────────┬────────┘
         │
┌────────▼────────┐
│  Visualizer     │  ← Render Output
└─────────────────┘
```

## Project Structure

```
Bag-counting-freelance/
├── main.py              # Main application entry point
├── config.py            # Configuration management
├── detector.py          # YOLOv8 detection logic
├── tracker.py           # Object tracking and counting
├── video_handler.py     # Video I/O operations
├── visualizer.py        # Visualization utilities
├── logger.py            # Logging configuration
├── requirements.txt     # Python dependencies
├── .env                 # Configuration file
├── README.md           # This file
├── output/             # Output videos and screenshots
├── logs/               # Log files
└── models/             # Model weights cache
```

## Troubleshooting

### No detections appearing

- Lower the `CONFIDENCE_THRESHOLD` in `.env`
- Try a larger model (`yolov8s.pt` or `yolov8m.pt`)
- Ensure adequate lighting in the video

### Low FPS / Performance issues

- Set `USE_GPU=true` and ensure CUDA is installed
- Increase `SKIP_FRAMES` to process fewer frames
- Use a smaller model (`yolov8n.pt`)
- Reduce `VIDEO_WIDTH` and `VIDEO_HEIGHT`

### Bags not being counted

- Adjust `DETECTION_LINE_POSITION` to match conveyor belt
- Check `COUNTING_DIRECTION` matches belt movement
- Increase `MIN_TRACK_LENGTH` if getting false counts
- Ensure bags clearly cross the detection line

### Camera not opening

- Check camera index (try 0, 1, 2...)
- Ensure camera is not in use by another application
- Try setting specific resolution that camera supports

## Performance Optimization

For high-speed conveyor belts:

1. **Use GPU** - Enable CUDA acceleration
2. **Skip Frames** - Set `SKIP_FRAMES=2` or `SKIP_FRAMES=3`
3. **Right Model** - Balance speed vs accuracy:
   - `yolov8n.pt` - Fastest, lower accuracy
   - `yolov8s.pt` - Good balance
   - `yolov8m.pt` - Higher accuracy, slower
4. **Resolution** - Lower resolution = higher FPS
5. **Confidence** - Higher threshold = fewer detections = faster

## Testing

```bash
# Run tests (once implemented)
pytest tests/ -v --cov=.
```

## License

This project is provided for the client's exclusive use.

## Support

For issues or questions, contact the development team.

---

**Built with:** Python | OpenCV | YOLOv8 | PyTorch
