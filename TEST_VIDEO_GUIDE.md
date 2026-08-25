# Test Video Instructions

Since automatic downloads may fail due to network/SSL issues, here are your options:

## Option 1: Use Your Webcam (Recommended for Testing)
Set in `.env`:
```
VIDEO_SOURCE=0
```
This will use your default webcam to test the system immediately.

## Option 2: Download a Test Video Manually

### Conveyor Belt Videos:
1. **Pexels (Free)**: https://www.pexels.com/search/videos/conveyor%20belt/
   - Search for "conveyor belt" or "luggage belt"
   - Download any video
   - Save to `test_videos/` folder

2. **Pixabay (Free)**: https://pixabay.com/videos/search/conveyor%20belt/
   - Free stock videos
   - No account needed

3. **YouTube-DL**: Download from YouTube
   ```
   yt-dlp "https://www.youtube.com/watch?v=[VIDEO_ID]" -o test_videos/conveyor.mp4
   ```

### Sample Object Detection Videos:
- Intel Sample Videos: https://github.com/intel-iot-devkit/sample-videos
- OpenCV Samples: https://github.com/opencv/opencv/tree/master/samples/data

## Option 3: Create Synthetic Video

Run the included script to create a test video:
```bash
python create_sample_video.py
```

This will create a synthetic conveyor belt video with moving objects.

## Option 4: Use Any Video File

Place any MP4/AVI video file in the project folder and set in `.env`:
```
VIDEO_SOURCE=path/to/your/video.mp4
```

## Option 5: Use RTSP Stream

If you have an IP camera:
```
VIDEO_SOURCE=rtsp://username:password@ip:port/stream
```

---

## Quick Start Command

After getting a video, update `.env`:
```
VIDEO_SOURCE=test_videos/your_video.mp4
SHOW_VISUALIZATION=true
```

Then run:
```
python main.py
```
