"""Download a test video for bag counting system."""
import urllib.request
import os

def download_video():
    """Download a sample conveyor belt video."""

    # Create test_videos directory
    os.makedirs("test_videos", exist_ok=True)

    # Try multiple sources
    video_sources = [
        ("https://github.com/intel-iot-devkit/sample-videos/raw/master/bottle-detection.mp4", "bottle_detection.mp4"),
        ("https://github.com/opencv/opencv/raw/master/samples/data/vtest.avi", "opencv_sample.avi"),
    ]

    for url, filename in video_sources:
        output_path = os.path.join("test_videos", filename)
        print(f"Attempting to download from: {url}")
        print(f"Saving to: {output_path}")

        try:
            urllib.request.urlretrieve(url, output_path)
            file_size = os.path.getsize(output_path)
            print(f"✓ Successfully downloaded {filename} ({file_size} bytes)")
            return output_path
        except Exception as e:
            print(f"✗ Failed to download {filename}: {e}")
            continue

    print("\nAll downloads failed. You can:")
    print("1. Use your webcam (VIDEO_SOURCE=0 in .env)")
    print("2. Place your own video in test_videos/ folder")
    print("3. Use any video URL directly in .env")
    return None

if __name__ == "__main__":
    result = download_video()
    if result:
        print(f"\n✓ Test video ready: {result}")
        print(f"\nTo use it, set in .env:")
        print(f"VIDEO_SOURCE={result}")
    else:
        print("\n⚠ No video downloaded. Using webcam by default.")
