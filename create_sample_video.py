"""Create a synthetic test video for testing the bag counting system."""
import cv2
import numpy as np
import os

def create_test_video(output_path="test_videos/synthetic_conveyor.mp4",
                     duration=30, fps=30):
    """
    Create a synthetic video simulating objects on a conveyor belt.

    Args:
        output_path: Path to save the video
        duration: Video duration in seconds
        fps: Frames per second
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration * fps

    # Create multiple "bags" moving across the screen
    class Bag:
        def __init__(self, start_frame, y_pos):
            self.x = -100
            self.y = y_pos
            self.width = np.random.randint(60, 120)
            self.height = np.random.randint(40, 80)
            self.speed = np.random.uniform(3, 6)
            self.color = (
                np.random.randint(50, 200),
                np.random.randint(50, 200),
                np.random.randint(50, 200)
            )
            self.start_frame = start_frame

        def update(self):
            self.x += self.speed

        def draw(self, frame):
            x1 = int(self.x)
            y1 = int(self.y)
            x2 = x1 + self.width
            y2 = y1 + self.height

            # Draw rectangle with some 3D effect
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.color, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)

            # Add highlight for 3D effect
            highlight = tuple([min(255, c + 50) for c in self.color])
            cv2.rectangle(frame, (x1+5, y1+5), (x1+20, y1+20), highlight, -1)

    # Create bags at different times and positions
    bags = []
    for i in range(20):  # 20 bags total
        start_frame = i * (total_frames // 20) + np.random.randint(0, 30)
        y_pos = np.random.randint(200, 500)
        bags.append(Bag(start_frame, y_pos))

    print(f"Creating synthetic test video: {output_path}")
    print(f"Duration: {duration}s, FPS: {fps}, Total frames: {total_frames}")

    for frame_num in range(total_frames):
        # Create background (conveyor belt)
        frame = np.ones((height, width, 3), dtype=np.uint8) * 100

        # Draw conveyor belt texture
        for i in range(0, width, 40):
            offset = (frame_num * 2) % 40
            cv2.line(frame, (i - offset, 0), (i - offset, height), (120, 120, 120), 2)

        # Draw detection line
        line_y = int(height * 0.5)
        cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 3)
        cv2.putText(frame, "COUNTING LINE", (10, line_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Update and draw bags
        active_bags = [bag for bag in bags if bag.start_frame <= frame_num and bag.x < width + 100]

        for bag in active_bags:
            bag.update()
            bag.draw(frame)

        # Add frame info
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Synthetic Conveyor Belt Test Video", (10, height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        out.write(frame)

        # Progress indicator
        if frame_num % (fps * 5) == 0:
            print(f"Progress: {frame_num}/{total_frames} frames ({frame_num*100//total_frames}%)")

    out.release()
    print(f"✓ Video created successfully: {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    return output_path

if __name__ == "__main__":
    video_path = create_test_video()
    print(f"\nTo use this video, set in .env:")
    print(f"VIDEO_SOURCE={video_path}")
