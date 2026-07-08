# pipeline/extraction.py
import cv2
import os

def extract_frames(video_path, workdir):
    """Extract all frames from video_path into workdir/frames/.

    Returns (frames_dir, fps, frame_count).
    Raises ValueError if the video can't be opened or contains no frames.
    """
    frames_dir = os.path.join(workdir, 'frames')
    os.makedirs(frames_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(os.path.join(frames_dir, f'frame_{frame_count:05d}.jpg'), frame)
        frame_count += 1

    cap.release()

    if frame_count == 0:
        raise ValueError(f"Video opened but contained no readable frames: {video_path}")

    return frames_dir, fps, frame_count