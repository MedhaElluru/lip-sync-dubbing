import cv2
import os

cap = cv2.VideoCapture('data/input/source_video.mp4')
folder = 'data/output/frames/'
frame_count = 0

os.makedirs(folder, exist_ok=True)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    file_name = os.path.join(folder, f'frame_{frame_count:05d}.jpg')
    cv2.imwrite(file_name, frame)
    frame_count += 1

cap.release()
cv2.destroyAllWindows()