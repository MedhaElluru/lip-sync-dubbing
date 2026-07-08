import cv2
import json

with open('data/output/landmarks.json') as f:
    data = json.load(f)

# pick frame 0 for now
entry = data[0]
image = cv2.imread(f'data/output/frames/frame_{0:05d}.jpg')

for point in entry["lip_coords"]:
    x, y = point[0], point[1]
    # draw a small circle at (x, y) — fill in the cv2 function here
    cv2.circle(image, (x, y), 2, (0, 255, 0), -1)

cv2.imwrite('audit/lip_detection_check_frame0.jpg', image)