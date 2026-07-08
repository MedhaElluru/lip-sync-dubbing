import cv2
import numpy as np
import json

mfcc = np.load('data/output/mfcc_frames.npy')
max_frames = len(mfcc)  # 549

landmarks = json.load(open('data/output/landmarks.json'))
for dict in landmarks:
    frame_count = dict["frame"]

    if frame_count >= max_frames:
        break

    lip_coords = dict["lip_coords"]

    x_min = min([coord[0] for coord in lip_coords])
    x_max = max([coord[0] for coord in lip_coords])

    y_min = min([coord[1] for coord in lip_coords])
    y_max = max([coord[1] for coord in lip_coords])

    image = cv2.imread(f'data/output/frames/frame_{frame_count:05d}.jpg')
    padding = 10

    x_min = max(0, x_min - padding)
    x_max = min(image.shape[1], x_max + padding)
    y_min = max(0, y_min - padding) 
    y_max = min(image.shape[0], y_max + padding)

    roi = image[y_min:y_max, x_min:x_max]

    roi = cv2.resize(roi, (64, 64))
    cv2.imwrite(f'data/output/lip_rois/{frame_count:05d}.png', roi)