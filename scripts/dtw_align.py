from dtaidistance import dtw
import numpy as np
import json

import json
with open('data/output/landmarks.json') as f:
    landmarks = json.load(f)

dubbed_mfcc = np.load("data/output/mfcc_dubbed_raw.npy")
dubbed_mfcc = dubbed_mfcc[:, 0]
original_mfcc = np.load("data/output/mfcc_original.npy")
original_mfcc = original_mfcc[:, 0]

best_paths = dtw.warping_path(dubbed_mfcc, original_mfcc)

best_path_frame = []

for (dubbed_window, original_window) in best_paths:
    dubbed_frame = int((dubbed_window * 160 / 16000) * 30)
    original_frame = int((original_window * 160 / 16000) * 30)
    best_path_frame.append([dubbed_frame, original_frame])
    
best_path_frame = np.array(best_path_frame)

max_original_frame = len(landmarks) - 1
best_path_frame[:, 1] = np.clip(best_path_frame[:, 1], 0, max_original_frame)
np.save("data/output/best_path_frame.npy", best_path_frame)