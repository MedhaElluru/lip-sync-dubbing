# pipeline/dtw_align.py
from dtaidistance import dtw
import numpy as np
import json


def dtw_align(landmarks_path, mfcc_dubbed_raw_path, mfcc_original_path, workdir, fps):
    import os

    with open(landmarks_path) as f:
        landmarks = json.load(f)

    dubbed_mfcc = np.load(mfcc_dubbed_raw_path)
    dubbed_mfcc = dubbed_mfcc[:, 0]
    original_mfcc = np.load(mfcc_original_path)
    original_mfcc = original_mfcc[:, 0]

    best_paths = dtw.warping_path(dubbed_mfcc, original_mfcc)

    best_path_frame = []

    for (dubbed_window, original_window) in best_paths:
        dubbed_frame = int((dubbed_window * 160 / 16000) * fps)
        original_frame = int((original_window * 160 / 16000) * fps)
        best_path_frame.append([dubbed_frame, original_frame])

    best_path_frame = np.array(best_path_frame)

    max_original_frame = len(landmarks) - 1
    best_path_frame[:, 1] = np.clip(best_path_frame[:, 1], 0, max_original_frame)

    best_path_path = os.path.join(workdir, 'best_path_frame.npy')
    np.save(best_path_path, best_path_frame)

    return best_path_path