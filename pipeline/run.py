# pipeline/run.py
import os
import cv2
from pipeline.extract_frames import extract_frames
from pipeline.extract_landmarks import extract_landmarks
from pipeline.extract_audio import extract_mfcc
from pipeline.dtw_align import dtw_align

from pipeline.reanimate import reanimate


def run_pipeline(video_path, dubbed_audio_path, workdir,
                 progress=lambda pct, msg: None):
    os.makedirs(workdir, exist_ok=True)

    progress(5, "Extracting frames...")
    frames_dir, fps, frame_count = extract_frames(video_path, workdir)

    first = cv2.imread(os.path.join(frames_dir, 'frame_00000.jpg'))
    frame_h, frame_w = first.shape[:2]

    progress(15, "Detecting lip landmarks...")
    landmarks_path, n_landmarks = extract_landmarks(frames_dir, workdir)

    progress(40, "Extracting audio features (MFCC)...")
    mfcc_frames_path, mfcc_original_path, mfcc_dubbed_raw_path = extract_mfcc(
        video_path, dubbed_audio_path, landmarks_path, workdir, fps)

    progress(50, "Aligning dubbed audio to video (DTW)...")
    best_path_path = dtw_align(landmarks_path, mfcc_dubbed_raw_path,
                               mfcc_original_path, workdir, fps)
    
    from pipeline.train_cnn import train_cnn, predict_coords
    progress(55, "Training per-video model (~1-2 min)...")
    model_path, val_loss = train_cnn(landmarks_path, mfcc_frames_path,
                                     best_path_path, workdir, frame_w, frame_h)

    progress(85, "Predicting lip coordinates...")
    coords_path = predict_coords(model_path, mfcc_frames_path, workdir)

    progress(90, "Rendering output videos...")
    dots_final, result_final = reanimate(frames_dir, landmarks_path, coords_path,
                                         dubbed_audio_path, workdir, fps)

    progress(100, "Done")
    return {
        'dots_video': dots_final,
        'result_video': result_final,
        'fps': fps,
        'frames': frame_count,
        'val_loss': val_loss,
    }