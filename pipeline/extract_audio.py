# pipeline/extract_mfcc.py
import librosa as lb
import numpy as np
import json
import os



def extract_mfcc(video_path, dubbed_audio_path, landmarks_path, workdir, fps):
    with open(landmarks_path) as f:
        landmarks = json.load(f)

    y, sr = lb.load(dubbed_audio_path, sr=16000)
    mfcc = lb.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=160)  # avg of 3 to 4 mfcc per frame, each mfcc is 13 dimensional
    hop_length = 160  # Number of samples between successive frames

    max_audio_time = len(y) / sr
    frame_count = len(landmarks)
    window_timestamps = np.arange(mfcc.shape[1]) * (hop_length / sr)

    avg_mfcc = []

    for i in range(frame_count):
        if i / fps >= max_audio_time:
            break

        frame_start = i / fps
        frame_end = (i + 1) / fps
        mask = (window_timestamps >= frame_start) & (window_timestamps < frame_end)

        mfcc_frame = mfcc[:, mask]
        mfcc_avg = np.mean(mfcc_frame, axis=1)
        avg_mfcc.append(mfcc_avg)

    mfcc_frames = np.array(avg_mfcc)
    mfcc_frames_path = os.path.join(workdir, 'mfcc_frames.npy')
    np.save(mfcc_frames_path, mfcc_frames)

    original_audio_path = os.path.join(workdir, 'original_audio.wav')
    import imageio_ffmpeg, subprocess
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-v', 'error',
                    '-i', video_path, '-vn', '-ac', '1', '-ar', '16000',
                    original_audio_path], check=True)
    y_orig, sr_orig = lb.load(original_audio_path, sr=16000)
    mfcc_orig = lb.feature.mfcc(y=y_orig, sr=sr_orig, n_mfcc=13, hop_length=160)
    mfcc_original_path = os.path.join(workdir, 'mfcc_original.npy')
    np.save(mfcc_original_path, mfcc_orig.T)

    mfcc_dubbed_raw_path = os.path.join(workdir, 'mfcc_dubbed_raw.npy')
    np.save(mfcc_dubbed_raw_path, mfcc.T)

    return mfcc_frames_path, mfcc_original_path, mfcc_dubbed_raw_path