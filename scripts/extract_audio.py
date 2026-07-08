import librosa as lb
import numpy as np
import json
from moviepy import VideoFileClip


with open('data/output/landmarks.json') as f:
    landmarks = json.load(f)

y, sr  = lb.load('data/input/dubbed_audio.wav', sr=16000)
mfcc = lb.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length = 160) #avg of 3 to 4 mfcc per frame, each mfcc is 13 dimensional
hop_length = 160  # Number of samples between successive frames

max_audio_time = len(y) / sr
frame_count = len(landmarks)
fps = 30
window_timestamps = np.arange(mfcc.shape[1]) * (hop_length / sr)  # Calculate timestamps for each frame based on hop length and sample rate

avg_mfcc = []

for i in range(frame_count):
    if i / fps >= max_audio_time:
        break
   
    frame_start = i / fps
    frame_end = (i + 1) / fps
    mask = (window_timestamps >= frame_start) & (window_timestamps < frame_end)

    mfcc_frame = mfcc[:, mask]
    mfcc_avg = np.mean(mfcc_frame, axis=1)  # Average the MFCC values for each coefficient across the frames
    avg_mfcc.append(mfcc_avg)

mfcc_frames = np.array(avg_mfcc)
np.save('data/output/mfcc_frames.npy', mfcc_frames)


video = VideoFileClip('data/input/source_video.mp4')
video.audio.write_audiofile('data/input/original_audio.wav', fps=16000)
y_orig, sr_orig = lb.load('data/input/original_audio.wav', sr=16000)
mfcc_orig = lb.feature.mfcc(y=y_orig, sr=sr_orig, n_mfcc=13, hop_length=160)
np.save('data/output/mfcc_original.npy', mfcc_orig.T)

np.save('data/output/mfcc_dubbed_raw.npy', mfcc.T)
print('dubbed raw mfcc shape:', mfcc.T.shape)