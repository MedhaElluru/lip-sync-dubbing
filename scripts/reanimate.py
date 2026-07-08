import numpy as np
import cv2
import json
import os
import subprocess
import imageio_ffmpeg

# ---------- Config ----------
RATIO_MIN, RATIO_MAX = 0.35, 1.6
MEDIAN_K = 5
SMOOTH_K = 3
FPS = 30
DUBBED_AUDIO = 'data/input/dubbed_audio.wav'

frames_folder = 'data/output/frames/'
output_folder = 'data/output/updated_frames/'
os.makedirs(output_folder, exist_ok=True)

# ---------- Load ----------
with open('data/output/landmarks.json') as f:
    landmarks = json.load(f)

pred = np.load('data/output/predicted_coords.npy').reshape(-1, 40, 2)
n = len(pred)
orig = np.array([landmarks[i]["lip_coords"] for i in range(n)], dtype=np.float32)

# ---------- Robust openness signals ----------
def openness(pts):
    y = pts[:, :, 1]
    return np.percentile(y, 90, axis=1) - np.percentile(y, 10, axis=1)

pred_open = openness(pred)
orig_open = openness(orig)

def medfilt(x, k):
    pad = k // 2
    xp = np.pad(x, pad, mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)

pred_open = medfilt(pred_open, MEDIAN_K)
pred_open = np.clip(pred_open, orig_open.min(), orig_open.max())
kernel = np.ones(SMOOTH_K) / SMOOTH_K
pred_open = np.convolve(pred_open, kernel, mode='same')

ratio = np.clip(pred_open / np.maximum(orig_open, 1e-3), RATIO_MIN, RATIO_MAX)
print(f"ratio: min {ratio.min():.2f}  mean {ratio.mean():.2f}  max {ratio.max():.2f}")

# ---------- Video writers (both streams, one loop) ----------
first = cv2.imread(f"{frames_folder}frame_00000.jpg")
h_img, w_img = first.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

dots_out   = cv2.VideoWriter('data/output/dots_silent.mp4',   fourcc, FPS, (w_img, h_img))
result_out = cv2.VideoWriter('data/output/result_silent.mp4', fourcc, FPS, (w_img, h_img))

# ---------- Per-frame loop ----------
for i in range(n):
    frame_path = f"{frames_folder}frame_{i:05d}.jpg"
    image = cv2.imread(frame_path)
    if image is None:
        print(f"skip {i}: unreadable")
        continue

    # --- Video 1: original frame + predicted green dots ---
    dots_frame = image.copy()
    for (x, y) in pred[i].astype(int):
        if 0 <= x < w_img and 0 <= y < h_img:
            cv2.circle(dots_frame, (x, y), 3, (0, 255, 0), -1)
    dots_out.write(dots_frame)

    # --- Video 2: reanimated result, no dots ---
    pts = orig[i]
    r = float(ratio[i])
    anchor_y = float(np.percentile(pts[:, 1], 10))

    M = np.float32([[1, 0, 0],
                    [0, r, anchor_y * (1 - r)]])
    warped = cv2.warpAffine(image, M, (w_img, h_img), borderMode=cv2.BORDER_REPLICATE)

    pts_new = pts.copy()
    pts_new[:, 1] = anchor_y + r * (pts_new[:, 1] - anchor_y)
    hull = cv2.convexHull(pts_new.astype(np.int32))
    mask = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.dilate(mask, np.ones((9, 9), dtype=np.uint8))
    mask[0, :] = 0; mask[-1, :] = 0; mask[:, 0] = 0; mask[:, -1] = 0

    x, y, w, h = cv2.boundingRect(hull)
    center = (int(np.clip(x + w // 2, 1, w_img - 2)),
              int(np.clip(y + h // 2, 1, h_img - 2)))

    try:
        result = cv2.seamlessClone(warped, image, mask, center, cv2.NORMAL_CLONE)
    except cv2.error:
        result = np.where(mask[:, :, np.newaxis] == 255, warped, image)

    cv2.imwrite(f"{output_folder}final_{i:05d}.jpg", result)
    result_out.write(result)

    if i % 100 == 0:
        print(f"{i}/{n}  ratio={r:.2f}")

dots_out.release()
result_out.release()

# ---------- Mux dubbed audio onto both (H.264 = browser/Streamlit safe) ----------
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

def mux(silent, final):
    subprocess.run([ffmpeg_path, '-y',
                    '-i', silent, '-i', DUBBED_AUDIO,
                    '-c:v', 'libx264', '-c:a', 'aac', '-shortest',
                    final])
    print(f"done: {final}")

mux('data/output/dots_silent.mp4',   'data/output/dots_with_audio.mp4')
mux('data/output/result_silent.mp4', 'data/output/result_final.mp4')