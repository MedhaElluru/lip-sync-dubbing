# pipeline/reanimate.py
import numpy as np
import cv2
import json
import os
import subprocess
import imageio_ffmpeg


def reanimate(frames_dir, landmarks_path, coords_path, dubbed_audio_path,
              workdir, fps,
              ratio_min=0.35, ratio_max=1.6, median_k=5, smooth_k=3):
    updated_dir = os.path.join(workdir, 'updated_frames')
    os.makedirs(updated_dir, exist_ok=True)
    dots_dir = os.path.join(workdir, 'dots_frames')        # NEW
    os.makedirs(dots_dir, exist_ok=True)

    with open(landmarks_path) as f:
        landmarks = json.load(f)

    pred = np.load(coords_path).reshape(-1, 40, 2)
    n = min(len(pred), len(landmarks))
    orig = np.array([landmarks[i]["lip_coords"] for i in range(n)], dtype=np.float32)
    pred = pred[:n]

    def openness(pts):
        y = pts[:, :, 1]
        return np.percentile(y, 90, axis=1) - np.percentile(y, 10, axis=1)

    def medfilt(x, k):
        pad = k // 2
        xp = np.pad(x, pad, mode='edge')
        return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)

    pred_open = openness(pred)
    orig_open = openness(orig)

    pred_open = medfilt(pred_open, median_k)
    pred_open = np.clip(pred_open, orig_open.min(), orig_open.max())
    kernel = np.ones(smooth_k) / smooth_k
    pred_open = np.convolve(pred_open, kernel, mode='same')

    ratio = np.clip(pred_open / np.maximum(orig_open, 1e-3), ratio_min, ratio_max)

    first = cv2.imread(os.path.join(frames_dir, 'frame_00000.jpg'))
    h_img, w_img = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    dots_silent = os.path.join(workdir, 'dots_silent.mp4')
    result_silent = os.path.join(workdir, 'result_silent.mp4')
    dots_out = cv2.VideoWriter(dots_silent, fourcc, fps, (w_img, h_img))
    result_out = cv2.VideoWriter(result_silent, fourcc, fps, (w_img, h_img))

    for i in range(n):
        image = cv2.imread(os.path.join(frames_dir, f'frame_{i:05d}.jpg'))
        if image is None:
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

        cv2.imwrite(os.path.join(updated_dir, f'final_{i:05d}.jpg'), result)
        cv2.imwrite(os.path.join(dots_dir, f'dots_{i:05d}.jpg'), dots_frame)
        result_out.write(result)

    dots_out.release()
    result_out.release()

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    dots_final = os.path.join(workdir, 'dots_with_audio.mp4')
    result_final = os.path.join(workdir, 'result_final.mp4')

    def mux(silent, final):
        subprocess.run([ffmpeg_path, '-y',
                        '-i', silent, '-i', dubbed_audio_path,
                        '-c:v', 'libx264', '-c:a', 'aac', '-shortest',
                        final])

    mux(dots_silent, dots_final)
    mux(result_silent, result_final)

    return dots_final, result_final