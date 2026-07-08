import numpy as np, cv2, json

with open('data/output/landmarks.json') as f:
    landmarks = json.load(f)
pred = np.load('data/output/predicted_coords.npy').reshape(-1, 40, 2)
n = len(pred)
orig = np.array([landmarks[i]["lip_coords"] for i in range(n)], dtype=np.float32)

# recompute ratio exactly as reanimate.py does
def openness(pts):
    y = pts[:, :, 1]
    return np.percentile(y, 90, axis=1) - np.percentile(y, 10, axis=1)
def medfilt(x, k):
    pad = k // 2
    xp = np.pad(x, pad, mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)

pred_open = medfilt(openness(pred), 5)
orig_open = openness(orig)
pred_open = np.clip(pred_open, orig_open.min(), orig_open.max())
pred_open = np.convolve(pred_open, np.ones(3)/3, mode='same')
ratio = np.clip(pred_open / np.maximum(orig_open, 1e-3), 0.35, 1.6)

diffs = []
for i in range(n):
    a = cv2.imread(f'data/output/frames/frame_{i:05d}.jpg')
    b = cv2.imread(f'data/output/updated_frames/final_{i:05d}.jpg')
    if a is None or b is None:
        diffs.append(0); continue
    pts = orig[i]
    x0, y0 = np.maximum(pts.min(0).astype(int) - 20, 0)
    x1, y1 = pts.max(0).astype(int) + 20
    d = np.abs(a[y0:y1, x0:x1].astype(np.float32) - b[y0:y1, x0:x1].astype(np.float32)).mean()
    diffs.append(d)

diffs = np.array(diffs)
mod = np.abs(1 - ratio)
print(f"mouth-region |final - original|: mean {diffs.mean():.2f}  max {diffs.max():.2f}")
print(f"corr(pixel change, |1 - ratio|) = {np.corrcoef(diffs, mod)[0,1]:.3f}")
print("(near-zero mean diff = stills unchanged; high corr = warp working as designed)")

# side-by-side of the strongest-squash frame
j = int(np.argmin(ratio))
a = cv2.imread(f'data/output/frames/frame_{j:05d}.jpg')
b = cv2.imread(f'data/output/updated_frames/final_{j:05d}.jpg')
side = np.hstack([a, b])
cv2.putText(side, f"frame {j}  ratio={ratio[j]:.2f}  orig | final",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.imwrite('data/output/stills_compare.jpg', side)
print(f"saved stills_compare.jpg (frame {j}, ratio {ratio[j]:.2f})")