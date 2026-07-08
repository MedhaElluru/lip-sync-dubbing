import numpy as np, json

with open('data/output/landmarks.json') as f:
    landmarks = json.load(f)
pred = np.load('data/output/predicted_coords.npy').reshape(-1, 40, 2)
orig = np.array([landmarks[i]["lip_coords"] for i in range(len(pred))], dtype=np.float32)

pred_open = pred[:, :, 1].max(axis=1) - pred[:, :, 1].min(axis=1)
orig_open = orig[:, :, 1].max(axis=1) - orig[:, :, 1].min(axis=1)

print(f"correlation: {np.corrcoef(orig_open, pred_open)[0,1]:.3f}")
print(f"orig openness std: {orig_open.std():.1f}px | pred openness std: {pred_open.std():.1f}px")