import numpy as np
import wave

# predicted openness (same computation as reanimate.py)
pred = np.load('data/output/predicted_coords.npy').reshape(-1, 40, 2)
y = pred[:, :, 1]
pred_open = np.percentile(y, 90, axis=1) - np.percentile(y, 10, axis=1)

# audio RMS envelope at video frame rate
FPS = 30
w = wave.open('data/input/dubbed_audio.wav')
sr, nf = w.getframerate(), w.getnframes()
audio = np.frombuffer(w.readframes(nf), dtype=np.int16).astype(np.float32) / 32768
if w.getnchannels() == 2:
    audio = audio[::2]
spf = sr // FPS
rms = np.array([np.sqrt((audio[i*spf:(i+1)*spf]**2).mean())
                for i in range(len(audio)//spf)])

m = min(len(pred_open), len(rms))
p, a = pred_open[:m], rms[:m]
print("lag scan (negative = predictions EARLY, positive = predictions LATE):")
for k in range(-10, 11):
    pa = p[max(0,k):m+min(0,k)]; aa = a[max(0,-k):m-max(0,k)]
    c = np.corrcoef(pa, aa)[0, 1]
    print(f"  {k:+3d} frames ({k*1000//30:+5d} ms): {c:.3f}" + ("  <<<" if abs(c) > 0.3 else ""))