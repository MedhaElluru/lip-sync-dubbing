# Lip-Sync Dubbing: 

A from-scratch audio-driven lip-sync pipeline. Given a talking-head video in one
language and a dubbed audio track in another, it trains a small per-video CNN that
maps audio features to lip landmark positions, then geometrically reanimates the
mouth region to follow the new audio — and serves the whole thing through a
Streamlit app where anyone can upload their own video and audio.


## Results at a glance (demo video)

| Measurement | Value | Meaning |
|---|---|---|
| CNN validation loss | 0.0014 (MSE, normalized coords) | The model fits the audio→lip mapping tightly |
| Prediction ↔ source video correlation | r = 0.095 | Predictions are **not** copying the original lip motion |
| Prediction ↔ dubbed audio correlation | r = 0.32 | Predictions genuinely track the new audio's rhythm |
| Rendered pixel change ↔ commanded change | r = 0.77 | The warp faithfully applies what the model predicts 


<img src="demo_assets/stills_compare.jpg" alt="Strongest modulation frame" width="400">

*Original frame (left) vs. reanimated frame (right) at the point of strongest
mouth modulation.*

## How it works

The pipeline runs nine stages, orchestrated by `pipeline/run.py`. Each stage is a
plain function that reads and writes into an isolated working directory, so every
run (including every user upload) is self-contained.

**1. Frame extraction** (`extract_frames.py`) — OpenCV decodes the source video
into individual JPEG frames and records the true fps, which threads through the
whole pipeline (no hardcoded frame rates).

**2. Lip landmark detection** (`extract_landmarks.py`) — MediaPipe FaceMesh finds
478 facial landmarks per frame; the 40 unique lip points from `FACEMESH_LIPS` are
kept and converted to pixel coordinates. These measured landmarks are the ground
truth for training and the trusted geometry for rendering.

**3. Audio feature extraction** (`extract_audio.py`) — the original audio track is
pulled from the video with ffmpeg, and both the original and dubbed audio are
converted to MFCCs (13 coefficients, 10 ms hop) with librosa. MFCC windows are
averaged per video frame, so each frame gets one 13-dimensional audio descriptor.

**4. Audio–video alignment** (`dtw_align.py`) — Dynamic Time Warping aligns the
dubbed audio's timeline to the original video's frames using the first MFCC
coefficient (an energy contour), producing a frame-to-frame correspondence between
"what is being said now" in the dub and "which video frame is showing".

**5. Per-video CNN training** (`train_cnn.py`) — a small dense network
(13 → 64 → 128 → 64 → 80) is trained on pairs of (original audio MFCC → measured
lip coordinates). Inputs are z-normalized and outputs are scaled by the actual
frame dimensions; the normalization statistics are saved alongside the model so
prediction uses exactly the training-time scaling. Training takes ~1–2 minutes
on CPU.

**6. Prediction** — the trained model is fed the *dubbed* audio's MFCCs and
outputs 40 predicted lip coordinates per frame: the mouth shapes the new language
calls for.

**7. Reanimation** (`reanimate.py`) — for each frame, a robust mouth-openness
signal is computed from the predictions (10th–90th percentile spread, median
filtered and clamped to the face's physical range). The ratio of predicted to
original openness drives a vertical affine warp of the mouth region, anchored at
the upper lip (the jaw drops; the skull doesn't). The warped mouth is composited
back with seamless cloning.

**8–9. Rendering and muxing** — two videos are written: a diagnostic video showing
the predicted landmarks as green dots over the original frames, and the reanimated
result. Both are encoded to H.264 and muxed with the dubbed audio via ffmpeg.


### Why a new model is trained for every upload

The model learns a mapping from *this speaker's voice* to *pixel positions in this
video*. Neither transfers: a different face puts the mouth somewhere else, and a
different voice produces different MFCCs for the same phoneme. Training on
multiple videos at once gives the network contradictory targets for the same
input, and fine-tuning an existing model on a new video overwrites the old mapping
(catastrophic forgetting) rather than extending it. So each upload trains a fresh
specialist in ~2 minutes — the architecture that *does* generalize across faces
and voices requires massive multi-speaker training.

## Measured limitations

Geometric warping can modulate the source mouth but cannot synthesize content that
isn't in the frame — teeth and mouth interior can't be conjured for a mouth that
was closed. As a result, the source video's motion remains the carrier signal and
the rendered output tracks the dubbed audio only weakly, even though the
*predictions* track it at r = 0.32. This is a property of the rendering approach,
not a bug: closing that gap requires generative pixel synthesis.


## The app

`app.py` is a two-tab Streamlit application:

- **Demo** — plays the precomputed Telugu → English demo: original video, the
  landmark-prediction video (green dots dancing to the English audio), the
  reanimated result, and the strongest-modulation frame comparison.
- **Try your own** — upload any short talking-head video (mp4) and a dubbed audio
  track (wav). The full pipeline runs on your files — including training a fresh
  model — with a live progress bar (~2–4 minutes on CPU), then shows your original,
  the landmark predictions, the reanimated result, and an automatically selected
  strongest-modulation frame.

Each upload is processed in its own isolated folder under `data/runs/`, so runs
never collide.


## Requirements

- **Python 3.9** (required: `mediapipe==0.10.9` has no wheels for newer Pythons)
- Windows, macOS, or Linux (developed and tested on Windows 10/11)
- No GPU needed — training and inference run on CPU

The pinned versions in `requirements.txt` matter and should not be upgraded
independently: `mediapipe 0.10.9` requires `protobuf < 4`, which requires
`tensorflow 2.15` (the last release compatible with protobuf 3.20.x), which
requires `keras 2.15`. Upgrading any one of them breaks the chain.


## How to run

```bash
git clone https://github.com/MedhaElluru/lip-sync-dubbing.git
cd lip-sync-dubbing

# create and activate a Python 3.9 environment (conda shown; venv works too)
conda create -n lipsync python=3.9 -y
conda activate lipsync

pip install -r requirements.txt

python run_app.py
```

Then open http://localhost:8501 in your browser.

Note: launch with `python run_app.py`, **not** `streamlit run app.py`. The
launcher patches a Python ssl issue on Windows machines whose certificate store
contains a malformed certificate (it loads certificates individually and skips
unparseable ones instead of failing wholesale). On machines without the issue the
patch is a no-op.

## Project structure

```
pipeline/     the nine-stage pipeline as importable functions + run.py orchestrator
audit/        diagnostic and verification scripts used to validate each stage
scripts/      the original standalone research scripts the pipeline was refactored from
demo_assets/  the precomputed demo media used by the app's Demo tab
app.py        two-tab Streamlit application
run_app.py    launcher (ssl patch + streamlit bootstrap)
```


## Roadmap

- **Demo 2:** Wav2Lip comparison — the same video and dub through a pretrained
  generative model, side by side with this pipeline's output.
- Upload robustness: graceful handling of mid-video face-detection dropouts,
  audio format conversion, and length caps.