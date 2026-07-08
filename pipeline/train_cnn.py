# pipeline/train_predict.py
import numpy as np
import json
import os
from keras.models import Sequential, load_model
from keras.layers import Dense


def train_cnn(landmarks_path, mfcc_frames_path, best_path_path, workdir,
              frame_w, frame_h, epochs=50):
    best_path_frame = np.load(best_path_path)
    mfcc_frames = np.load(mfcc_frames_path)
    with open(landmarks_path) as f:
        landmarks = json.load(f)

    best_path_frame_reduced = []
    seen = set()
    for (dubbed_frame, original_frame) in best_path_frame:
        if dubbed_frame not in seen:
            best_path_frame_reduced.append([dubbed_frame, original_frame])
            seen.add(dubbed_frame)

    x = []
    y = []

    for (dubbed_frame, original_frame) in best_path_frame_reduced:
        if original_frame < len(landmarks) and dubbed_frame < len(mfcc_frames):
            x.append(mfcc_frames[dubbed_frame])
            y.append(np.array(landmarks[original_frame]["lip_coords"]).flatten())

    x = np.array(x)   # mfcc frame shape 13
    y = np.array(y)   # lips coordinates shape 40*2 = 80

    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_norm = (x - x_mean) / (x_std + 1e-8)

    coord_scale = np.array([frame_w, frame_h] * 40)   # was hardcoded [478, 850]
    y_norm = y / coord_scale

    np.save(os.path.join(workdir, 'x_mean.npy'), x_mean)
    np.save(os.path.join(workdir, 'x_std.npy'), x_std)
    np.save(os.path.join(workdir, 'coord_scale.npy'), coord_scale)

    model = Sequential()
    model.add(Dense(64, activation='relu', input_shape=(x.shape[1],)))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(80, activation='linear'))

    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
    history = model.fit(x_norm, y_norm, epochs=epochs, batch_size=16,
                        validation_split=0.2, verbose=2)

    model_path = os.path.join(workdir, 'lip_cnn.keras')
    model.save(model_path)

    val_loss = float(history.history['val_loss'][-1])
    return model_path, val_loss


def predict_coords(model_path, mfcc_frames_path, workdir):
    model = load_model(model_path)
    x_mean = np.load(os.path.join(workdir, 'x_mean.npy'))
    x_std = np.load(os.path.join(workdir, 'x_std.npy'))
    coord_scale = np.load(os.path.join(workdir, 'coord_scale.npy'))

    mfcc_frames = np.load(mfcc_frames_path)
    x_norm = (mfcc_frames - x_mean) / (x_std + 1e-8)

    predicted_norm = model.predict(x_norm, verbose=0)
    predicted_coords = predicted_norm * coord_scale

    coords_path = os.path.join(workdir, 'predicted_coords.npy')
    np.save(coords_path, predicted_coords)
    return coords_path