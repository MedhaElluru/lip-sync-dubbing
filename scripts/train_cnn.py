import numpy as np
import json
import tensorflow as tf

best_path_frame = np.load("data/output/best_path_frame.npy")
mfcc_frames = np.load("data/output/mfcc_frames.npy")
with open('data/output/landmarks.json') as f:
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
    if original_frame < len(landmarks):
        x.append(mfcc_frames[dubbed_frame])
        y.append(np.array(landmarks[original_frame]["lip_coords"]).flatten())

x = np.array(x) #mfcc frame shape 13
y = np.array(y) # lips coordinates shape 40*2 = 80

x_mean = x.mean(axis=0)
x_std = x.std(axis=0)
x_norm = (x - x_mean) / (x_std + 1e-8)

y_norm = y / np.array([478, 850] * 40) 

np.save("models/x_mean.npy", x_mean)
np.save("models/x_std.npy", x_std)


#  CNN Architecture
import keras
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(x.shape[1],)))
#model.add(Dropout(0.3))
model.add(Dense(128, activation='relu'))
#model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(80, activation='linear'))

model.compile(optimizer='adam', loss='mean_squared_error', metrics = ['mae'])

model.fit(x_norm, y_norm, epochs=50, batch_size=16, validation_split=0.2)
model.save('models/lip_cnn.keras')

predicted_norm = model.predict(x_norm)
predicted_coords = predicted_norm * np.array([478, 850] * 40)
np.save('data/output/predicted_coords.npy', predicted_coords)
