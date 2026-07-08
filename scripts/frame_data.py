import json
import numpy as np

landmarks = json.load(open('data/output/landmarks.json'))
mfcc_frames = np.load('data/output/mfcc_frames.npy')

merge = []
for i in range(len(mfcc_frames)):
    
    frame_data = {
        "frame": landmarks[i]["frame"],
        "lip_coords": landmarks[i]["lip_coords"],
        "mfcc": mfcc_frames[i].tolist()
    }
    merge.append(frame_data)

with open('data/output/frame_data.json', 'w') as f:
    json.dump(merge, f, indent=4)