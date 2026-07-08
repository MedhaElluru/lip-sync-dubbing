# pipeline/extract_landmarks.py
import mediapipe as mp
import cv2
import os
import json

mp_face_mesh = mp.solutions.face_mesh

lips_edges_points = mp_face_mesh.FACEMESH_LIPS
lips_points = set()
for edge in lips_edges_points:
    lips_points.add(edge[0])
    lips_points.add(edge[1])


def extract_landmarks(frames_dir, workdir):
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    lips_landmarks_list = []

    frame_count = 0
    for file_name in sorted(os.listdir(frames_dir)):
        image = cv2.imread(os.path.join(frames_dir, file_name))
        if image is None:
            print(f"Error: Could not read image {file_name}.")
            continue

        result = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            print(f"No face landmarks detected in {file_name}.")
            continue
        lips_landmarks = result.multi_face_landmarks[0].landmark

        lips_dict_frame = {}
        lips_dict_frame["frame"] = frame_count
        lips_dict_frame["lip_coords"] = []

        for point in lips_points:
            x = int(lips_landmarks[point].x * image.shape[1])
            y = int(lips_landmarks[point].y * image.shape[0])
            lips_dict_frame["lip_coords"].append([x, y])

        frame_count += 1
        lips_landmarks_list.append(lips_dict_frame)

    landmarks_path = os.path.join(workdir, 'landmarks.json')
    with open(landmarks_path, 'w') as f:
        json.dump(lips_landmarks_list, f, indent=4)

    return landmarks_path, frame_count