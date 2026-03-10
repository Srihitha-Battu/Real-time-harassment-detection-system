import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
from stgcn.inference import STGCNInference
from cnn.inference import CNNInference
import torch

# -----------------------
# Evaluation Storage
# -----------------------
y_true = []
y_pred = []
cnn_scores_log = []
stgcn_scores_log = []
fusion_scores_log = []
fps_log = []

# -----------------------
# Models
# -----------------------
pose_model = YOLO("pose_estimation/yolov8n-pose.pt")
tracker = DeepSort(max_age=30)

# -----------------------
# ST-GCN + CNN
# -----------------------
stgcn = STGCNInference(
    weight_path="stgcn/weights/st_gcn.kinetics.pt",
    device="cpu"
)

cnn = CNNInference(device="cpu")

WINDOW_SIZE = 30   # sliding window length


# -----------------------
# Video
# -----------------------
VIDEO_PATH = "videos/test3.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

# -----------------------
# Skeleton buffer
# track_id -> list of skeletons
# -----------------------
track_skeletons = {}

def build_stgcn_tensor(skeleton_list):
    """
    skeleton_list: list of (17, 2) keypoints
    returns tensor of shape (1, 3, T, 18, 1)
    """
    T = len(skeleton_list)
    data = np.zeros((3, T, 18, 1))

    for t, kp in enumerate(skeleton_list):
        for j in range(17):
            data[0, t, j, 0] = kp[j, 0]  # x
            data[1, t, j, 0] = kp[j, 1]  # y
            data[2, t, j, 0] = 1.0       # confidence

    data = torch.tensor(data, dtype=torch.float32)
    data = data.unsqueeze(0)  # (1, 3, T, 18, 1)
    return data


while cap.isOpened():

    import time
    start_time = time.time()

    
    ret, frame = cap.read()
    if not ret:
        break

    # -----------------------
    # YOLO Pose detection
    # -----------------------
    results = pose_model(frame, conf=0.5)

    detections = []
    all_keypoints = []

    for r in results:
        if r.boxes is None or r.keypoints is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        keypoints = r.keypoints.xy.cpu().numpy()

        for box, kp in zip(boxes, keypoints):
            x1, y1, x2, y2 = box
            detections.append(
                [[int(x1), int(y1), int(x2 - x1), int(y2 - y1)], 1.0, "person"]
            )
            all_keypoints.append(kp)

    # -----------------------
    # DeepSORT tracking
    # -----------------------
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())

        # Match skeleton by bbox proximity (simple & effective)
        cx = (l + r) // 2
        cy = (t + b) // 2

        for kp in all_keypoints:
            kp_cx = int(np.mean(kp[:, 0]))
            kp_cy = int(np.mean(kp[:, 1]))

            if abs(cx - kp_cx) < 50 and abs(cy - kp_cy) < 50:
                if track_id not in track_skeletons:
                    track_skeletons[track_id] = []

                track_skeletons[track_id].append(kp)

            # 🔒 keep only last WINDOW_SIZE skeletons
                if len(track_skeletons[track_id]) > WINDOW_SIZE:
                    track_skeletons[track_id] = track_skeletons[track_id][-WINDOW_SIZE:]

        # -----------------------
        # CNN inference (appearance)
        # -----------------------
        person_crop = frame[t:b, l:r]
        cnn_score = 0.0

        if person_crop.size != 0:
            cnn_score = cnn.predict(person_crop)

        decision = "NORMAL"

        # default ST-GCN outputs
        stgcn_label = 0
        stgcn_prob = np.array([[1.0, 0.0]])

        # -----------------------
        # ST-GCN inference (motion)
        # -----------------------
        if track_id in track_skeletons and len(track_skeletons[track_id]) >= WINDOW_SIZE:
            skeleton_seq = track_skeletons[track_id][-WINDOW_SIZE:]
            stgcn_tensor = build_stgcn_tensor(skeleton_seq)
            stgcn_label, stgcn_prob = stgcn.predict(stgcn_tensor)

        # -----------------------
        # Fusion logic
        # -----------------------
        if stgcn_label == 1 and cnn_score > 0.6:
            decision = "HARASSMENT"
        elif stgcn_prob[0][1] > 0.85:
            decision = "HARASSMENT"

        # -----------------------
        # Logging predictions
        # -----------------------

        # Replace this with real ground truth label
        ground_truth = 1  # 0 = normal, 1 = harassment

        pred_label = 1 if decision == "HARASSMENT" else 0

        y_true.append(ground_truth)
        y_pred.append(pred_label)

        cnn_scores_log.append(cnn_score)
        stgcn_scores_log.append(stgcn_prob[0][1])
        fusion_scores_log.append(max(cnn_score, stgcn_prob[0][1]))

        # -----------------------
        # Draw results
        # -----------------------
        color = (0, 0, 255) if decision == "HARASSMENT" else (0, 255, 0)

        cv2.rectangle(frame, (l, t), (r, b), color, 2)
        cv2.putText(
            frame,
            f"ID {track_id} | {decision}",
            (l, t - 10),
            cv2.
            FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        end_time = time.time()
        fps_log.append(1 / (end_time - start_time))
    cv2.imshow("Pose + DeepSORT Integration", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# -----------------------
# Save logs for evaluation
# -----------------------
import pickle

with open("evaluation_logs.pkl", "wb") as f:
    pickle.dump({
        "y_true": y_true,
        "y_pred": y_pred,
        "cnn": cnn_scores_log,
        "stgcn": stgcn_scores_log,
        "fusion": fusion_scores_log,
        "fps": fps_log
    }, f)

print("Logs saved successfully")
