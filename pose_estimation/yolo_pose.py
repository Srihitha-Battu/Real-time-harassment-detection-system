import cv2
from ultralytics import YOLO

# Load YOLOv8 pose model
model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture("test1.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)

    for r in results:
        if r.keypoints is None:
            continue

        keypoints = r.keypoints.xy.cpu().numpy()
        # shape: (num_people, 17, 2)

        print(keypoints.shape)


        for person_kps in keypoints:
            for (x, y) in person_kps:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)

    cv2.imshow("YOLOv8 Pose Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
