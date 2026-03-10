from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# replace with your video path
results = model("test.mp4", show=True, classes=[0])
