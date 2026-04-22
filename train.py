from ultralytics import YOLO

# Load model (pretrained)
model = YOLO("yolov8n.pt")   # nano version (fast)

# Train
model.train(
    data="data/data.yaml",
    epochs=20,
    imgsz=640,
    batch=16,
    name="ppe_detection"
)
