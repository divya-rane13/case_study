from ultralytics import YOLO
import os

BASE = os.path.dirname(os.path.abspath(__file__))

model_path = None

for root, dirs, files in os.walk(BASE):
    if "best.pt" in files:
        model_path = os.path.join(root, "best.pt")
        break

print("Model found at:", model_path)

model = YOLO(model_path)