import os

from ultralytics import YOLO

PT = "runs/detect/yolo11n_bdd6_640/weights/best.pt"
ONNX = "runs/detect/yolo11n_bdd6_640/weights/best.onnx"
model = YOLO(PT)

model.export(format="onnx", imgsz=640, opset=12)

# Sanity check
IMG_DIR = "data/yolo/images/test"
path = f"{IMG_DIR}/{os.listdir(IMG_DIR)[0]}"  # first test image path

result_pt = YOLO(PT).predict(path, verbose=False, device="cpu")[0]  # [result] -> result
result_onnx = YOLO(ONNX).predict(path, verbose=False, device="cpu")[0]
print("detections .pt:   ", len(result_pt.boxes))
print("detections .onnx: ", len(result_onnx.boxes))
