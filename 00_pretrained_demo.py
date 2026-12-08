from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # pretrained nano model (n stands for nano)
# COCO classes (Common Objects in Context), YOLO11 is trained on it
# 0 person   1 bicycle   2 car   3 motorcycle   4 airplane   5 bus   6 train   7 truck
model.predict(
    "data/videos/drive.mp4", save=True, device=0, classes=[0, 1, 2, 3, 4, 5, 6, 7]
)
