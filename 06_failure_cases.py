import os

import cv2  # OpenCv
from ultralytics import YOLO

MODEL = "runs/detect/yolo11n_bdd6_640/weights/best.pt"
IMG_DIR = "data/yolo/images/test"
LABEL_DIR = "data/yolo/labels/test"
OUT_DIR = "runs/failures"


# common interview task
def iou(a, b):
    """IoU of two boxes given as [x1, y1, x2, y2]"""
    inter_w = min(a[2], b[2]) - max(a[0], b[0])  # right - left
    inter_h = min(a[3], b[3]) - max(a[1], b[1])  # lower - upper
    if inter_w <= 0 or inter_h <= 0:
        return 0.0  # boxes don't overlap so IoU = 0
    inter = inter_w * inter_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def read_labels(path):
    """Read a YOLO label file(class, center coords, box dims), output a list of [class, x1, y1, x2, y2] containing relative coords"""
    boxes = []
    with open(path) as f:
        for line in f:
            cls, xc, yc, w, h = line.split()
            xc, yc, w, h = float(xc), float(yc), float(w), float(h)
            boxes.append([int(cls), xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
    return boxes


if __name__ == "__main__":
    model = YOLO(MODEL)
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = [f"{IMG_DIR}/{name}" for name in os.listdir(IMG_DIR)]  # image paths

    per_image = []  # list of tuples containing data about each image
    for result in model.predict(
        paths, device=0, stream=True, verbose=False
    ):  # stream for one image at a time to not fill memory
        name = os.path.basename(result.path)
        true_boxes = read_labels(
            f"{LABEL_DIR}/{name.replace('.jpg', '.txt')}"
        )  # name is from IMG_DIR so it has .jpg

        pred_boxes = []  # predicted boxes
        for box, cls in zip(result.boxes.xyxyn.tolist(), result.boxes.cls.tolist()):
            pred_boxes.append(
                [int(cls)] + box
            )  # cls is a tensor of floats, then turned to a list, so we must apply int()

        # We search for misses

        used = [False] * len(
            pred_boxes
        )  # which predictions already matched an object in this image

        missed = 0
        for b in true_boxes:  # for each real object
            found = False
            for i, p in enumerate(pred_boxes):  # we look for it in the unused ones
                if not used[i] and p[0] == b[0] and iou(b[1:], p[1:]) >= 0.5:
                    # every prediction can be used for one single object
                    used[i] = True
                    found = True
                    break
            if not found:
                missed += 1
        false_positives = used.count(
            False
        )  # predictions that did not match any true box

        per_image.append(
            (
                missed + false_positives,
                missed,
                false_positives,
                result.path,
                true_boxes,
                pred_boxes,
            )
        )

    per_image.sort(
        reverse=True
    )  # for a list of tuples, sorts by first element in each tuple (most errors first)

    for rank, (
        errors,
        missed,
        false_positives,
        path,
        true_boxes,
        pred_boxes,
    ) in enumerate(per_image[:10], start=1):  # first 10
        img = cv2.imread(path)
        h, w = img.shape[:2]  # dimentions in pixels
        for b in true_boxes:
            cv2.rectangle(
                img,
                (int(b[1] * w), int(b[2] * h)),
                (int(b[3] * w), int(b[4] * h)),
                (0, 255, 0),  # color(BGR)
                2,  # thickness
            )
        for p in pred_boxes:  # red = prediction
            cv2.rectangle(
                img,
                (int(p[1] * w), int(p[2] * h)),
                (int(p[3] * w), int(p[4] * h)),
                (0, 0, 255),
                2,
            )
        cv2.imwrite(f"{OUT_DIR}/{rank:02d}_missed{missed}_fp{false_positives}.jpg", img)
        print(
            rank,
            os.path.basename(path),
            "| missed:",
            missed,
            "| false alarms:",
            false_positives,
        )
