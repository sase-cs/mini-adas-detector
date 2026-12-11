import os
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split

CLASS_MAP = {
    "car": 0,
    "truck": 1,
    "bus": 2,
    "pedestrian": 3,
    "rider": 4,
    "bicycle": 5,
    "motorcycle": 5,
}
NAMES = ["car", "truck", "bus", "pedestrian", "rider", "two-wheeler"]

boxes = pd.read_csv("data/bdd_boxes.csv")
boxes["cls"] = boxes["label"].map(
    CLASS_MAP
)  # create a new column with class id or NaN if not in CLASS_MAP
kept = boxes[boxes["cls"].notna()]  # only the training classes

images = boxes.drop_duplicates("image")[["image", "timeofday"]]
images = images[images["timeofday"] != "undefined"]  # ignore the small undefined cases

# 70% train / 15% validate / 15% test split
train, rest = train_test_split(
    images, test_size=0.3, stratify=images["timeofday"], random_state=42
)  # stratify for even distribution between day and night

val, test = train_test_split(
    rest, test_size=0.5, stratify=rest["timeofday"], random_state=42
)

splits = {"train": train, "val": val, "test": test}
for split_name, split_images in splits.items():
    os.makedirs(f"data/yolo/images/{split_name}", exist_ok=True)
    os.makedirs(f"data/yolo/labels/{split_name}", exist_ok=True)

    for image_path in split_images["image"]:
        file_name = os.path.basename(image_path)
        shutil.copy(image_path, f"data/yolo/images/{split_name}/{file_name}")

        img_boxes = kept[kept["image"] == image_path]
        label_path = (
            f"data/yolo/labels/{split_name}/{file_name.replace('.jpg', '.txt')}"
        )
        with open(label_path, "w") as f:
            for row in img_boxes.itertuples():
                x_center = row.x + row.w / 2
                y_center = row.y + row.h / 2
                f.write(
                    f"{int(row.cls)} {x_center:.6f} {y_center:.6f} {row.w:.6f} {row.h:.6f}\n"
                )
    print(split_name, len(split_images), "images")

yolo_dir = os.path.abspath("data/yolo").replace(
    "\\", "/"
)  # replace every \ with / for yaml

with open("data/yolo/data.yaml", "w") as f:
    f.write(
        f"path: {yolo_dir}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    )
    for class_id, name in enumerate(NAMES):
        f.write(f"  {class_id}: {name}\n")


# remember where each image went
all_splits = pd.concat(
    [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
)
all_splits["file"] = all_splits["image"].apply(os.path.basename)
all_splits[["file", "timeofday", "split"]].to_csv("data/splits.csv", index=False)

print(all_splits.groupby(["split", "timeofday"]).size())
