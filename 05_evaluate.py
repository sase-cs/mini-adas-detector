import os

import pandas as pd
from ultralytics import YOLO

MODEL = "runs/detect/yolo11n_bdd6_640/weights/best.pt"

if __name__ == "__main__":  # on Windows, workers would generate a loop otherwise
    model = YOLO(MODEL)

    # whole test set
    model.val(
        data="data/yolo/data.yaml",
        split="test",
        device=0,
        name="test_all",
        exist_ok=True,
    )

    # day vs night: one list of paths + 1 yaml file per condition
    splits = pd.read_csv("data/splits.csv")
    test = splits[splits["split"] == "test"]
    yolo_dir = os.path.abspath("data/yolo").replace("\\", "/")

    for timeofday in ["daytime", "night"]:
        with open(f"data/yolo/test_{timeofday}.txt", "w") as f:  # list of image paths
            for file_name in test[test["timeofday"] == timeofday]["file"]:
                f.write(f"{yolo_dir}/images/test/{file_name}\n")

        with open(f"data/yolo/test_{timeofday}.yaml", "w") as f:  # same as data.yaml
            f.write(
                f"path: {yolo_dir}\ntrain: images/train\nval: images/val\ntest: test_{timeofday}.txt\nnames:\n"
            )
            for class_id, name in model.names.items():
                f.write(f"  {class_id}: {name}\n")

        metrics = model.val(
            data=f"data/yolo/test_{timeofday}.yaml",
            split="test",
            device=0,
            name=f"test_{timeofday}",
            exist_ok=True,
        )
        print(
            timeofday,
            "| mAP50:",
            round(metrics.box.map50, 3),
            "| precision:",
            round(metrics.box.mp, 3),
            "| recall:",
            round(metrics.box.mr, 3),
        )
