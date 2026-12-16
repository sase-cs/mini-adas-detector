# Mini ADAS Detector (work in progress)

Camera-based object detection for driver assistance, from training in Python to multi-threaded inference in C++.

**Pipeline:** driving data → fine-tune YOLO11n (PyTorch) → evaluate (mAP, PR curve, day vs. night) → export to ONNX → C++ inference with OpenCV DNN → 2-thread pipeline → latency/FPS measurements

## Status

- [x] Setup + pretrained YOLO11n on a dashcam video (~51 FPS model time on an RTX 5070 Laptop GPU)
- [x] Data exploration on a BDD100K subset (Pandas)
- [x] Fine-tuning on 6 driving classes (50 epochs)
- [x] Evaluation on a held-out test set (mAP, precision/recall, PR curve, confusion matrix, day vs. night)
- [x] Failure analysis of the worst test images
- [x] ONNX export, checked against the PyTorch model
- [ ] C++ inference (OpenCV DNN, own preprocessing + NMS)
- [ ] Multi-threaded pipeline + benchmarks

## Data

BDD100K (validation split), a 3,000-image subset loaded with FiftyOne from the Hugging Face copy `dgural/bdd100k`.

- **Classes (6):** car, truck, bus, pedestrian, rider, two-wheeler (bicycle + motorcycle merged, because both are rare). Traffic lights and signs are left out to keep the task to vehicles and people.
- **Split:** 70 / 15 / 15 → 2,091 train / 448 val / 449 test images, stratified by time of day, so every split has the same day / night mix (about 54% day, 38% night, 9% dawn/dusk).
- **Imbalance:** cars dominate (30,101 boxes) while rider (204), bicycle (311) and motorcycle (170) are rare.
- **Small objects:** 55% of all boxes are smaller than 32×32 px, in daytime and at night alike. This is the main reason the scores below are modest.

| Boxes per class                                  | Object sizes                              |
| ------------------------------------------------ | ----------------------------------------- |
| ![boxes per class](docs/images/01_boxes_per_class.png) | ![object sizes](docs/images/03_object_sizes.png) |

## Training

YOLO11n (2,598,266 parameters, 6.4 GFLOPs), fine-tuned from the COCO weights (transfer learning) at 640×640, batch 16, on an RTX 5070 Laptop GPU: about 10 s per epoch, about 9 minutes for 50 epochs. The best checkpoint is epoch 47 (validation mAP50 0.431, mAP50-95 0.249).

I also trained for 100 epochs. It did not help: the best checkpoint (epoch 78) reaches mAP50 0.417, and from epoch 40 to 100 the validation box loss improves only from 1.31 to 1.28 while the training box loss keeps falling (1.28 to 1.15), which is the start of overfitting. The final model is the 50-epoch one.

| 50 epochs (final)                                      | 100 epochs (no gain)                                    |
| ------------------------------------------------------ | ------------------------------------------------------- |
| ![training curves 50](docs/images/05_training_curves_e50.png) | ![training curves 100](docs/images/06_training_curves_e100.png) |

## Results on the test set (449 images, never used for training or choosing the model)

| Overall | mAP50 | mAP50-95 | Precision | Recall |
| ------- | ----- | -------- | --------- | ------ |
| 6 classes | 0.420 | 0.24 | 0.592 | 0.386 |

| Class | car | truck | bus | pedestrian | rider | two-wheeler |
| ----- | --- | ----- | --- | ---------- | ----- | ----------- |
| mAP50 | 0.673 | 0.387 | 0.374 | 0.448 | 0.304 | 0.334 |

| Time of day | Images | mAP50 | Precision | Recall |
| ----------- | ------ | ----- | --------- | ------ |
| Day | 240 | 0.427 | 0.648 | 0.372 |
| Night | 170 | 0.418 | 0.491 | 0.454 |

At night the model finds more of the objects (recall 0.45 vs. 0.37) but raises more false alarms (precision 0.49 vs. 0.65), so mAP50 ends up almost equal. Per-class night numbers rest on very few objects (11–15 instances for the rare classes), so they are not reliable. The 39 dawn/dusk test images are only part of the overall numbers.

| Confusion matrix                                   | Precision-recall curve                  |
| -------------------------------------------------- | --------------------------------------- |
| ![confusion matrix](docs/images/07_confusion_matrix.png) | ![PR curve](docs/images/08_pr_curve.png) |

What the confusion matrix shows:

- **Similar vehicles are mixed up:** 29% of trucks and 34% of buses are called "car", and 13% of riders are called "pedestrian".
- **Small or thin classes are missed most often:** rider (32% missed), pedestrian (28%), two-wheeler (24%).
- **Most false alarms are "car":** 58% of all false alarms are background predicted as a car.

## Failure analysis

I ran the model on every test image and ranked them by the number of errors (missed objects + false alarms). The 10 worst images have 15–26 missed objects and 3–11 false alarms each. Four patterns show up again and again:

1. **Small, distant objects** (a few pixels tall) are missed. At 640×640 there is simply too little detail left.
2. **Occlusion and truncation:** cars hidden behind other cars, or cut off by the image border, are missed.
3. **Localization errors:** a box that overlaps the real object with IoU below 0.5 counts twice, once as a miss and once as a false alarm.
4. **Crowded scenes:** neighbouring cars are merged into a single box.

Green boxes are the ground truth, red boxes are the model's predictions.

| Worst test image, daytime (26 missed, 5 false alarms) | Rank 5, night (18 missed, 8 false alarms) |
| ----------------------------------------------------- | ----------------------------------------- |
| ![worst failure, day](docs/images/09_failure_day.jpg) | ![failure at night](docs/images/10_failure_night.jpg) |

- **Left:** the vans and the truck close to the camera are found (green and red overlap), but the many small cars far down the street, and the cars partly hidden behind the traffic cones on the right, have only a green box, so they were missed.
- **Right:** the van on the left is found, but in the dense traffic ahead the small cars overlap each other and the red boxes do not line up with the green ones, which gives a mix of misses, extra boxes and badly placed boxes.

## ONNX export

`07_export_onnx.py` exports the final model to ONNX (opset 12, fixed input `1×3×640×640`, FP32, 10.2 MB) with Ultralytics. As a sanity check, the `.pt` and the `.onnx` give the same number of detections on a test image (19 and 19).

The output tensor has shape `1×10×8400`: 8,400 candidate boxes (80×80 + 40×40 + 20×20 grid cells), each with 4 box values (`cx, cy, w, h` in pixels of the 640×640 input) and 6 class scores. The graph viewed in Netron shows that the box decoding and the sigmoid on the class scores are already inside the model, and that **there is no NMS node**. Filtering by confidence, NMS and rescaling the boxes to the original image are left to the C++ code (next step).

![Netron: end of the ONNX graph](docs/images/11_onnx_graph_output.png)

## Failure cases of the pretrained model

Before fine-tuning, the pretrained YOLO11n (trained on COCO, not on driving data) already finds cars well, but it makes typical mistakes on my test video:

| The car's own hood detected as a car (0.42) | A trash can detected as a person (0.27)       |
| ------------------------------------------- | --------------------------------------------- |
| ![hood](docs/images/before_hood.png)        | ![trash can](docs/images/before_trashcan.png) |

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics fiftyone huggingface_hub pandas matplotlib scikit-learn
python 00_pretrained_demo.py    # put a dashcam video at data/videos/drive.mp4
python 01_load_bdd.py           # download the BDD100K subset, save the boxes to data/bdd_boxes.csv
python 02_explore_data.py       # plots + summary of the data
python 03_prepare_yolo.py       # split 70/15/15, write images + labels in YOLO format
python 04_train.py              # fine-tune YOLO11n (50 epochs)
python 05_evaluate.py           # test set: overall, day, night
python 06_failure_cases.py      # draw the 10 worst test images to runs/failures/
python 07_export_onnx.py        # export best.pt to best.onnx and compare both
```

Results are saved to `runs/`. The data, the weights (`.pt`) and the `.onnx` file are not in the repository; they are recreated by the scripts above.

## Credits

- **Data:** [BDD100K](https://bdd-data.berkeley.edu/) — F. Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020. Used here for education and non-commercial purposes. The dataset itself is not included in this repository; only two annotated frames are shown above to illustrate failure cases.
- **Model:** YOLO11 by [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
