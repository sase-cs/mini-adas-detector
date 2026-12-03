# Mini ADAS Detector (work in progress)

Camera-based object detection for driver assistance, from training in Python to multi-threaded inference in C++.

**Pipeline (planned):** driving data → fine-tune YOLO11n (PyTorch) → evaluate (mAP, PR curve, day vs. night) → export to ONNX → C++ inference with OpenCV DNN → 2-thread pipeline → latency/FPS measurements

## Status

- [x] Setup + pretrained YOLO11n on a dashcam video (~51 FPS model time on an RTX 5070 Laptop GPU)
- [x] First failure-case analysis of the pretrained model (see below)
- [ ] Data exploration on a BDD100K subset (Pandas)
- [ ] Fine-tuning + evaluation (mAP, precision/recall, PR curve)
- [ ] ONNX export + C++ inference
- [ ] Multi-threaded pipeline + benchmarks

## Failure cases of the pretrained model

The pretrained YOLO11n (trained on COCO, not on driving data) already finds cars well, but it makes typical mistakes:

| The car's own hood detected as a car (0.42) | A trash can detected as a person (0.27)       |
| ------------------------------------------- | --------------------------------------------- |
| ![hood](docs/images/before_hood.png)        | ![trash can](docs/images/before_trashcan.png) |

Next: fine-tune on driving data (BDD100K) and measure whether these false positives disappear.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics
python 00_pretrained_demo.py    # put a dashcam video at data/videos/drive.mp4
```

Results are saved to `runs/detect/`.
