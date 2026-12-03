# Mini ADAS Detector (work in progress)

Camera-based object detection for driver assistance, from training in Python to multi-threaded inference in C++.

**Pipeline (planned):** driving data → fine-tune YOLO11n (PyTorch) → evaluate (mAP, PR curve, day vs. night) → export to ONNX → C++ inference with OpenCV DNN → 2-thread pipeline → latency/FPS measurements

## Status

- [x] Setup + pretrained YOLO11n on a dashcam video (~51 FPS model time on an RTX 5070 Laptop GPU)
- [ ] Data exploration on a BDD100K subset (Pandas)
- [ ] Fine-tuning + evaluation
- [ ] ONNX export + C++ inference
- [ ] Multi-threaded pipeline + benchmarks
