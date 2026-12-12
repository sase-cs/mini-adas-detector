from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")

    model.train(
        data="data/yolo/data.yaml",  # dataset + 6 class names
        epochs=50,
        imgsz=640,
        device=0,  # run on dedicated GPU
        name="yolo11n_bdd6_640",  # name of results folder
    )
