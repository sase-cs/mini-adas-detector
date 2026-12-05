print("Importing libraries...")
import fiftyone.utils.huggingface as fouh
import pandas as pd

print("Loading dataset...")
dataset = fouh.load_from_hub("dgural/bdd100k", max_samples=1000)

rows = []                                   # one entry per box
for sample in dataset:
    timeofday = sample["timeofday"].label if sample["timeofday"] else "unknown"
    weather = sample["weather"].label if sample["weather"] else "unknown"

    if sample["detections"] is None:        #image with no labeled objects gets skipped
        continue

    for detection in sample["detections"].detections:
        x,y,w,h = detection.bounding_box    #relative coordinates
        rows.append({
            "image": sample.filepath,       #where the image file is on the disk
            "timeofday": timeofday,
            "weather": weather,
            "label": detection.label,       #class name
            "x":x,
            "y":y,
            "w":w,
            "h":h
        })

df = pd.DataFrame(rows)                         # from list of dicts to table
df.to_csv("data/bdd_boxes.csv", index=False)    # save without row indexes

print(df.head())
print("Boxes:", len(df), " Images:", df["image"].nunique())
print(df["label"].value_counts())                               #how many boxes per class
print(df.drop_duplicates("image")["timeofday"].value_counts())         #images per time of day


