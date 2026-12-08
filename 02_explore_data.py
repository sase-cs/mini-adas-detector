import os

import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("docs/images", exist_ok=True)

boxes = pd.read_csv("data/bdd_boxes.csv")

# new columns & COCO size categories
boxes["w_px"] = boxes["w"] * 1280
boxes["h_px"] = boxes["h"] * 720
boxes["area_px"] = boxes["w_px"] * boxes["h_px"]
boxes["size"] = pd.cut(
    boxes["area_px"],
    bins=[0, 32 * 32, 96 * 96, float("inf")],
    labels=["small", "medium", "large"],
)

images = boxes.drop_duplicates("image")
# First plot - boxes per class to show imbalance
boxes["label"].value_counts().sort_values().plot(
    kind="barh"
)  # sorting only for easier readability(horizontal bars->by default, largest is drawn at the bottom)
plt.title("Boxes per class (1000 BDD100K images)")
plt.xlabel("Number of boxes")
plt.tight_layout()  # so the labels and title don't get cut off at the edges
plt.savefig("docs/images/01_boxes_per_class.png")
plt.close()

# Second plot - images per time of day
images["timeofday"].value_counts().plot(kind="bar")
plt.title("Images per time of day")
plt.ylabel("Number of images")
plt.xticks(rotation=0)  # to keep the horizontal labels aligned normally
plt.tight_layout()
plt.savefig("docs/images/02_images_per_time_of_day.png")
plt.close()

# Third plot - object sizes
boxes["size"].value_counts().reindex(["small", "medium", "large"]).plot(kind="bar")
plt.title("Object sizes")
plt.ylabel("Number of boxes")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("docs/images/03_object_sizes.png")
plt.close()

# Fourth plot - objects per image
per_image = boxes.groupby("image").size()
plt.hist(per_image, bins=range(0, per_image.max() + 2, 2))
plt.title("Objects per image")
plt.xlabel("Number of objects in the image")
plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig("docs/images/04_objects_per_image.png")
plt.close()

print("Objects per image: mean", round(per_image.mean(), 1), "| max", per_image.max())
print(pd.crosstab(boxes["label"], boxes["size"]))

day = boxes[boxes["timeofday"] == "daytime"]
night = boxes[boxes["timeofday"] == "night"]
print(
    "Small objects: day",
    round(
        (day["size"] == "small").mean() * 100
    ),  # True=1, False=0 so .mean() gives the fraction of small boxes
    "%| night",
    round((night["size"] == "small").mean() * 100),
    "%",
)
