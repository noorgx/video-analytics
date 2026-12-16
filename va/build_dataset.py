"""COCO 2017 val -> a 4-class YOLO dataset for street analytics: person, bicycle, car, heavy (bus + truck).
Seeded 80/20 split by image. Images without these classes are dropped; crowd annotations ignored."""

import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "street4"
CLASSES = ["person", "bicycle", "car", "heavy"]
COCO_TO_OURS = {1: 0, 2: 1, 3: 2, 6: 3, 8: 3}  # person, bicycle, car, bus, truck


def main(seed: int = 7):
    for z in ("val2017.zip", "annotations_trainval2017.zip"):
        target = DATA / ("val2017" if z.startswith("val") else "annotations")
        if not target.exists():
            zipfile.ZipFile(DATA / z).extractall(DATA)
    coco = json.loads((DATA / "annotations" / "instances_val2017.json").read_text())
    images = {im["id"]: im for im in coco["images"]}
    labels: dict[int, list[str]] = {}
    counts = Counter()
    for a in coco["annotations"]:
        cls = COCO_TO_OURS.get(a["category_id"])
        if cls is None or a.get("iscrowd"):
            continue
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        if w < 2 or h < 2:
            continue
        cx, cy = (x + w / 2) / im["width"], (y + h / 2) / im["height"]
        labels.setdefault(im["id"], []).append(f"{cls} {cx:.6f} {cy:.6f} {w / im['width']:.6f} {h / im['height']:.6f}")
        counts[CLASSES[cls]] += 1
    ids = sorted(labels)
    random.Random(seed).shuffle(ids)
    cut = int(len(ids) * 0.8)
    if OUT.exists():
        shutil.rmtree(OUT)
    for split, part in (("train", ids[:cut]), ("val", ids[cut:])):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        for i in part:
            name = images[i]["file_name"]
            shutil.copy(DATA / "val2017" / name, OUT / "images" / split / name)
            (OUT / "labels" / split / name.replace(".jpg", ".txt")).write_text("\n".join(labels[i]) + "\n")
    (OUT / "street4.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n" +
        "".join(f"  {k}: {v}\n" for k, v in enumerate(CLASSES)))
    print({"images": len(ids), "train": cut, "val": len(ids) - cut, "boxes": dict(counts)})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
