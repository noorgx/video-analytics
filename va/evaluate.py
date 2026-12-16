"""One evaluator for every model: predictions -> COCO json -> pycocotools mAP50-95, overall and per class."""

import contextlib
import io
from pathlib import Path

import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASSES = ["person", "bicycle", "car", "heavy"]


def _ground_truth(images: list[Path], labels_dir: Path):
    gt = {"images": [], "annotations": [], "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)]}
    sizes = {}
    for idx, img in enumerate(images):
        h, w = cv2.imread(str(img)).shape[:2]
        sizes[img.name] = (idx, w, h)
        gt["images"].append({"id": idx, "width": w, "height": h, "file_name": img.name})
        for line in (labels_dir / img.with_suffix(".txt").name).read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            bw, bh = float(bw) * w, float(bh) * h
            x, y = float(cx) * w - bw / 2, float(cy) * h - bh / 2
            gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": idx, "category_id": int(c),
                                      "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
    return gt, sizes


def evaluate(model, images_dir: Path, labels_dir: Path, class_map: dict[int, int] | None, conf: float = 0.001) -> dict:
    images = sorted(images_dir.glob("*.jpg"))
    gt, sizes = _ground_truth(images, labels_dir)
    dets = []
    # A folder source streams one image at a time; a Python list is batched all at once (7 GB, OOM).
    for res in model.predict(str(images_dir), conf=conf, iou=0.6, imgsz=640, device=0, verbose=False, stream=True):
        idx = sizes[Path(res.path).name][0]
        for (x1, y1, x2, y2), c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            c = int(c) if class_map is None else class_map.get(int(c))
            if c is None:
                continue
            dets.append({"image_id": idx, "category_id": c, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        cd = cg.loadRes(dets) if dets else None
        out = {}
        for name, cats in [("all", list(range(4)))] + [(n, [i]) for i, n in enumerate(CLASSES)]:
            e = COCOeval(cg, cd, "bbox")
            e.params.catIds = cats
            e.evaluate()
            e.accumulate()
            e.summarize()
            out[name] = {"mAP50_95": round(float(e.stats[0]), 4), "mAP50": round(float(e.stats[1]), 4)}
    return out
