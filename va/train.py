"""Fine-tune YOLO11s on the street4 set and compare with the pretrained model on the same val split.
Both are scored by one evaluator (pycocotools mAP50-95, pretrained classes mapped to ours)."""

import json
import sys
from pathlib import Path

from ultralytics import YOLO

from va.evaluate import evaluate

DATA = Path(__file__).resolve().parents[1] / "data" / "street4"
RUNS = Path(__file__).resolve().parents[1] / "runs"
# Pretrained COCO class ids -> ours (bus and truck merge into "heavy")
COCO_MAP = {0: 0, 1: 1, 2: 2, 5: 3, 7: 3}


def main(epochs: int = 40, base: str = "yolo11s.pt"):
    baseline = evaluate(YOLO(base), DATA / "images" / "val", DATA / "labels" / "val", class_map=COCO_MAP)
    model = YOLO(base)
    model.train(data=str(DATA / "street4.yaml"), epochs=epochs, imgsz=640, batch=32, device=0, workers=4,
                project=str(RUNS), name="street4", exist_ok=True, seed=7, deterministic=False, plots=True, verbose=False)
    best = RUNS / "street4" / "weights" / "best.pt"
    tuned = evaluate(YOLO(str(best)), DATA / "images" / "val", DATA / "labels" / "val", class_map=None)
    result = {"base_model": base, "epochs": epochs, "pretrained": baseline, "fine_tuned": tuned, "weights": str(best)}
    (RUNS / "metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
