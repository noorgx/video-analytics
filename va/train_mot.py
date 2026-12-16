"""Domain fine-tune on MOT16 surveillance frames (frozen backbone, low learning rate), then compare
tracking on 3 held-out sequences against the pretrained model."""

import json
from pathlib import Path

from ultralytics import YOLO

from va import track_eval

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = YOLO("yolo11s.pt")
    model.train(data=str(ROOT / "data" / "mot-domain" / "mot.yaml"), epochs=30, imgsz=1088, batch=8, device=0, workers=4,
                freeze=10, lr0=0.002, lrf=0.1, optimizer="AdamW", cos_lr=True, project=str(ROOT / "runs"), name="mot-domain",
                exist_ok=True, seed=7, plots=True, verbose=False)
    best = str(ROOT / "runs" / "mot-domain" / "weights" / "best.pt")
    held = ["MOT16-04", "MOT16-10", "MOT16-13"]
    out = {"held_out": held,
           "pretrained": track_eval.run("yolo11s.pt", 0, sequences=held),
           "fine_tuned_mot": track_eval.run(best, 0, sequences=held)}
    (ROOT / "runs" / "tracking-heldout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {m: v[m] for m in ("MOTA", "IDF1", "id_switches", "precision", "recall", "fps_detect_track")}
                      for k, v in out.items() if k != "held_out"}, indent=1))


if __name__ == "__main__":
    main()
