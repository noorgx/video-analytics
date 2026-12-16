"""Tracking on the 3 MOT16 sequences the domain model never saw: pretrained vs fine-tuned."""

import json
from pathlib import Path

from va import track_eval

HELD = ["MOT16-04", "MOT16-10", "MOT16-13"]
out = {"held_out": HELD, "pretrained": track_eval.run("yolo11s.pt", 0, sequences=HELD),
       "fine_tuned_mot": track_eval.run("runs/mot-domain/weights/best.pt", 0, sequences=HELD)}
Path("runs/tracking-heldout.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: {m: v[m] for m in ("MOTA", "IDF1", "id_switches", "precision", "recall", "fps_detect_track")}
                  for k, v in out.items() if k != "held_out"}, indent=1))
