"""ByteTrack's second association pass uses low-confidence boxes: compare detection cutoffs 0.25 vs 0.1."""

import json
from pathlib import Path

from va import track_eval

HELD = ["MOT16-04", "MOT16-10", "MOT16-13"]
out = {f"conf_{c}": track_eval.run("yolo11s.pt", 0, conf=c, sequences=HELD) for c in (0.1,)}
prev = json.loads(Path("runs/tracking-heldout.json").read_text())
prev.update(out)
Path("runs/tracking-heldout.json").write_text(json.dumps(prev, indent=1))
print(json.dumps({k: {m: v[m] for m in ("MOTA", "IDF1", "id_switches", "precision", "recall")} for k, v in out.items()}, indent=1))
