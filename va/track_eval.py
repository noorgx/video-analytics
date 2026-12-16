"""Tracking quality on MOT16 train (7 sequences with ground truth): detector + ByteTrack, scored with
py-motmetrics (MOTA, IDF1, ID switches). Ground truth: pedestrians (class 1) marked for evaluation.
Distractors are not given special ignore handling, so scores are slightly below the official ones."""

import configparser
import json
import sys
import time
from pathlib import Path

import motmetrics as mm
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker
from ultralytics import YOLO

MOT = Path(__file__).resolve().parents[1] / "data" / "MOT16" / "train"


def iou_distance(a: np.ndarray, b: np.ndarray, max_iou: float = 0.5) -> np.ndarray:
    """1 - IoU for [x, y, w, h] boxes; NaN where IoU < 1 - max_iou (motmetrics' convention, NumPy 2 safe)."""
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)))
    a2, b2 = a[:, None, :], b[None, :, :]
    ix = np.clip(np.minimum(a2[..., 0] + a2[..., 2], b2[..., 0] + b2[..., 2]) - np.maximum(a2[..., 0], b2[..., 0]), 0, None)
    iy = np.clip(np.minimum(a2[..., 1] + a2[..., 3], b2[..., 1] + b2[..., 3]) - np.maximum(a2[..., 1], b2[..., 1]), 0, None)
    inter = ix * iy
    union = a2[..., 2] * a2[..., 3] + b2[..., 2] * b2[..., 3] - inter
    d = 1 - inter / np.maximum(union, 1e-9)
    d[d > max_iou] = np.nan
    return d


def load_gt(seq: Path) -> dict[int, list[tuple[int, list[float]]]]:
    gt: dict[int, list] = {}
    for line in (seq / "gt" / "gt.txt").read_text().splitlines():
        f, tid, x, y, w, h, flag, cls, _vis = line.split(",")[:9]
        if int(cls) == 1 and int(flag) == 1:
            gt.setdefault(int(f), []).append((int(tid), [float(x), float(y), float(w), float(h)]))
    return gt


def run(weights: str, person_class: int, conf: float = 0.25, sequences: list[str] | None = None) -> dict:
    model = YOLO(weights)
    acc_all, names, frames, seconds = [], [], 0, 0.0
    for seq in sorted(p for p in MOT.iterdir() if p.is_dir() and (sequences is None or p.name in sequences)):
        ini = configparser.ConfigParser()
        ini.read(seq / "seqinfo.ini")
        fps = int(ini["Sequence"]["frameRate"])
        tracker = ByteTrackTracker(frame_rate=fps, lost_track_buffer=fps)
        gt = load_gt(seq)
        acc = mm.MOTAccumulator(auto_id=True)
        images = sorted((seq / "img1").glob("*.jpg"))
        t0 = time.perf_counter()
        for i, res in enumerate(model.predict(str(seq / "img1"), conf=conf, imgsz=1280, device=0, verbose=False,
                                              stream=True, classes=[person_class]), start=1):
            det = sv.Detections.from_ultralytics(res)
            tracks = tracker.update(det)
            tracks = tracks[tracks.tracker_id >= 0]  # unconfirmed tracks carry -1
            hyp = [(int(t), [x1, y1, x2 - x1, y2 - y1]) for (x1, y1, x2, y2), t in zip(tracks.xyxy, tracks.tracker_id)]
            g = gt.get(i, [])
            dist = iou_distance(np.array([b for _, b in g], dtype=float).reshape(-1, 4),
                                np.array([b for _, b in hyp], dtype=float).reshape(-1, 4))
            acc.update([t for t, _ in g], [t for t, _ in hyp], dist)
        seconds += time.perf_counter() - t0
        frames += len(images)
        acc_all.append(acc)
        names.append(seq.name)
    mh = mm.metrics.create()
    summary = mh.compute_many(acc_all, names=names, metrics=["mota", "idf1", "num_switches", "precision", "recall"],
                              generate_overall=True)
    overall = summary.loc["OVERALL"]
    per_seq = {n: {"mota": round(float(summary.loc[n, "mota"]), 3), "idf1": round(float(summary.loc[n, "idf1"]), 3)} for n in names}
    return {"weights": weights, "MOTA": round(float(overall["mota"]), 3), "IDF1": round(float(overall["idf1"]), 3),
            "id_switches": int(overall["num_switches"]), "precision": round(float(overall["precision"]), 3),
            "recall": round(float(overall["recall"]), 3), "frames": frames, "fps_detect_track": round(frames / seconds, 1),
            "per_sequence": per_seq}


if __name__ == "__main__":
    out = {"pretrained": run("yolo11s.pt", 0), "fine_tuned": run(sys.argv[1], 0)}
    Path("runs/tracking.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {m: v[m] for m in ("MOTA", "IDF1", "id_switches", "fps_detect_track")} for k, v in out.items()}, indent=1))
