"""MOT16 -> YOLO dataset for domain fine-tuning: surveillance-camera frames, classes person and car.
Train on 4 sequences (every 2nd frame), keep 3 sequences unseen for the tracking evaluation."""

import configparser
import shutil
from pathlib import Path

MOT = Path(__file__).resolve().parents[1] / "data" / "MOT16" / "train"
OUT = Path(__file__).resolve().parents[1] / "data" / "mot-domain"
TRAIN, HELD_OUT = ["MOT16-02", "MOT16-05", "MOT16-09", "MOT16-11"], ["MOT16-04", "MOT16-10", "MOT16-13"]
# MOT16 class -> ours (person 0, car 2: same ids as street4). Pedestrian, person on vehicle, static person -> person.
CLS = {1: 0, 2: 0, 7: 0, 3: 2}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    n = 0
    for seq_name in TRAIN:
        seq = MOT / seq_name
        ini = configparser.ConfigParser()
        ini.read(seq / "seqinfo.ini")
        w, h = int(ini["Sequence"]["imWidth"]), int(ini["Sequence"]["imHeight"])
        boxes: dict[int, list[str]] = {}
        for line in (seq / "gt" / "gt.txt").read_text().splitlines():
            f, _tid, x, y, bw, bh, _flag, cls, vis = line.split(",")[:9]
            c = CLS.get(int(cls))
            if c is None or float(vis) < 0.2:
                continue
            x, y, bw, bh = max(float(x), 0), max(float(y), 0), float(bw), float(bh)
            bw, bh = min(bw, w - x), min(bh, h - y)
            if bw < 4 or bh < 4:
                continue
            boxes.setdefault(int(f), []).append(f"{c} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        frames = sorted(boxes)
        for i, f in enumerate(frames[::2]):
            split = "val" if i % 10 == 0 else "train"
            (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            name = f"{seq_name}_{f:06d}"
            shutil.copy(seq / "img1" / f"{f:06d}.jpg", OUT / "images" / split / f"{name}.jpg")
            (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(boxes[f]) + "\n")
            n += 1
    (OUT / "mot.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
                                  "names:\n  0: person\n  1: bicycle\n  2: car\n  3: heavy\n")
    print({"frames": n, "train_sequences": TRAIN, "held_out": HELD_OUT})


if __name__ == "__main__":
    main()
