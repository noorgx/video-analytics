"""Public datasets: COCO 2017 val (images, annotations CC BY 4.0) and MOT16 (MOTChallenge, CC BY-NC-SA 3.0).
Idempotent (size check), atomic (.part then rename), parallel."""

import concurrent.futures as cf
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"
FILES = [
    ("http://images.cocodataset.org/zips/val2017.zip", "val2017.zip"),
    ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", "annotations_trainval2017.zip"),
    ("https://motchallenge.net/data/MOT16.zip", "MOT16.zip"),
]
UA = {"User-Agent": "video-analytics-downloader"}


def fetch(url: str, name: str) -> str:
    dest = DATA / name
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=30) as r:
        size = int(r.headers["Content-Length"])
    if dest.exists() and dest.stat().st_size == size:
        return f"skip {name}"
    part = dest.with_suffix(".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if part.stat().st_size == size:
                part.replace(dest)
                return f"got {name} {size / 1e6:.0f} MB"
        except OSError:
            time.sleep(10 * (attempt + 1))
    return f"FAILED {name}"


DATA.mkdir(exist_ok=True)
with cf.ThreadPoolExecutor(3) as pool:
    for fut in cf.as_completed([pool.submit(fetch, u, n) for u, n in FILES]):
        print(fut.result(), flush=True)
