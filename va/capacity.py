"""How many camera streams one inference service handles: N concurrent clients post real 1080p frames
for a fixed time; reports frames/s, latency percentiles and the number of 25 fps streams that fits."""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

URL = "http://localhost:8090/detect?conf=0.1"
FRAMES = [p.read_bytes() for p in sorted(Path("data/MOT16/train/MOT16-04/img1").glob("*.jpg"))[:200]]


async def client(c: httpx.AsyncClient, stop: float, lat: list, model: list):
    i = 0
    while time.perf_counter() < stop:
        t0 = time.perf_counter()
        r = await c.post(URL, content=FRAMES[i % len(FRAMES)])
        lat.append((time.perf_counter() - t0) * 1000)
        model.append(r.json()["ms"]["model"])
        i += 1


async def run(concurrency: int, seconds: int = 20) -> dict:
    lat, model = [], []
    async with httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=concurrency)) as c:
        stop = time.perf_counter() + seconds
        await asyncio.gather(*(client(c, stop, lat, model) for _ in range(concurrency)))
    q = statistics.quantiles(lat, n=100)
    fps = len(lat) / seconds
    return {"concurrency": concurrency, "frames_per_s": round(fps, 1), "p50_ms": round(q[49], 1), "p95_ms": round(q[94], 1),
            "model_ms_p50": round(statistics.median(model), 1), "streams_at_25fps": int(fps // 25)}


def warm_up(n: int = 20) -> None:
    """The first requests after the service starts pay for CUDA and cuDNN initialization (tens of seconds).
    Timing them made the first row of an earlier run read 0.3 frames/s with a 31.9 s p95."""
    with httpx.Client(timeout=120) as c:
        for i in range(n):
            c.post(URL, content=FRAMES[i % len(FRAMES)]).raise_for_status()


if __name__ == "__main__":
    warm_up()
    out = [asyncio.run(run(c)) for c in map(int, sys.argv[1:] or ["1", "4", "8", "16"])]
    Path("runs/capacity.json").write_text(json.dumps(out, indent=1))
    for r in out:
        print(r)
