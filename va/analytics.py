"""Live analytics: RTSP -> Rust inference service -> ByteTrack -> zones, dwell, line counts, alerts.
Serves annotated MJPEG per camera, live stats over WebSocket and the alert log over REST."""

import asyncio
import json
import os
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import httpx
import numpy as np
import supervision as sv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from trackers import ByteTrackTracker

INFER = os.environ.get("INFER_URL", "http://infer:8090")
CAMERAS = json.loads(Path(os.environ.get("CAMERAS", "cameras.json")).read_text())
CLASSES = ["person", "bicycle", "car", "heavy"]
COLORS = sv.ColorPalette.from_hex(["#0072B2", "#E69F00", "#009E73", "#CC79A7"])


class Camera(threading.Thread):
    def __init__(self, cam_id: str, cfg: dict):
        super().__init__(daemon=True)
        self.id, self.cfg = cam_id, cfg
        self.frame: bytes | None = None
        self.stats = {"camera": cam_id, "title": cfg["title"], "fps": 0.0, "people": 0, "vehicles": 0, "in": 0, "out": 0,
                      "zones": {}, "latency_ms": 0.0, "model_ms": 0.0, "frames": 0, "tracks_total": 0}
        self.alerts: deque = deque(maxlen=200)
        self.client = httpx.Client(timeout=10)

    def _setup(self, w: int, h: int):
        self.zones = {n: sv.PolygonZone(polygon=(np.array(z["polygon"]) * [w, h]).astype(int)) for n, z in self.cfg["zones"].items()}
        (x1, y1), (x2, y2) = self.cfg["line"]
        self.line = sv.LineZone(start=sv.Point(x1 * w, y1 * h), end=sv.Point(x2 * w, y2 * h))
        self.tracker = ByteTrackTracker(frame_rate=25, lost_track_buffer=50)
        self.entered: dict[tuple[str, int], float] = {}  # (zone, track) -> first seen in zone
        self.alerted: set[tuple[str, int, str]] = set()
        self.seen: set[int] = set()
        self.box = sv.BoxAnnotator(color=COLORS, thickness=2)
        self.label = sv.LabelAnnotator(color=COLORS, text_scale=0.45, text_padding=3)
        self.zone_ann = {n: sv.PolygonZoneAnnotator(zone=z, color=sv.Color.from_hex("#D55E00"), thickness=2, text_scale=0.6)
                         for n, z in self.zones.items()}
        self.line_ann = sv.LineZoneAnnotator(thickness=2, text_scale=0.6)

    def alert(self, kind: str, zone: str, detail: str, key: tuple):
        if key in self.alerted:
            return
        self.alerted.add(key)
        self.alerts.appendleft({"time": time.time(), "camera": self.id, "kind": kind, "zone": zone, "detail": detail})

    def run(self):
        while True:
            cap = cv2.VideoCapture(self.cfg["url"], cv2.CAP_FFMPEG)
            if not cap.isOpened():
                time.sleep(2)
                continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                time.sleep(1)
                continue
            self._setup(frame.shape[1], frame.shape[0])
            times: deque = deque(maxlen=30)
            # Wall-clock time of each processed frame. fps comes from these, not from processing time: 1 / processing
            # time is how fast the pipeline could go (36 fps on a fast GPU), not the rate the camera delivers.
            done: deque = deque(maxlen=151)  # about 5 s: RTSP frames arrive in bursts, so 1 s windows read 33 fps on a 30 fps camera
            while ok:
                t0 = time.perf_counter()
                jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                try:
                    r = self.client.post(f"{INFER}/detect?conf=0.1", content=jpg).json()  # ByteTrack uses weak boxes (measured)
                except httpx.HTTPError:
                    time.sleep(0.5)
                    ok, frame = cap.read()
                    continue
                d = r["detections"]
                det = sv.Detections(xyxy=np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in d], dtype=float).reshape(-1, 4),
                                    confidence=np.array([x["score"] for x in d], dtype=float),
                                    class_id=np.array([x["class_id"] for x in d], dtype=int))
                tracks = self.tracker.update(det)
                tracks = tracks[tracks.tracker_id >= 0]  # unconfirmed tracks carry -1
                now = time.time()
                self.seen.update(int(t) for t in tracks.tracker_id)
                self.line.trigger(tracks[tracks.class_id == 0])
                zone_stats = {}
                for name, zone in self.zones.items():
                    inside = tracks[zone.trigger(tracks) & (tracks.class_id == 0)]
                    zc = self.cfg["zones"][name]
                    ids = {int(t) for t in inside.tracker_id}
                    for t in ids:
                        self.entered.setdefault((name, t), now)
                    for key in [k for k in self.entered if k[0] == name and k[1] not in ids]:
                        del self.entered[key]
                    dwell = [now - self.entered[(name, t)] for t in ids]
                    for t in ids:
                        if now - self.entered[(name, t)] > zc["dwell_alert_s"]:
                            self.alert("dwell", name, f"track {t} stayed over {zc['dwell_alert_s']} s", (name, t, "dwell"))
                    if len(ids) > zc["max_people"]:
                        self.alert("capacity", name, f"{len(ids)} people (limit {zc['max_people']})", (name, int(now // 60), "cap"))
                    zone_stats[name] = {"people": len(ids), "avg_dwell_s": round(float(np.mean(dwell)), 1) if dwell else 0.0,
                                        "max_dwell_s": round(float(max(dwell)), 1) if dwell else 0.0}
                labels = [f"{CLASSES[c]} #{t}" for c, t in zip(tracks.class_id, tracks.tracker_id)]
                img = frame.copy()
                for za in self.zone_ann.values():
                    img = za.annotate(img)
                img = self.box.annotate(img, tracks)
                img = self.label.annotate(img, tracks, labels)
                img = self.line_ann.annotate(img, self.line)
                self.frame = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                times.append(time.perf_counter() - t0)
                done.append(time.perf_counter())
                fps = (len(done) - 1) / (done[-1] - done[0]) if len(done) > 1 and done[-1] > done[0] else 0.0
                self.stats.update(fps=round(fps, 1), people=int((tracks.class_id == 0).sum()),
                                  vehicles=int(np.isin(tracks.class_id, [2, 3]).sum()), zones=zone_stats,
                                  latency_ms=round(1000 * times[-1], 1), model_ms=round(r["ms"]["model"], 1),
                                  frames=self.stats["frames"] + 1, tracks_total=len(self.seen),
                                  **{"in": self.line.in_count, "out": self.line.out_count})
                ok, frame = cap.read()
            cap.release()


app = FastAPI(title="video analytics")
cams = {cid: Camera(cid, cfg) for cid, cfg in CAMERAS.items()}


@app.on_event("startup")
def start():
    for c in cams.values():
        c.start()


@app.get("/cameras")
def cameras():
    return [c.stats for c in cams.values()]


@app.get("/alerts")
def alerts():
    return sorted((a for c in cams.values() for a in c.alerts), key=lambda a: -a["time"])[:100]


@app.get("/stream/{cam_id}.mjpg")
def stream(cam_id: str):
    cam = cams[cam_id]

    def gen():
        last = None
        while True:
            f = cam.frame
            if f is not None and f is not last:
                last = f
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
            time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    try:
        while True:
            await socket.send_json({"cameras": [c.stats for c in cams.values()], "alerts": alerts()[:10]})
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
