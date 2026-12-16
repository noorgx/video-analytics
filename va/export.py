"""Export detectors to ONNX (opset 17, static 640x640) for the Rust service."""

import shutil
from pathlib import Path

from ultralytics import YOLO

OUT = Path("models")
OUT.mkdir(exist_ok=True)
for name, weights in [("yolo11s-coco", "yolo11s.pt"), ("street-mot", "runs/mot-domain/weights/best.pt")]:
    path = YOLO(weights).export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
    shutil.copy(path, OUT / f"{name}.onnx")
    print(name, (OUT / f"{name}.onnx").stat().st_size // 1_000_000, "MB")
