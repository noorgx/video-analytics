# 0001. Inference in a Rust service (ONNX Runtime), tracking in Python

Date: 2026-12-17. Status: accepted.

## Decision
The detector runs in a Rust service (axum + ort 2.0, CUDA execution provider, pool of sessions) behind `POST /detect`. Tracking, zones and alerts stay in Python, where ByteTrack and the geometry helpers live.

## Why
- One GPU process serves every camera; analytics workers scale on CPU independently.
- The same ONNX file runs on a GPU host, a CPU box (automatic CPU fallback) or a Jetson (TensorRT provider).
- Measured: CUDA model step 7-13 ms vs 45 ms on CPU for YOLO11s at 640.

## Consequences
- The prebuilt ONNX Runtime needs glibc 2.38+ and its CUDA provider CUDA 13: build on Ubuntu 24.04, run on nvidia/cuda 13.0.3.
- Preprocessing (decode + letterbox of 1080p JPEG, about 11 ms on CPU) is now the largest share; GPU preprocessing is the next step.
