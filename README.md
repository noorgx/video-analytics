# Real-time video analytics: detection and tracking

Showcase project. Public MOT16 sequences play the role of IP cameras, looped as RTSP streams. Counts people and vehicles live, tracks them across frames, and measures zone occupancy and dwell time, with alerts and a dashboard. Inference runs in a Rust service on the GPU.

![Dashboard](docs/screenshots/01-dashboard.png)

## Results

| What | Result |
|---|---|
| Live pipeline, 2 cameras on one GPU | cam-04 30.6 fps, cam-13 27.3 fps (source rate); model step 12-14 ms |
| Inference service (Rust, ONNX Runtime CUDA 13, YOLO11s 640) | model step **7-13 ms on GPU vs 45 ms on CPU**; end to end 19 ms per 1080p JPEG |
| Capacity, one RTX 5060 Ti | **148 frames/s** = 5 cameras at 25 fps (12 at 12 fps); p95 70 ms at 8 streams |
| Tracking on 3 held-out MOT16 sequences (ByteTrack) | **MOTA 0.406, IDF1 0.509** (pretrained detector, cutoff 0.1) |
| Tests | Rust: letterbox and decode/NMS tests, clippy clean; Python lint clean; dashboard type-checks |

### Model choice, measured

Both fine-tunes were tested on data they never saw, and both lost:

| Detector | Measured on | Score |
|---|---|---|
| Pretrained YOLO11s | COCO street subset, 590 validation images | **mAP50-95 0.493** |
| Fine-tuned on 2,358 images of the same subset (new 4-class head) | same | 0.304 |
| Pretrained YOLO11s | MOT16-04, 10, 13 (held out), with ByteTrack | **MOTA 0.398, IDF1 0.490** |
| Fine-tuned on MOT16-02, 05, 09, 11 (frozen backbone) | same | MOTA 0.362, IDF1 0.458 |

- The first fine-tune re-trained a small set from the same domain as pretraining, and the model forgot more than it learned.
- The second scored 0.989 mAP50 on validation frames from its own training sequences. Near-duplicate frames leaked across that split, and on new scenes the model is overfit, worst on the moving-camera sequence (MOTA 0.294 to 0.172).
- Shipped: the pretrained model with a class map (COCO person, bicycle, car, and bus+truck as "heavy"). Rule kept: fine-tunes are judged on other scenes only (ADR 0002).

Tracking scores use py-motmetrics against MOT16 pedestrian ground truth without the official distractor handling, so they run slightly below MOTChallenge numbers. HOTA needs TrackEval, which is not on PyPI, so it is not reported.

## What testing found

- **Ultralytics batches a Python list of paths all at once**: 590 images meant a 7.2 GB allocation and an out-of-memory error. Folder sources stream.
- **`supervision` 0.34 dropped ByteTrack** (it now lives in Roboflow's `trackers` package), and **py-motmetrics breaks on NumPy 2** (`np.asfarray`). Both handled; the IoU distance is now in the repo.
- **The prebuilt ONNX Runtime needs glibc 2.38+ and its CUDA provider needs CUDA 13**. Building on bookworm failed to link, and the CUDA 12.8 image fell back to CPU. Now it builds on Ubuntu 24.04 and runs on `nvidia/cuda:13.0.3`.
- **ONNX Runtime looks for its provider libraries in the working directory**, which was `/`.
- **4 sessions did not beat 2**: they contend for one GPU (model step 13 ms to 21-26 ms) at the same 148 frames/s.
- **RTSP over UDP dropped packets** (h264 decode errors); capture uses TCP.

## Architecture

![Containers](docs/diagrams/2-containers.png)

| | |
|---|---|
| ![Context](docs/diagrams/1-context.png) | ![Deployment](docs/diagrams/3-deployment.png) |
| ![Data flow](docs/diagrams/4-data-flow.png) | ![Sequence](docs/diagrams/5-sequence.png) |
| ![Use cases](docs/diagrams/6-use-cases.png) | ![Modules](docs/diagrams/7-modules.png) |
| ![Data model](docs/diagrams/8-data-model.png) | ![State machines](docs/diagrams/9-state-machines.png) |

Decisions in `docs/adr/`: Rust inference service, model choice, low-confidence detections for ByteTrack.

## Run it

Needs Docker with an NVIDIA GPU (it falls back to CPU without one) and uv.

```bash
python download.py                                   # COCO val2017 + annotations, MOT16 (about 3 GB)
uv sync
uv run python -m va.build_dataset && uv run python -m va.train          # COCO-subset experiment
uv run python -m va.build_mot && uv run python -m va.train_mot          # MOT16 domain experiment + held-out tracking
uv run python -m va.export                                              # models/*.onnx
# encode streams: see scripts in this README's history, or run ffmpeg on data/MOT16/train/MOT16-04/img1
docker compose up -d --build                         # MediaMTX, infer (GPU), analytics
cd web && npm ci && npx vite build && npx vite preview  # dashboard
uv run python -m va.capacity 1 4 8                   # frames/s per concurrency
```

Zones, lines, capacity and dwell limits per camera: `cameras.json`.

## Edge

The same ONNX model runs on a Jetson Orin with the TensorRT execution provider (INT8 calibration on site footage). Not measured here, because no Jetson was available.

## Limits

- MOT16 is licensed CC BY-NC-SA 3.0: research and showcase use, not commercial.
- No CVAT round trip: labels came from COCO and MOT16 ground truth.
- Not measured on a Jetson or with TensorRT; GPU preprocessing and FP16 are the next capacity steps.
- CI is committed but has not run (GitHub Actions billing).
