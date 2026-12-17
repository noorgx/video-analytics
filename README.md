# Real-time video analytics: detection and tracking

Showcase project. Public MOT16 sequences play the role of IP cameras, looped as RTSP streams. Counts people and vehicles live, tracks them across frames, and measures zone occupancy and dwell time, with alerts and a dashboard. Inference runs in a Rust service on the GPU.

- **infer (Rust, ONNX Runtime CUDA):** YOLO11s at 640, letterbox, decode and NMS in Rust.
- **analytics (Python):** RTSP capture, ByteTrack, zones, line counting, dwell, alerts, MJPEG and JSON feeds.
- **MediaMTX:** publishes two MOT16 sequences as looping RTSP cameras.
- **web (React + Vite):** live dashboard per camera, with an alerts panel.

![Live dashboard](docs/screenshots/01-dashboard.png)

## Results

| What | Result |
|---|---|
| Live pipeline, 2 cameras on one GPU | cam-04 29.7 fps, cam-13 25.0 fps (the source rates, counted over 30 s); model step 6 to 10 ms |
| Inference service (Rust, ONNX Runtime CUDA 13, YOLO11s 640) | model step **5.8 to 9.3 ms on GPU vs 45 ms on CPU**; end to end 21.7 ms per 1080p JPEG at one client |
| Capacity, one RTX 5060 Ti | **193 to 195 frames/s** = 7 cameras at 25 fps; p95 53 to 55 ms at 8 clients; 16 clients add latency, not throughput |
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
- **4 sessions did not beat 2**: they contend for one GPU (model step 13 ms to 21-26 ms) at the same throughput.
- **Inference ran on the wrong GPU.** The compose file pinned `device_ids: ["1"]`, which Docker Desktop ignores, and CUDA's default device order sent the work to the RTX 4060 (67 to 82% busy) while the RTX 5060 Ti idled at 8%. Capacity was 127 to 131 frames/s. The service now sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=${INFER_GPU:-0}` (nvidia-smi numbering): 193 to 195 frames/s on the intended card.
- **The benchmark timed CUDA warm-up.** Its first row read 0.3 frames/s with a 31.9 s p95 after a restart; it now sends 20 warm-up requests before timing.
- **The dashboard's fps was processing speed, not camera rate.** It was 1 / per-frame processing time, so on the faster GPU a 25 fps camera showed 36 fps. It now counts processed frames against wall-clock time over about 5 s (1 s windows read 33 fps on a 30 fps camera, because RTSP frames arrive in bursts).
- **The stream recipe was missing**: the run steps pointed at "this README's history". `scripts/encode_streams.sh` now rebuilds both streams; its output matches the shipped files frame for frame (1,050 at 30 fps, 750 at 25 fps).
- **RTSP over UDP dropped packets** (h264 decode errors); capture uses TCP.

## How it works

- MediaMTX loops each sequence as an RTSP camera; analytics reads it over TCP.
- Each frame goes to `infer` as a JPEG and comes back as detections; ByteTrack assigns ids, keeping low-confidence detections for its second association pass (ADR 0003).
- Zones (polygons), a counting line, capacity and dwell limits per camera come from `cameras.json`; alerts fire on dwell over the limit or a zone over capacity.

## Screenshots

<!-- gallery:screenshots:start -->
5 screenshots from local runs (showcase, not client data).

<table>
<tr><td width="50%" valign="top"><a href="docs/screenshots/01-dashboard.png"><img src="docs/screenshots/01-dashboard.png" alt="Live dashboard: two MOT16 sequences as RTSP cameras at their source rates (29.4 and 25.1 fps), model 6 ms per frame, counts, line crossings, zone dwell and a long-dwell alert"></a><br><sub>Live dashboard: two MOT16 sequences as RTSP cameras at their source rates (29.4 and 25.1 fps), model 6 ms per frame, counts, line crossings, zone dwell and a long-dwell alert</sub></td><td width="50%" valign="top"><a href="docs/screenshots/02-cam04-annotated.png"><img src="docs/screenshots/02-cam04-annotated.png" alt="cam-04 at full resolution: people, a car and bicycles tracked with ids, two zones and the counting line (in 10, out 15)"></a><br><sub>cam-04 at full resolution: people, a car and bicycles tracked with ids, two zones and the counting line (in 10, out 15)</sub></td></tr>
<tr><td width="50%" valign="top"><a href="docs/screenshots/03-cam13-annotated.png"><img src="docs/screenshots/03-cam13-annotated.png" alt="cam-13, a moving camera: tracks, the crossing zone and the line count; the man at the right edge is a missed detection, in line with the 0.457 recall"></a><br><sub>cam-13, a moving camera: tracks, the crossing zone and the line count; the man at the right edge is a missed detection, in line with the 0.457 recall</sub></td><td width="50%" valign="top"><a href="docs/screenshots/04-capacity.png"><img src="docs/screenshots/04-capacity.png" alt="Capacity on one RTX 5060 Ti: 195 frames/s at 8 clients (7 cameras at 25 fps); 16 clients only add latency"></a><br><sub>Capacity on one RTX 5060 Ti: 195 frames/s at 8 clients (7 cameras at 25 fps); 16 clients only add latency</sub></td></tr>
<tr><td width="50%" valign="top"><a href="docs/screenshots/05-tracking-eval.png"><img src="docs/screenshots/05-tracking-eval.png" alt="Held-out tracking, pretrained vs fine-tuned detector: MOTA 0.398 vs 0.362, IDF1 0.490 vs 0.458, so the pretrained model ships"></a><br><sub>Held-out tracking, pretrained vs fine-tuned detector: MOTA 0.398 vs 0.362, IDF1 0.490 vs 0.458, so the pretrained model ships</sub></td></tr>
</table>
<!-- gallery:screenshots:end -->

## Architecture

<!-- gallery:architecture:start -->
Nine draw.io diagrams; source in `docs/diagrams/architecture.drawio`. Click for full size.

<table>
<tr><td width="33%" valign="top"><a href="docs/diagrams/1-context.png"><img src="docs/diagrams/1-context.png" alt="1. System context"></a><br><sub>1. System context</sub></td><td width="33%" valign="top"><a href="docs/diagrams/2-containers.png"><img src="docs/diagrams/2-containers.png" alt="2. Containers"></a><br><sub>2. Containers</sub></td><td width="33%" valign="top"><a href="docs/diagrams/3-deployment.png"><img src="docs/diagrams/3-deployment.png" alt="3. Deployment"></a><br><sub>3. Deployment</sub></td></tr>
<tr><td width="33%" valign="top"><a href="docs/diagrams/4-data-flow.png"><img src="docs/diagrams/4-data-flow.png" alt="4. Data flow"></a><br><sub>4. Data flow</sub></td><td width="33%" valign="top"><a href="docs/diagrams/5-sequence.png"><img src="docs/diagrams/5-sequence.png" alt="5. Sequence"></a><br><sub>5. Sequence</sub></td><td width="33%" valign="top"><a href="docs/diagrams/6-use-cases.png"><img src="docs/diagrams/6-use-cases.png" alt="6. Use cases"></a><br><sub>6. Use cases</sub></td></tr>
<tr><td width="33%" valign="top"><a href="docs/diagrams/7-modules.png"><img src="docs/diagrams/7-modules.png" alt="7. Modules"></a><br><sub>7. Modules</sub></td><td width="33%" valign="top"><a href="docs/diagrams/8-data-model.png"><img src="docs/diagrams/8-data-model.png" alt="8. Data model"></a><br><sub>8. Data model</sub></td><td width="33%" valign="top"><a href="docs/diagrams/9-state-machines.png"><img src="docs/diagrams/9-state-machines.png" alt="9. State machines"></a><br><sub>9. State machines</sub></td></tr>
</table>
<!-- gallery:architecture:end -->

## Run it

Needs Docker with an NVIDIA GPU (it falls back to CPU without one) and uv.

```bash
python download.py                                   # COCO val2017 + annotations, MOT16 (about 3 GB)
uv sync
uv run python -m va.build_dataset && uv run python -m va.train          # COCO-subset experiment
uv run python -m va.build_mot && uv run python -m va.train_mot          # MOT16 domain experiment + held-out tracking
uv run python -m va.export                                              # models/*.onnx
bash scripts/encode_streams.sh                       # MOT16-04 and MOT16-13 to H.264 streams for MediaMTX
INFER_GPU=0 docker compose up -d --build             # MediaMTX, infer (GPU by nvidia-smi index or UUID), analytics
cd web && npm ci && npx vite build && npx vite preview  # dashboard
uv run python -m va.capacity 1 4 8                   # frames/s per concurrency
```

Zones, lines, capacity and dwell limits per camera: `cameras.json`.

## Cloud version

No cloud IaC in this repo: it targets a GPU host or an edge box. The ONNX model can target a Jetson Orin through ONNX Runtime's TensorRT execution provider (INT8 calibrated on site footage); not tested, because no Jetson was available.

## Decisions

<!-- gallery:decisions:start -->
- [0001. Inference in a Rust service (ONNX Runtime), tracking in Python](docs/adr/0001-rust-inference-service.md)
- [0002. Ship the pretrained detector; fine-tunes recorded but not deployed](docs/adr/0002-model-choice.md)
- [0003. Feed ByteTrack low-confidence detections](docs/adr/0003-bytetrack-low-confidence.md)
<!-- gallery:decisions:end -->

## Limits

- MOT16 is licensed CC BY-NC-SA 3.0: research and showcase use, not commercial.
- No CVAT round trip: labels came from COCO and MOT16 ground truth.
- Not measured on a Jetson or with TensorRT; GPU preprocessing and FP16 are the next capacity steps.
- CI is committed but has not run (GitHub Actions billing).
