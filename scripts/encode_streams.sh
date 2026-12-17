#!/usr/bin/env bash
# Encodes two MOT16 sequences into H.264 files that MediaMTX loops and publishes as RTSP cameras
# (mediamtx.yml). Needs data/MOT16 from download.py. Output: streams/cam-04.mp4, streams/cam-13.mp4.
# A keyframe every second and no B-frames, so an RTSP reader can join mid-stream without waiting.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-$PWD/streams}
mkdir -p "$OUT"
enc() { # sequence fps output
  local seq=$1 fps=$2 out=$3
  MSYS_NO_PATHCONV=1 docker run --rm \
    -v "$(cygpath -m "$PWD/data/MOT16/train/$seq/img1" 2>/dev/null || echo "$PWD/data/MOT16/train/$seq/img1"):/in:ro" \
    -v "$(cygpath -m "$OUT" 2>/dev/null || echo "$OUT"):/out" \
    --entrypoint ffmpeg bluenviron/mediamtx:latest-ffmpeg \
    -v error -y -framerate "$fps" -i /in/%06d.jpg \
    -c:v libx264 -profile:v high -preset veryfast -crf 23 -g "$fps" -bf 0 "/out/$out"
}
enc MOT16-04 30 cam-04.mp4
enc MOT16-13 25 cam-13.mp4
echo "encoded into $OUT"
