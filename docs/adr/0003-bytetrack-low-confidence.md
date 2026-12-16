# 0003. Feed ByteTrack low-confidence detections

Date: 2026-12-17. Status: accepted.

## Decision
Detections down to 0.1 confidence go to the tracker (trackers.ByteTrackTracker); ByteTrack's second association pass uses the weak boxes to keep tracks through occlusion.

## Evidence (3 held-out MOT16 sequences)
Cutoff 0.25: MOTA 0.398, IDF1 0.490, recall 0.457. Cutoff 0.1: MOTA 0.406, IDF1 0.509, recall 0.489.
