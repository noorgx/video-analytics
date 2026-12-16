# 0002. Ship the pretrained detector; fine-tunes recorded but not deployed

Date: 2026-12-17. Status: accepted.

## Context
Two fine-tunes were tried and measured on data they never saw.

## Results
- COCO street subset (2,358 images, new 4-class head): mAP50-95 0.304 vs 0.493 pretrained on the same 590 validation images. Same domain as pretraining plus a small set: the model forgot more than it learned.
- MOT16 surveillance frames (4 sequences, frozen backbone, low learning rate): 0.989 mAP50 on frames from the training sequences, but on 3 held-out sequences MOTA 0.362 vs 0.398 and IDF1 0.458 vs 0.490. In-sequence validation leaked near-duplicate frames.

## Decision
Deploy pretrained YOLO11s with a class map (COCO person, bicycle, car, bus+truck -> 4 classes). Hold every future fine-tune to held-out sequences from other scenes, never to frames of the training sequences.
