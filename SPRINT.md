# SPRINT (2026-12-01)

## Doing: publish

Repo created 2026-12-01 from ModelTemplate `Detector/` (history kept); weights, caches and logs moved over; det / seg / obb smoke-tested here. HF package ready in `hf/` (5 MaskHead safetensors, model card, LICENSE, NOTICE): waits for the user's go to push (`python hub.py push tuannw/dfine-tasks`) and for `/push` (GitHub tuan2k33/dfine-tasks, public, Apache-2.0).

## Next
- sem: DenseHead (133 COCO-panoptic classes) on the frozen E of each size; sem = things from MaskHead + stuff from DenseHead; labels ready in ~/.dev/cache/ModelTemplate/panoptic-sem320_{train,val}.zip (`sem_prep.py`). Report mIoU 133 / things / stuff and pixel accuracy for dense-only, masks-only and fused.
- depth: second output of the same DenseHead; labels to decide (relative depth from Depth Anything V2 Small, Apache-2.0; metric needs a licence check).
- One engine per size with det + masks (top 100, 160x160) + OBB (+ sem / depth) inside; re-score OBB from 160x160 masks; measure ms.
- New classes later: train only `class_embed` (all decoder layers) + `enc_score_head` as 80+K rows, rest frozen, so every head keeps working.
- `weight/dfine-m/feat.engine` still has the stage-1 output of the dropped stride-4 test (harmless; rebuild to drop it).

## Stuck
- Nothing.
