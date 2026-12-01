# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Goal

One D-FINE detector (COCO-only release, Apache-2.0, sizes n s m l x), several tasks. The detector stays bit-identical; each task is a small head on the tensors D-FINE already computes (decoder queries Q, encoder PAN maps F). Done: det, seg (MaskHead), obb (from masks). In progress: sem (things from MaskHead + stuff from a DenseHead on E), then depth (DenseHead). Then one engine with every head inside. Moved out of ModelTemplate `Detector/` on 2026-12-01 (history kept). Public: github.com/tuan2k33/dfine-tasks, huggingface.co/tuannw/dfine-tasks (heads as safetensors).

## Commands

Run everything from the repo root (`data/` -> ~/.dev/data, `cache/`, `weight/`, `log/`, `out/`, `hf/` are git-ignored). Venv `.venv` -> ~/.dev/venvs/dfine-tasks (inherits the shared env).

```bash
python export.py n s m l x                                   # det engines weight/dfine-<size>/model.{onnx,engine}
python eval.py weight/dfine-m/model.engine --limit 50        # det smoke test
python -c "from model import export_features; from pathlib import Path; export_features('m', Path('weight/dfine-m/feat.onnx'))"
python seg.py train m --init [--resume]                      # MaskHead, 1 epoch, weight/seg-m/{head,last}.pt
python seg.py eval m --limit 50 --obb search                 # seg + sem (things) + OBB smoke test; --limit 500 for the README numbers
python obb.py                                                # OBB self-check on synthetic rectangles
python show.py m 785 139                                     # pictures
python sem_prep.py val train                                 # COCO-panoptic -> ~/.dev/cache/ModelTemplate/panoptic-sem320_<split>.zip
python dense.py train sem m / eval sem m                     # DenseHead (in progress)
python hub.py pack && python hub.py push tuannw/dfine-tasks  # 15 det/seg/obb files (needs HF_TOKEN; ask before pushing)
```

## Rules

- Never change the detector weights: every new task is a head on Q / F / E. E (the MaskHead's pixel decoder output) is frozen and shared by sem and depth.
- Only COCO-only D-FINE checkpoints (`ustc-community/dfine-*-coco`), never `obj2coco` (Objects365 is academic-only).
- Report on the first 500 val images (seg/obb/sem) or all 5000 (det); the 200-image val used during training reads 2-3 points higher.
- GPU is 4 GB and RAM 7 GB: one GPU job at a time; the COCO train annotation index alone takes ~3 GB of RAM.
- Background chains: wait on PIDs (`kill -0`), never on `ps | grep` of a name that appears in the chain's own command line (deadlocks).

## Lessons

- Training-free masks from D-FINE (cross-attention prototypes, sampling points, encoder class map, backbone features) never beat filled boxes: the encoder features carry wide context, D-FINE never learned boundaries.
- D-FINE-seg fine-tunes the detector (encoder 13-23% away, a linear map explains ~40%), so its models cannot share the original detector; its head on the original detector without training gets ~20 mask AP, 1 epoch of head training ~42 (m).
- The HF PyTorch D-FINE is bound by Python kernel launches (~235 ms per batch of 8 for n and l alike): train heads on the TensorRT feature engine (`model.export_features`, `seg.FrozenTRT`), same results (24.16 vs 24.10 mask AP).
- Mask AP plateaus within one epoch (n flat from step 6000); a stride-4 backbone branch gave +0.05.
- OBB: moments give no angle for square shapes; the least-area angle search (`obb.py`, mode `search`) is the default.
- Python 3.14 starts process pools with forkserver: pass data to workers explicitly.
- Write derived data to ~/.dev/cache/ModelTemplate (data/ only gets downloads; the guard blocks deleting there).
