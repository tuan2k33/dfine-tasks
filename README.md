# dfine-tasks

One [D-FINE](https://github.com/Peterande/D-FINE) detector, several tasks. The detector is the original COCO release (Apache-2.0), **left bit-identical**; every other task is a small head that learns an operation on the tensors D-FINE already computes (its query vectors and encoder feature maps), so all tasks share one backbone pass. Five sizes: n, s, m, l, x.

| Task | Head | Trained on | Status |
|---|---|---|---|
| **det** | none (D-FINE as released) | — | done |
| **seg** (instance masks) | MaskHead: pixel decoder over the encoder maps → E (stride 4), 3-layer MLP on each query, mask = query · E | COCO instances | done |
| **obb** (oriented boxes) | none: least-area rectangle of each mask, angle search on the GPU | — | done |
| sem (80 things + 53 stuff) | things from the masks, stuff from a DenseHead on E | COCO-panoptic | in progress |
| depth | DenseHead on E | to decide | planned |

Weights: [huggingface.co/tuannw/dfine-tasks](https://huggingface.co/tuannw/dfine-tasks), 15 self-contained files `dfine-<size>-{det,seg,obb}.safetensors` (det = D-FINE as released by [ustc-community](https://huggingface.co/ustc-community), unchanged; seg / obb add the MaskHead); load one with `seg.from_file(path)`.

## Results

COCO val2017, RTX 3050 Ti Laptop (4 GB), TensorRT 11.5 / PyTorch FP16.

**det** (all 5000 images; GPU time per 640×640 image, one FP16 TensorRT engine with resize and post-processing inside):

| Size | Params | mAP50-95 | mAP50 | mAP75 | Time | Paper mAP |
|---|---|---|---|---|---|---|
| n | 3.8M | 42.79 | 60.23 | 45.44 | 2.5 ms | 42.8 |
| s | 10M | 48.42 | 65.41 | 52.52 | 4.9 ms | 48.5 |
| m | 19M | 52.23 | 69.82 | 56.52 | 7.6 ms | 52.3 |
| l | 31M | 53.92 | 71.65 | 58.33 | 9.1 ms | 54.0 |
| x | 62M | 55.69 | 73.76 | 60.12 | 14.6 ms | 55.8 |

**seg / obb** (first 500 val images). Semantic = each pixel takes the class of the query with the largest score × mask probability (80 things + background). OBB = rotated IoU against `cv2.minAreaRect` of the ground-truth mask (COCO has no oriented labels), over the objects that got a matching mask (same class, score ≥ 0.3, mask IoU ≥ 0.5).

| Size | Head params | mask AP | AP75 | sem mIoU | pixel acc | OBB matched | OBB IoU | OBB IoU ≥ 0.75 |
|---|---|---|---|---|---|---|---|---|
| n | 0.41M | 34.8 | 35.7 | 53.3 | 87.8 | 64.6% | 75.9 | 55.7% |
| s | 1.58M | 39.9 | 41.0 | 55.4 | 88.2 | 73.2% | 76.6 | 58.4% |
| m | 1.58M | 42.1 | 43.9 | 60.7 | 89.4 | 74.2% | 77.0 | 58.7% |
| l | 1.58M | 42.9 | 44.2 | 61.5 | 89.7 | 77.2% | 77.1 | 59.7% |
| x | 1.67M | 44.4 | 46.9 | 64.1 | 90.6 | 78.0% | 77.6 | 60.6% |

Against [D-FINE-seg](https://github.com/ArgoHA/D-FINE-seg), which fine-tunes the whole detector for masks (same 500 images, same scoring): its mask AP is 37.4 / 41.7 / 44.1 / 45.5 / 46.6, so the frozen detector keeps **93–96%** of it while det stays exactly D-FINE; our semantic pixel accuracy is higher at every size (87.3 / 87.3 / 88.8 / 88.5 / 89.6 there).

## How the heads were made

- **Training-free first.** D-FINE's cross-attention has no value projection, so a query's attention output is a mean of encoder vectors; prototypes, the decoder's sampling points (they do land on the object), the encoder's class map and backbone features were all tried as masks with nothing trained. None beat filled boxes (best 19 vs 21 mask AP): D-FINE never learned pixel boundaries, its encoder features carry wide context.
- **D-FINE-seg checked.** Its released seg models fine-tune the detector (encoder weights ~13–23% away from D-FINE, a linear map explains only ~40% of the change), so they cannot share the original detector. Their seg checkpoints start from the COCO-only detector, not the Objects365 one (backbone 1.6–4.8% away from `dfine_*_coco`, 13–53% from `dfine_*_obj2coco`).
- **MaskHead.** Their head design (pixel decoder over the PAN maps, MLP per query, dot product) initialised from their weights, then trained 1 epoch on COCO train2017 on the frozen original detector: queries whose box overlaps a COCO instance (IoU ≥ 0.5) learn its mask, BCE + Dice inside the box. D-FINE runs as a TensorRT feature engine during training (the PyTorch model is bound by Python kernel launches).
- **Dropped:** more epochs (mask AP flat at the end of the epoch), a stride-4 backbone branch in the pixel decoder (+0.05 mask AP), moment-only OBB (no angle for square shapes; IoU 67.8 vs 77.0 with the angle search).

## Usage

Needs an NVIDIA GPU, PyTorch with CUDA, TensorRT 11 (Python package and `trtexec`), `transformers`, `onnx`, `cuda-python`, `torchvision`, `pycocotools`, `opencv-python`, `safetensors`. COCO 2017 in `data/coco/` (`val2017.zip`, `train2017.zip`, `annotations_trainval2017.zip`, from cocodataset.org). Run from the repo root.

```bash
python export.py n s m l x                                   # det engines -> weight/dfine-<size>/model.{onnx,engine}
python predict.py weight/dfine-l/model.engine image.jpg --out result.jpg
python eval.py weight/dfine-l/model.engine [--limit 500]     # det mAP

python -c "from model import export_features; from pathlib import Path; export_features('l', Path('weight/dfine-l/feat.onnx'))"   # frozen D-FINE for the heads
python seg.py train l --init                                 # MaskHead, 1 epoch of COCO train -> weight/seg-l/head.pt (--resume continues)
python seg.py eval l --limit 500 --obb search                # mask AP, semantic mIoU / pixel acc, OBB
python show.py l 785 139                                     # det | seg | obb pictures -> out/show-l/
```

`--init` needs D-FINE-seg's `dfine_seg_<size>_coco.pt` in `cache/dfine-seg/` (huggingface.co/ArgoSA/D-FINE-seg). `seg.py eval --mode theirs` scores D-FINE-seg's own model, `--mode box` filled boxes.

Code: `model.py` (det export with pre- / post-processing, feature engine, TensorRT runners), `seg.py` (MaskHead, training, scoring), `obb.py` (oriented boxes from masks, self-check: `python obb.py`), `dense.py` + `sem_prep.py` (DenseHead and COCO-panoptic labels, in progress), `show.py`, `hub.py` (Hugging Face package).

## Outputs

| Task | Output |
|---|---|
| det | `[300, 6]`: x1 y1 x2 y2 (image pixels), score, class (0–79); top 300 over query × class |
| seg | mask logits `[300, 160, 160]` per query (stride 4 of the 640×640 stretched image); resize to H×W, sigmoid, threshold 0.5, cut by the box; take the query of a det row as `index // 80` |
| obb | `[K, 5]`: cx cy w h (image pixels), angle (radians, of the w side from the x axis), from the K kept masks |

## Limits

- Engines are specific to the GPU and TensorRT version that built them. Batch 1 for det, sides 8 to 2048.
- Images are stretched to 640×640 (D-FINE's training resize): very wide or tall images lose detail on the long side.
- seg / obb run in PyTorch on top of the feature engine; one engine with all heads inside is still to do.
- OBB is scored against `minAreaRect` of COCO masks, not against oriented labels.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). D-FINE and D-FINE-seg are Apache-2.0; COCO annotations are CC BY 4.0. Until 2026-12-01 this code was the `Detector/` folder of [ModelTemplate](https://github.com/tuan2k33/ModelTemplate) (AGPL-3.0).

## AI Disclosure

Written with Claude Code (Anthropic) under the author's direction: the author chooses what to build and which approaches to keep or drop, and reviews the results. The measurements come from runs on the author's machine.
