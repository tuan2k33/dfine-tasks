---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - d-fine
  - object-detection
  - instance-segmentation
  - oriented-bounding-box
datasets:
  - coco
base_model:
  - ustc-community/dfine-nano-coco
  - ustc-community/dfine-small-coco
  - ustc-community/dfine-medium-coco
  - ustc-community/dfine-large-coco
  - ustc-community/dfine-xlarge-coco
---

# dfine-tasks

Heads that add **instance segmentation** and **oriented boxes** to the original [D-FINE](https://github.com/Peterande/D-FINE) detectors without changing them: the detector stays the COCO release `ustc-community/dfine-<size>-coco` bit for bit, so detection is exactly D-FINE and one backbone pass serves every task. Code, training and evaluation: [github.com/tuan2k33/dfine-tasks](https://github.com/tuan2k33/dfine-tasks).

Fifteen self-contained files, `dfine-<size>-<task>.safetensors` for size n, s, m, l, x:

| Task | Contents | Output |
|---|---|---|
| `det` | D-FINE as released (`ustc-community/dfine-<size>-coco`, FP32, unchanged), keys `det.*` | boxes, scores, 80 COCO classes |
| `seg` | `det` + MaskHead, keys `det.*` and `head.*` | + one mask per query |
| `obb` | the same tensors as `seg` (oriented boxes are computed from the masks, no weights of their own) | + one oriented box per mask |

| Size | Detector | Params det / seg | Head params |
|---|---|---|---|
| n | ustc-community/dfine-nano-coco | 3.80M / 4.21M | 0.41M |
| s | ustc-community/dfine-small-coco | 10.35M / 11.93M | 1.58M |
| m | ustc-community/dfine-medium-coco | 19.64M / 21.22M | 1.58M |
| l | ustc-community/dfine-large-coco | 31.36M / 32.94M | 1.58M |
| x | ustc-community/dfine-xlarge-coco | 62.85M / 64.53M | 1.67M |

**MaskHead**: a pixel decoder over D-FINE's encoder maps (stride 8/16/32; n adds the backbone's stride-8 stage) gives E at stride 4; a 3-layer MLP turns each of the 300 decoder queries into a vector; mask = query vector · E. The design and the starting weights come from [D-FINE-seg](https://github.com/ArgoHA/D-FINE-seg) (Apache-2.0, COCO-only lineage); it was then trained one epoch on COCO train2017 on the frozen original detector.
**Oriented boxes** have no weights: the least-area rectangle of each mask (angle search on the GPU).

## Results

COCO val2017, first 500 images. Semantic = 80 things + background from the masks. OBB = rotated IoU against `cv2.minAreaRect` of the ground-truth mask, over the objects that got a matching mask.

| Size | det mAP (5000 imgs) | mask AP | AP75 | sem mIoU | pixel acc | OBB IoU | OBB IoU ≥ 0.75 |
|---|---|---|---|---|---|---|---|
| n | 42.8 | 34.8 | 35.7 | 53.3 | 87.8 | 75.9 | 55.7% |
| s | 48.4 | 39.9 | 41.0 | 55.4 | 88.2 | 76.6 | 58.4% |
| m | 52.2 | 42.1 | 43.9 | 60.7 | 89.4 | 77.0 | 58.7% |
| l | 53.9 | 42.9 | 44.2 | 61.5 | 89.7 | 77.1 | 59.7% |
| x | 55.7 | 44.4 | 46.9 | 64.1 | 90.6 | 77.6 | 60.6% |

D-FINE-seg, which fine-tunes the whole detector for masks, scores 37.4 / 41.7 / 44.1 / 45.5 / 46.6 mask AP on the same images: these heads keep 93–96% of that with the detector untouched.

## Use

```python
# git clone https://github.com/tuan2k33/dfine-tasks && cd dfine-tasks
import torch
from huggingface_hub import hf_hub_download
from obb import obb
from seg import from_file

fz, head = from_file(hf_hub_download("tuannw/dfine-tasks", "dfine-l-seg.safetensors"))   # D-FINE-l + MaskHead, PyTorch FP16
x = torch.rand(1, 3, 640, 640, device="cuda")          # RGB 0..1, image stretched to 640x640
q, logits, boxes, enc, st = fz(x)                       # D-FINE: queries [300,256], class logits [300,80], boxes cxcywh 0..1
masks = head(q, enc, st).sigmoid()                      # [1, 300, 160, 160], one mask per query (stride 4)
boxes_rot = obb(masks[0, :10])                          # [10, 5]: cx cy w h angle, on the 160x160 grid
```

`show.py` and `obb.py` in the repository turn these into pictures and oriented boxes.

## License

Apache-2.0. Built on D-FINE (Apache-2.0) and D-FINE-seg (Apache-2.0, COCO weights); trained on COCO 2017 (annotations CC BY 4.0, images under the Flickr terms). See NOTICE.
