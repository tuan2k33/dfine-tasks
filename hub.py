"""Hugging Face package, 15 self-contained files: dfine-<size>-{det,seg,obb}.safetensors for n s m l x, plus the model card, LICENSE and NOTICE.
  det: D-FINE as released (ustc-community/dfine-<size>-coco, FP32, keys det.*)
  seg: det + MaskHead (keys det.* and head.*)
  obb: the same tensors as seg (oriented boxes are computed from the masks, no weights of their own); the metadata says which task it serves
    python hub.py pack                      -> hf/
    python hub.py push tuannw/dfine-tasks   (public; token from the HF_TOKEN environment variable)"""
import json, os, shutil, sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from model import SIZES

OUT = Path("hf")


def pack():
    from transformers import DFineForObjectDetection
    OUT.mkdir(exist_ok=True)
    for s in SIZES:
        sd, seen, det = DFineForObjectDetection.from_pretrained(SIZES[s]).state_dict(), set(), {}
        for k in sorted(sd, key=lambda k: not k.startswith("model.")):  # tied heads (class_embed / bbox_embed) are stored once, under model.decoder
            if sd[k].data_ptr() not in seen:
                seen.add(sd[k].data_ptr()); det[f"det.{k}"] = sd[k].contiguous()
        head = {f"head.{k}": v.contiguous() for k, v in torch.load(f"weight/seg-{s}/head.pt", map_location="cpu").items()}
        base = dict(detector=SIZES[s], size=s, det="D-FINE as released, unchanged (transformers DFineForObjectDetection state_dict)",
                    head="MaskHead: D-FINE-seg MaskDecoder + 3-layer MLP trained on the frozen detector (seg.Head state_dict)")
        for task, sd in (("det", det), ("seg", {**det, **head}), ("obb", {**det, **head})):
            save_file(sd, OUT / f"dfine-{s}-{task}.safetensors", metadata={**base, "task": task, "obb": "least-area rectangle of each mask (obb.py)"} if task == "obb" else {**base, "task": task})
            print(OUT / f"dfine-{s}-{task}.safetensors", f"{sum(v.numel() for v in sd.values()) / 1e6:.2f}M params")
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(f, OUT / f)
    shutil.copy("MODEL_CARD.md", OUT / "README.md")


def push(repo):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, private=False, exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=repo, commit_message="D-FINE tasks: seg / OBB heads for n s m l x")
    print(f"https://huggingface.co/{repo}")


if __name__ == "__main__":
    pack() if sys.argv[1] == "pack" else push(sys.argv[2])
