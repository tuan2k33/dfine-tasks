"""Hugging Face package of the heads: hf/ with dfine-<size>-seg.safetensors (MaskHead: mask_decoder + mask_head, used by seg and OBB), the model card,
LICENSE and NOTICE. The detector itself is not copied: it is D-FINE as released (ustc-community/dfine-<size>-coco), loaded from there.
    python hub.py pack                      -> hf/
    python hub.py push tuannw/dfine-tasks   (public; token from the HF_TOKEN environment variable)"""
import json, os, shutil, sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from model import SIZES

OUT = Path("hf")


def pack():
    OUT.mkdir(exist_ok=True)
    for s in SIZES:
        sd = torch.load(f"weight/seg-{s}/head.pt", map_location="cpu")
        meta = dict(detector=SIZES[s], task="seg+obb", head="D-FINE-seg MaskDecoder + 3-layer MLP on the frozen detector", format="state_dict of seg.Head")
        save_file({k: v.contiguous() for k, v in sd.items()}, OUT / f"dfine-{s}-seg.safetensors", metadata={k: str(v) for k, v in meta.items()})
        print(OUT / f"dfine-{s}-seg.safetensors", sum(v.numel() for v in sd.values()), "params")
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
