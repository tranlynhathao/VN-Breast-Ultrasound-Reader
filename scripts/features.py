"""python features.py IMAGES_ROOT AUDIT_DIR OUT.npz: frozen DINOv2-small features of every image that may be looked at now.

The outside test set and the inner test part are not read: this is the cheap mark that a trained model has to beat.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel

MODEL, REVISION, SIDE = "facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056", 392


def picture(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        im = ImageOps.pad(im.convert("L"), (SIDE, SIDE), Image.Resampling.BICUBIC, color=0)
    x = torch.from_numpy(np.array(im, dtype=np.float32) / 255)[None].repeat(3, 1, 1)
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]


@torch.inference_mode()
def main(root: Path, audit: Path, out: Path) -> None:
    where = {r["id"]: r["image"] for r in csv.DictReader(open(audit / "manifest.csv", newline=""))}
    rows = [r for r in csv.DictReader(open(audit / "split.csv", newline="")) if r["part"] in ("train", "valid")]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, got, start = AutoModel.from_pretrained(MODEL, revision=REVISION).to(device).eval(), [], time.time()
    for at in range(0, len(rows), 16):
        x = torch.stack([picture(root / where[r["id"]]) for r in rows[at : at + 16]]).to(device)
        h = model(x).last_hidden_state
        got.append(torch.cat([h[:, 0], h[:, 1:].mean(1), h[:, 1:].amax(1)], 1).float().cpu().numpy())
    np.savez(out, x=np.concatenate(got), **{k: np.array([r[k] for r in rows]) for k in ("id", "source", "label", "group", "part")})
    print(len(rows), "images", got[0].shape[1], "numbers each", round(time.time() - start), "s on", device)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
