"""python -m train.data IMAGES_ROOT AUDIT_DIR OUT.npz: the only door to the images.

Rows of the test and outside parts are dropped before any file is opened, so the cache that goes to a GPU cannot hold them.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bus.picture import ROOMY, SIDE, lesion, square  # noqa: E402
from bus.split import folds  # noqa: E402

OPEN = ("train", "valid")
SOURCES = ("bra", "busi", "uclm")
SPLITS = tuple(f"cv{k}" for k in range(5)) + tuple(f"lo-{s}" for s in SOURCES) + ("final",)


def table(audit: Path) -> list[dict]:
    """Open rows with their fold: the same folds as scripts/linear.py."""
    where = {r["id"]: r for r in csv.DictReader(open(audit / "manifest.csv", newline=""))}
    rows = [r for r in csv.DictReader(open(audit / "split.csv", newline="")) if r["part"] in OPEN]
    fold = folds(rows)
    return [{**r, "fold": fold[r["id"]], "image": where[r["id"]]["image"], "masks": where[r["id"]]["masks"]} for r in rows]


def choose(data: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Indices to learn from and to score, for one named split."""
    everything = np.arange(len(data["id"]))
    if split == "final":
        return everything, everything[:0]
    if split.startswith("cv"):
        out = data["fold"] == int(split[2:])
    else:
        out = data["source"] == split.removeprefix("lo-")
    assert out.any() and not set(data["group"][out]) & set(data["group"][~out]), split
    return everything[~out], everything[out]


def build(root: Path, audit: Path, out: Path) -> None:
    rows = table(audit)
    small, large, small_mask, large_mask = [], [], [], []
    for r in rows:
        with Image.open(root / r["image"]) as im:
            mask = lesion([root / m for m in r["masks"].split(";") if m], im.size)
            small.append(square(im, SIDE))
            large.append(square(im, ROOMY))
        small_mask.append(square(mask, SIDE) > 127)
        large_mask.append(square(mask, ROOMY) > 127)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, small=np.stack(small), large=np.stack(large), small_mask=np.stack(small_mask), large_mask=np.stack(large_mask),
        **{k: np.array([r[k] for r in rows]) for k in ("id", "source", "label", "group", "part", "fold")},
    )
    print(len(rows), "images", round(out.stat().st_size / 1e6), "MB", out)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:4]))
