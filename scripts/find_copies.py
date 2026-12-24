"""Find copies of the same recording inside and between the datasets.

    python find_copies.py IMAGES_ROOT CLINICAL.xlsx OUT_DIR

Two images are compared on their fine structure (64 x 64, low frequencies removed), as they are and mirrored, so that two
different lesions with the same layout do not count. Writes manifest.csv and pairs.csv (every pair above 0.25).
"""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bus.manifest import FIELDS, everything  # noqa: E402


def fine(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    with Image.open(path) as im:
        size = im.size
        x = np.asarray(im.convert("L").resize((64, 64), Image.Resampling.BOX), dtype=np.float32)
    x = x - gaussian_filter(x, 3)
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6), size


def main(root: Path, table: Path, out: Path) -> None:
    rows = everything(root, table)
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda r: fine(root / r["image"]), rows))
    x = np.stack([g[0] for g in got])
    flat, mirrored = x.reshape(len(x), -1), x[:, :, ::-1].reshape(len(x), -1)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, (*FIELDS, "width", "height"))
        w.writeheader()
        w.writerows({**r, "width": g[1][0], "height": g[1][1]} for r, g in zip(rows, got))
    pairs = []
    for kind, other in (("same", flat), ("mirrored", mirrored)):
        s = np.triu(flat @ other.T, 1)
        pairs += [(float(s[i, j]), kind, rows[i], rows[j]) for i, j in zip(*np.where(s > 0.25))]
    pairs.sort(key=lambda p: -p[0])
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("likeness", "kind", "a", "b", "label_a", "label_b", "same_patient"))
        w.writerows((round(s, 4), k, a["id"], b["id"], a["label"], b["label"], int(bool(a["patient"]) and a["patient"] == b["patient"])) for s, k, a, b in pairs)
    print({s: (sum(r["source"] == s for r in rows), {k: sum(r["source"] == s and r["label"] == k for r in rows) for k in ("benign", "malignant", "normal")}, len({r["patient"] for r in rows if r["source"] == s})) for s in ("bra", "busi", "uclm", "breast")})
    for low in (0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25):
        some = [p for p in pairs if p[0] >= low]
        n = {}
        for _, _, a, b in some:
            k = f"{a['source']}-{b['source']}"
            n[k] = n.get(k, 0) + 1
        print(f">= {low}: {len(some)} pairs, {sum(p[2]['label'] != p[3]['label'] for p in some)} with two labels, mirrored {sum(p[1] == 'mirrored' for p in some)}", n)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
