"""Is this a breast ultrasound at all? Distance of frozen ImageNet features from those of the breast images.

python -m train.gate CACHE.npz NEGATIVES_DIR web/models audit/gate.json

Nothing is trained on lesions. An image is cut to its lit region (bus.picture.trim) and its gray levels standardised.
The reference is a principal subspace of the features of the open (train + valid) images; an image scores by how far it
lies inside it and how much of it falls outside. The threshold is the 99.9th percentile of images that the reference did
not see (grouped folds).

The gate may only block if it meets both targets, fixed beforehand: at most 10% of a hospital that is not in the
reference wrongly flagged, and at least 90% of fetal ultrasound flagged. Otherwise the page warns and reads anyway.
The preprocessing, the layer, the detector, the percentile and the number of components were picked from several dozen
combinations by looking at these figures (three hospitals, and one half of each kind of negative), so the hospital
figures are optimistic. Negative shares are reported on the other half.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from bus.picture import FLAT, SIDE, square, trim
from train.export import export
from train.model import MEAN, STD, encoder

PARTS, PERCENTILE = 128, 99.9
MOST_WRONG, LEAST_FETAL = 0.10, 0.90


def fit(f: np.ndarray) -> dict:
    centre = f.mean(0)
    _, s, vt = np.linalg.svd(f - centre, full_matrices=False)
    ref = {"centre": centre, "axes": vt[:PARTS], "spread": s[:PARTS] / np.sqrt(len(f) - 1)}
    inside, outside = halves(f, ref)
    return ref | {"inside": float(np.median(inside)), "outside": float(np.median(outside))}


def halves(f: np.ndarray, ref: dict) -> tuple[np.ndarray, np.ndarray]:
    d = f - ref["centre"]
    z = d @ ref["axes"].T
    return np.sqrt(((z / ref["spread"]) ** 2).mean(1)), np.linalg.norm(d - z @ ref["axes"], axis=1)


def distance(f: np.ndarray, ref: dict) -> np.ndarray:
    inside, outside = halves(f, ref)
    return (inside / ref["inside"] + outside / ref["outside"]) / 2


class Gate(nn.Module):
    def __init__(self, net: nn.Module, ref: dict | None = None):
        super().__init__()
        self.net = net
        for k, v in (ref or {}).items():
            self.register_buffer(k, torch.tensor(v, dtype=torch.float32))

    def features(self, x):
        """x is the trimmed image. Gray levels above black are brought to one mean and spread first."""
        lit = (x > 0.02).float()
        n = lit.sum((1, 2, 3), keepdim=True).clamp(min=1)
        mean = (x * lit).sum((1, 2, 3), keepdim=True) / n
        sd = (((x - mean) ** 2 * lit).sum((1, 2, 3), keepdim=True) / n).sqrt()
        x = (((x - mean) / (sd + 0.02) * 0.2 + 0.4) * lit).clamp(0, 1)
        return self.net(((x - MEAN) / STD).expand(-1, 3, -1, -1)).last_hidden_state.mean((2, 3))

    def forward(self, x):
        d = self.features(x) - self.centre
        z = d @ self.axes.T
        rest = d - z @ self.axes
        return (((z / self.spread) ** 2).mean(1).sqrt() / self.inside + rest.pow(2).sum(1).sqrt() / self.outside) / 2


@torch.inference_mode()
def features(gate: Gate, pictures: list[np.ndarray]) -> np.ndarray:
    out = []
    for at in range(0, len(pictures), 16):
        out.append(gate.features(torch.from_numpy(np.stack([trim(p) for p in pictures[at : at + 16]]))[:, None]).numpy())
    return np.concatenate(out).astype(np.float64)


def negatives(root: Path, limit: int = 300) -> dict[str, list[np.ndarray]]:
    kinds = {}
    for kind in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f for f in kind.rglob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg") and "Annotation" not in f.name)
        pick = np.random.default_rng(0).permutation(len(files))[:limit]
        pictures = []
        for i in pick:
            with Image.open(files[i]) as im:
                pictures.append(square(im, SIDE))
        kinds[kind.name] = pictures
    rng = np.random.default_rng(0)
    kinds["noise"] = [rng.integers(0, 256, (SIDE, SIDE), np.uint8) for _ in range(20)]
    kinds["flat"] = [np.full((SIDE, SIDE), v, np.uint8) for v in range(0, 256, 16)]
    return kinds


def threshold_of(f: np.ndarray, fold: np.ndarray) -> float:
    held = np.zeros(len(f))
    for k in range(5):
        held[fold == k] = distance(f[fold == k], fit(f[fold != k]))
    return float(np.percentile(held, PERCENTILE))


def halves_of(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The half looked at while choosing, and the half that is reported."""
    order = np.random.default_rng(1).permutation(n)
    return order[: n // 2], order[n // 2 :]


def main(cache: Path, negative_dir: Path, models: Path, report: Path) -> None:
    d = np.load(cache)
    gate = Gate(encoder(pretrained=True)).eval()
    f = features(gate, list(d["small"]))
    threshold = threshold_of(f, d["fold"])
    result = {"threshold": round(threshold, 4), "parts": PARTS, "percentile_of_held_out": PERCENTILE, "breast_images": len(f)}
    away = {}
    for s in ("bra", "busi", "uclm"):
        k = d["source"] == s
        # reference and threshold from the other two hospitals only
        wrong = distance(f[k], fit(f[~k])) > threshold_of(f[~k], d["fold"][~k])
        away[s] = {"images": int(k.sum()), "wrongly_refused": round(float(wrong.mean()), 3)}
    result["hospital_not_in_reference"] = away
    ref = fit(f)
    result["refused"], fetal = {}, 0.0
    for kind, pictures in negatives(negative_dir).items():
        flat = np.array([p.std() < FLAT for p in pictures])
        hit = flat | (distance(features(gate, pictures), ref) > threshold)
        _, rest = halves_of(len(pictures))
        if kind == "flat":
            rest = np.arange(len(pictures))  # a fixed rule, nothing was chosen on them
        result["refused"][kind] = {"images": len(rest), "share": round(float(hit[rest].mean()), 3)}
        if kind == "fetal":
            fetal = float(hit[rest].mean())
    worst = max(v["wrongly_refused"] for v in away.values())
    result["mode"] = "block" if worst <= MOST_WRONG and fetal >= LEAST_FETAL else "warn"
    result["targets"] = {"most_wrongly_refused": MOST_WRONG, "least_fetal_refused": LEAST_FETAL}
    served = Gate(gate.net, ref).eval()
    export(served, models / "gate.onnx", ("distance",))
    (models / "gate.json").write_text(json.dumps({"file": "gate.onnx", "threshold": result["threshold"], "mode": result["mode"], "flat": FLAT}) + "\n")
    report.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
