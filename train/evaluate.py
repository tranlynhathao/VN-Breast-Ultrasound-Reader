"""Metrics on out-of-fold scores, with intervals that draw whole groups, and the paired gain over the linear baseline.

python -m train.evaluate RUNS_DIR BASELINE.npz [OUT.json]
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from train.data import SOURCES


def draws(group: np.ndarray, n: int = 2000):
    """Index sets of a bootstrap over whole groups (patients, or views of one lesion)."""
    rng, names = np.random.default_rng(0), np.unique(group)
    where = {g: np.flatnonzero(group == g) for g in names}
    for _ in range(n):
        yield np.concatenate([where[g] for g in rng.choice(names, len(names))])


def interval(values: list) -> list[float]:
    return [round(float(v), 3) for v in np.percentile(values, (2.5, 97.5))]


def specificity_at(y: np.ndarray, s: np.ndarray, sensitivity: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(1 - fpr[np.argmax(tpr >= sensitivity)])


def measure(d: dict, base: dict | None = None) -> dict:
    """d holds lesion and normal images of one source. base maps id to the baseline score."""
    lesion = d["label"] != "normal"
    y, s, g, ids = (d["label"][lesion] == "malignant").astype(int), d["logit"][lesion], d["group"][lesion], d["id"][lesion]
    b = None if base is None else np.array([base[str(i)] for i in ids])
    auroc, gain = [], []
    for i in draws(g):
        if 0 < y[i].sum() < len(i):
            auroc.append(roc_auc_score(y[i], s[i]))
            if b is not None:
                gain.append(auroc[-1] - roc_auc_score(y[i], b[i]))
    out = {"images": int(len(y)), "malignant": int(y.sum()), "groups": int(len(set(g))), "auroc": round(float(roc_auc_score(y, s)), 3),
           "interval": interval(auroc), "specificity_at_95": round(specificity_at(y, s), 3), "dice": round(float(d["dice"][lesion].mean()), 3),
           "dice_interval": interval([d["dice"][lesion][i].mean() for i in draws(g)])}
    if (~lesion).any():
        out["normals_with_an_outline"] = round(float((d["area"][~lesion] > 0.005).mean()), 3)
    if b is not None:
        out |= {"baseline_auroc": round(float(roc_auc_score(y, b)), 3), "gain": round(out["auroc"] - float(roc_auc_score(y, b)), 3), "gain_interval": interval(gain)}
    return out


def gather(files: list[Path]) -> dict:
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main(runs: Path, baseline: Path, out: Path | None = None) -> None:
    base = dict(np.load(baseline))
    files = [runs / f"cv{k}" / "scores.npz" for k in range(5)]
    cv = gather(files) if all(f.exists() for f in files) else None  # the first run scores one left-out hospital only
    assert cv is None or len(set(cv["id"])) == len(cv["id"]), "an image was scored twice"
    result = {"cross_validation": {}, "hospital_left_out": {}}
    for s in SOURCES:
        if cv is not None:
            mine = {k: v[cv["source"] == s] for k, v in cv.items()}
            result["cross_validation"][s] = measure(mine, dict(zip(base["id"].tolist(), base["inside"].tolist())))
        away = runs / f"lo-{s}" / "scores.npz"
        if away.exists():
            result["hospital_left_out"][s] = measure(gather([away]), dict(zip(base["id"].tolist(), base["away"].tolist())))
    text = json.dumps(result, indent=1)
    print(text)
    if out:
        out.write_text(text + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
