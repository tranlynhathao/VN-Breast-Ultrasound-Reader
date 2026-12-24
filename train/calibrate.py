"""python -m train.calibrate RUNS_DIR audit/outline.json web/models audit/calibration.json: probability and "not sure".

Platt scaling of the out-of-fold logits. Below `low` at most 5% of malignant images are found (sensitivity 95% above it);
above `high` at most 10% of benign ones (specificity 90%). Between the two the page says it is not sure.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from bus.picture import SMALLEST
from train.evaluate import draws, gather

SENSITIVITY, SPECIFICITY = 0.95, 0.90


def platt(logit: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = LogisticRegression(C=np.inf, max_iter=1000).fit(logit[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def thresholds(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    low = float(np.quantile(p[y == 1], 1 - SENSITIVITY, method="lower"))
    high = float(np.quantile(p[y == 0], SPECIFICITY, method="higher"))
    return min(low, high), max(low, high)


def calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean() for b in range(bins) if (which == b).any()))


def calibrate(d: dict) -> tuple[dict, dict]:
    k = d["label"] != "normal"
    logit, y, group, source = d["logit"][k].astype(float), (d["label"][k] == "malignant").astype(int), d["group"][k], d["source"][k]
    a, b = platt(logit, y)
    p = 1 / (1 + np.exp(-(a * logit + b)))
    low, high = thresholds(p, y)

    def told(i):
        sure_low, sure_high = p[i] < low, p[i] > high
        return {"said_low": float(sure_low.mean()), "said_high": float(sure_high.mean()), "not_sure": float(1 - sure_low.mean() - sure_high.mean()),
                "malignant_called_low": float((sure_low & (y[i] == 1)).sum() / max(y[i].sum(), 1)),
                "benign_called_high": float((sure_high & (y[i] == 0)).sum() / max((1 - y[i]).sum(), 1))}

    report = {"calibration_error": round(calibration_error(p, y), 3), "calibration_error_uncalibrated": round(calibration_error(1 / (1 + np.exp(-logit)), y), 3)}
    for name, i in [("all", np.arange(len(y)))] + [(s, np.flatnonzero(source == s)) for s in np.unique(source)]:
        many = [told(i[j]) for j in draws(group[i], 1000)]
        report[str(name)] = {key: {"value": round(v, 3), "interval": [round(float(q), 3) for q in np.percentile([m[key] for m in many], (2.5, 97.5))]} for key, v in told(i).items()}
    return {"scale": a, "shift": b, "low": low, "high": high}, report


def main(runs: Path, outline: Path, models: Path, out: Path) -> None:
    numbers, report = calibrate(gather([runs / f"cv{k}" / "scores.npz" for k in range(5)]))
    found = json.loads(outline.read_text())
    unseen = max(v["normal_outlined"] for v in found["after"]["hospital_left_out"].values() if v["normal_outlined"] is not None)
    served = {"file": "reader.onnx", "fake": False, **numbers, "outline": 0.5, "smallest": SMALLEST, "lesion": found["rule"], "unseen_normals_outlined": unseen}
    (models / "model.json").write_text(json.dumps(served, indent=1) + "\n")
    out.write_text(json.dumps(numbers | report, indent=1) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
