"""python scripts/baseline_scores.py FEATURES.npz OUT.npz: per-image scores of the linear baseline, for paired tests.

Same folds, penalty search and data as scripts/linear.py, whose functions are used.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
from bus.split import folds  # noqa: E402
from linear import choose, learn  # noqa: E402

d = np.load(sys.argv[1])
use = d["label"] != "normal"
x, y, g, source, ids = d["x"][use], (d["label"][use] == "malignant").astype(int), d["group"][use], d["source"][use], d["id"][use]
keys = ("id", "source", "label", "group", "part")
fold = folds([dict(zip(keys, map(str, r))) for r in zip(*(d[k] for k in keys))])
fold = np.array([fold[str(i)] for i in ids])
inside, away = np.zeros(len(y)), np.zeros(len(y))
for k in range(5):
    a, b = fold != k, fold == k
    inside[b] = learn(x[a], y[a], choose(x[a], y[a], g[a])).decision_function(x[b])
for s in ("bra", "busi", "uclm"):
    a, b = source != s, source == s
    away[b] = learn(x[a], y[a], choose(x[a], y[a], g[a])).decision_function(x[b])
    print(s, "cv", round(roc_auc_score(y[b], inside[b]), 3), "left out", round(roc_auc_score(y[b], away[b]), 3))
np.savez(sys.argv[2], id=ids, inside=inside, away=away)
