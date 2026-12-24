"""python linear.py FEATURES.npz: benign or malignant from frozen features, by grouped cross-validation on train + valid.

Every image is scored by a model that saw neither it nor another view of the same patient. The strength of the penalty is
chosen inside each fold. Also: a hospital left out of the learning, and what a split by image would have claimed on BUSI.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bus.split import folds  # noqa: E402

STRENGTHS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def learn(x, y, c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced")).fit(x, y)


def choose(x, y, g):
    cut = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(x, y, g))
    return max(STRENGTHS, key=lambda c: np.mean([roc_auc_score(y[b], learn(x[a], y[a], c).predict_proba(x[b])[:, 1]) for a, b in cut]))


def interval(y, s, g, draws=1000):
    """95% interval of the AUROC, whole groups drawn."""
    rng, names = np.random.default_rng(0), np.unique(g)
    where = {n: np.flatnonzero(g == n) for n in names}
    out = []
    for _ in range(draws):
        i = np.concatenate([where[n] for n in rng.choice(names, len(names))])
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, (2.5, 97.5))


def main(file: str) -> None:
    d = np.load(file)
    use = d["label"] != "normal"
    x, y, g, source = d["x"][use], (d["label"][use] == "malignant").astype(int), d["group"][use], d["source"][use]
    keys = ("id", "source", "label", "group", "part")
    fold = folds([dict(zip(keys, map(str, r))) for r in zip(*(d[k] for k in keys))])
    fold = np.array([fold[str(i)] for i in d["id"][use]])
    s, picked = np.zeros(len(y)), []
    for k in range(5):
        a, b = fold != k, fold == k
        assert not set(g[a]) & set(g[b])
        picked.append(choose(x[a], y[a], g[a]))
        s[b] = learn(x[a], y[a], picked[-1]).predict_proba(x[b])[:, 1]
    result = {"strengths": picked}
    for name in ("bra", "busi", "uclm"):
        k, away = source == name, source != name
        lo, hi = interval(y[k], s[k], g[k])
        fpr, tpr, _ = roc_curve(y[k], s[k])
        by_fold = [roc_auc_score(y[k & (fold == f)], s[k & (fold == f)]) for f in range(5) if 0 < y[k & (fold == f)].sum() < (k & (fold == f)).sum()]
        other = roc_auc_score(y[k], learn(x[away], y[away], choose(x[away], y[away], g[away])).predict_proba(x[k])[:, 1])
        r = result[name] = dict(images=int(k.sum()), malignant=int(y[k].sum()), groups=len(set(g[k])), auroc=round(roc_auc_score(y[k], s[k]), 3), low=round(lo, 3), high=round(hi, 3),
                                folds=[round(v, 3) for v in by_fold], specificity_at_95=round(1 - fpr[np.argmax(tpr >= 0.95)], 3), hospital_left_out=round(other, 3))
        print(name, r)
    b = source == "busi"
    xb, yb, gb, kept, dealt = x[b], y[b], g[b], [], []
    for seed in range(10):
        for cut, to in ((StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(xb, yb, gb), kept), (KFold(5, shuffle=True, random_state=seed).split(xb), dealt)):
            p = np.zeros(len(yb))
            for a, t in cut:
                p[t] = learn(xb[a], yb[a], 1e-2).predict_proba(xb[t])[:, 1]
            to.append(roc_auc_score(yb, p))
    result["busi_alone"] = dict(groups_apart=round(np.mean(kept), 3), image_by_image=round(np.mean(dealt), 3), higher_in=int(sum(d > k for d, k in zip(dealt, kept))))
    print("busi alone, 10 draws of 5 folds", result["busi_alone"])
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1])
