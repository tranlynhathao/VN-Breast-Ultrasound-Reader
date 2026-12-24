"""python -m train.outline CACHE.npz WEIGHTS_DIR FEATURES.npz audit/outline.json: is there a lesion at all?

The networks outline something on many normal images. Each open image is run again through the network that did not
learn from it (cv: its own fold; lo: its hospital left out), and the page rule "show an outline only if ..." is chosen
on the cross-validation outputs alone: the score and threshold that keep the outline on at least 95% of the lesion images
(all hospitals together) and leave it on the fewest normal ones. The left-out figures play no part in the choice.
The 95% cannot be asked of every hospital separately: on BUS-UCLM the network outlines nothing on 6% of lesion images
before any rule.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from bus.picture import SMALLEST
from bus.reading import FEATURES, evidence
from train.data import SOURCES, choose
from train.evaluate import draws, interval
from train.model import Reader

KEEP, OUTLINE = 0.95, 0.5


@torch.inference_mode()
def run(data: dict, weights: Path, split: str) -> list[dict]:
    model = Reader(pretrained=False)
    model.load_state_dict(torch.load(weights / split / "weights.pt", map_location="cpu", weights_only=True)["model"])
    model.eval()
    _, scored = choose(data, split)
    rows = []
    for at in range(0, len(scored), 8):
        i = scored[at : at + 8]
        outline, score = model(torch.from_numpy(data["small"][i]).float()[:, None] / 255)
        for k, p, s in zip(i, outline.sigmoid()[:, 0].numpy(), score.numpy()):
            rows.append(evidence(p, s, OUTLINE) | {"area": float((p > OUTLINE).mean()), "id": str(data["id"][k]), "source": str(data["source"][k]), "label": str(data["label"][k])})
    print(split, len(rows), flush=True)
    return rows


def extract(cache: Path, weights: Path, out: Path) -> None:
    data = dict(np.load(cache))
    table = {}
    for name, splits in (("cv", [f"cv{k}" for k in range(5)]), ("lo", [f"lo-{s}" for s in SOURCES])):
        rows = [r for split in splits for r in run(data, weights, split)]
        saved = {}
        for split in splits:
            z = np.load(weights / split / "scores.npz")
            saved |= {str(i): (float(a), float(b)) for i, a, b in zip(z["id"], z["logit"], z["area"])}
        # the GPU run and this CPU run must be the same networks on the same images
        off = np.array([[abs(r["logit"] - saved[r["id"]][0]), abs(r["area"] - saved[r["id"]][1])] for r in rows])
        print(name, "against the saved scores: median logit", np.median(off[:, 0]).round(4), "median area", np.median(off[:, 1]).round(5))
        assert np.median(off[:, 0]) < 0.05 and np.median(off[:, 1]) < 0.002
        for k in rows[0]:
            table[f"{name}_{k}"] = np.array([r[k] for r in rows])
    np.savez(out, **table)


def part(z, name: str) -> dict:
    return {k.removeprefix(f"{name}_"): v for k, v in z.items() if k.startswith(f"{name}_")}


def shares(d: dict, on: np.ndarray) -> dict:
    out = {}
    for s in SOURCES:
        lesion, normal = (d["source"] == s) & (d["label"] != "normal"), (d["source"] == s) & (d["label"] == "normal")
        out[s] = {}
        for kind, mine in (("lesion", lesion), ("normal", normal)):
            v, g = on[mine], d["group"][mine]
            out[s] |= {f"{kind}_images": int(mine.sum()), f"{kind}_outlined": round(float(v.mean()), 3) if mine.any() else None,
                       f"{kind}_interval": interval([v[i].mean() for i in draws(g)]) if mine.any() else None}
    return out


def score_of(d: dict, rule: dict) -> np.ndarray:
    s = rule["shift"] + sum(w * d[k] for k, w in rule["weights"].items())
    return np.where((d["share"] > 0) & (d["share"] >= SMALLEST), s, -np.inf)


def threshold_of(d: dict, score: np.ndarray) -> float:
    """The highest value that still keeps KEEP of the lesion images."""
    mine = np.sort(score[d["label"] != "normal"])[::-1]
    out = float(mine[int(np.ceil(KEEP * len(mine))) - 1])
    assert np.isfinite(out), "the networks outline too few lesions for this share to be kept"
    return out


def candidates(d: dict) -> dict[str, dict]:
    rules = {k: {"weights": {k: 1.0}, "shift": 0.0} for k in FEATURES}
    has, x = d["share"] > 0, np.stack([d[k] for k in FEATURES], 1)
    fit = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(x[has], d["label"][has] != "normal")
    rules["combined"] = {"weights": dict(zip(FEATURES, map(float, fit.coef_[0]))), "shift": float(fit.intercept_[0])}
    return rules


def choose_rule(z) -> tuple[dict, dict]:
    cv, lo = part(z, "cv"), part(z, "lo")
    before = lambda d: (d["share"] > 0) & (d["share"] >= SMALLEST)
    report = {"keep_at_least": KEEP, "before": {"cross_validation": shares(cv, before(cv)), "hospital_left_out": shares(lo, before(lo))}, "candidates": {}}
    best = None
    for name, rule in candidates(cv).items():
        score = score_of(cv, rule)
        rule["at_least"] = threshold_of(cv, score)
        got = shares(cv, score >= rule["at_least"])
        normals = float(np.mean([v["normal_outlined"] for v in got.values() if v["normal_outlined"] is not None]))
        report["candidates"][name] = {"cross_validation_normals_outlined": round(normals, 3)}
        if best is None or normals < best[0]:
            best = (normals, name, rule, got)
    _, name, rule, got = best
    report |= {"chosen": name, "rule": rule, "after": {"cross_validation": got, "hospital_left_out": shares(lo, score_of(lo, rule) >= rule["at_least"])}}
    return rule, report


def main(cache: Path, weights: Path, features: Path, out: Path) -> None:
    if not features.exists():
        extract(cache, weights, features)
    cache_ids = np.load(cache)
    group = dict(zip(cache_ids["id"].tolist(), cache_ids["group"].tolist()))
    z = dict(np.load(features))
    z |= {f"{name}_group": np.array([group[i] for i in z[f"{name}_id"].tolist()]) for name in ("cv", "lo")}
    _, report = choose_rule(z)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(*map(Path, sys.argv[1:5]))
