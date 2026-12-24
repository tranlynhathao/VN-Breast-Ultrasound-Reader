"""python scripts/score_heldout.py IMAGES AUDIT audit/heldout.json --parts test outside: the page's pipeline, held out.

Runs the served ONNX files and model.json / gate.json as the page does, once. Before anything is read it checks every
SHA-256 listed in the card, that no group or copy is shared with what was learned from, and that every image and mask
opens. Each image's outputs are written to disk before any figure is computed, and every run is logged. A run that stops
before the figures may only be repeated unchanged; outputs already on disk are reused, not recomputed.
`--parts valid` is for checking the script itself; add `--rehearse` to go through the same checks.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from bus import reading  # noqa: E402
from bus.picture import SIDE, lesion, square, trim  # noqa: E402
from bus.split import shared  # noqa: E402
from train.evaluate import draws, interval  # noqa: E402

WEB = ROOT / "web/models"
CARD = ROOT / "eval/heldout_protocol.md"  # the table of SHA-256 as they were at scoring
RESULT = ROOT / "audit/heldout.json"
SEALED = {"test", "outside"}
MODES = ("block", "warn")
CONCLUDED = ("unsure_low", "high", "unsure")  # the page gave a probability


def colour_share(im: Image.Image) -> float:
    rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
    return float((rgb.max(2) - rgb.min(2) > 24).mean())


def frame(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def read_all(rows: list[dict], images: Path, models: Path = WEB) -> list[dict]:
    model, gate = (json.loads((models / f).read_text()) for f in ("model.json", "gate.json"))
    assert not model["fake"]
    reader, gatekeeper = (ort.InferenceSession(str(models / m["file"]), providers=["CPUExecutionProvider"]) for m in (model, gate))
    out = []
    for r in rows:
        with Image.open(images / r["image"]) as im:
            colour, small = colour_share(im), square(im, SIDE)
            masks = [images / m for m in r["masks"].split(";") if m]
            # a mask drawn on another frame than its image cannot be laid over it: no Dice for that image, all else stands
            truth = square(lesion(masks, im.size), SIDE) > 127 if all(frame(m) == im.size for m in masks) else None
        distance = float(gatekeeper.run(None, {"picture": trim(small)[None, None]})[0][0])
        prob, logit = reader.run(None, {"picture": small[None, None].astype(np.float32) / 255})
        prob, logit = prob[0, 0], float(logit[0])
        e = reading.evidence(prob, logit, model["outline"])
        says = {m: reading.verdict(colour=colour, contrast=float(small.std()), distance=distance, gate=gate | {"mode": m}, e=e, model=model) for m in MODES}
        raw = prob > model["outline"]
        out.append({"id": r["id"], "source": r["source"], "label": r["label"], "group": r["group"], "logit": logit,
                    "p": reading.probability(logit, model), "distance": distance, "state": says[gate["mode"]],
                    "state_block": says["block"], "state_warn": says["warn"], "gate_far": distance > gate["threshold"],
                    "outlined": reading.outlined(e, model), "dice": float("nan") if truth is None else float((2 * (raw & truth).sum() + 1e-6) / (raw.sum() + truth.sum() + 1e-6))})
    return out


def figure(groups: np.ndarray, value) -> dict | None:
    """value(indices) with its 95% interval over whole groups; None where the indices hold nothing to measure."""
    if not len(groups) or value(np.arange(len(groups))) is None:
        return None
    values = [v for v in (value(i) for i in draws(groups)) if v is not None]
    return {"value": round(float(value(np.arange(len(groups)))), 3), "interval": interval(values)}


def share(hit: np.ndarray, among: np.ndarray):
    return lambda i: hit[i][among[i]].mean() if among[i].any() else None


def measure(rows: list[dict], model: dict) -> dict:
    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    has = d["label"] != "normal"
    y, s, p, g = (d["label"][has] == "malignant").astype(int), d["logit"][has], d["p"][has], d["group"][has]
    out: dict = {"images": len(rows), "lesion_images": int(has.sum()), "malignant": int(y.sum()), "groups": int(len(set(d["group"])))}
    # over all lesion images, including those the page would not score
    out["auroc"] = figure(g, lambda i: roc_auc_score(y[i], s[i]) if 0 < y[i].sum() < len(i) else None)
    out["sensitivity_at_low"] = figure(g, share(p >= model["low"], y == 1))
    out["specificity_at_low"] = figure(g, share(p < model["low"], y == 0))
    out["specificity_at_high"] = figure(g, share(p <= model["high"], y == 0))
    out["dice"] = figure(g, share(d["dice"][has], np.isfinite(d["dice"][has])))
    out["lesion_images_without_dice"] = int(np.isnan(d["dice"][has]).sum())
    out["normal_images_outlined"] = round(float(d["outlined"][~has].mean()), 3) if (~has).any() else None
    out["lesion_images_outlined"] = round(float(d["outlined"][has].mean()), 3) if has.any() else None
    out["flagged_by_gate"] = round(float(d["gate_far"].mean()), 3)
    bad = d["label"] == "malignant"
    for mode in MODES:
        state, group = d[f"state_{mode}"][bad], d["group"][bad]
        low, concluded, none, all_of = state == "unsure_low", np.isin(state, CONCLUDED), state == "none", np.ones(int(bad.sum()), bool)
        out[mode] = {"malignant_low_of_concluded": figure(group, share(low, concluded)), "malignant_low_of_all": figure(group, share(low, all_of)),
                     "malignant_told_no_lump": figure(group, share(none, all_of)),
                     "page_states": {str(k): int(v) for k, v in zip(*np.unique(d[f"state_{mode}"], return_counts=True))}}
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked(audit: Path, card: Path = CARD, weights: Path | None = None) -> dict[str, str]:
    """Check every file of the card's table against the disk; stops on the first difference."""
    listed = dict(re.findall(r"^\| `([^`]+)` \| ([0-9a-f]{64}) \|", card.read_text(), re.M))
    need = {"web/models/reader.onnx", "web/models/gate.onnx", "web/models/model.json", "web/models/gate.json", "scripts/score_heldout.py",
            "src/bus/reading.py", "src/bus/picture.py", "src/bus/split.py", "train/evaluate.py", "web/lib/decide.js", "web/lib/picture.js",
            "web/app.js", "AUDIT/split.csv", "AUDIT/manifest.csv", "AUDIT/pairs.csv"}
    if need - set(listed):
        sys.exit(f"the card does not lock {sorted(need - set(listed))}")
    for name, want in listed.items():
        if name.startswith("AUDIT/"):
            path = audit / name.removeprefix("AUDIT/")
        elif name.startswith("WEIGHTS/"):
            path = (weights or Path(os.environ.get("WEIGHTS", "runs"))) / name.removeprefix("WEIGHTS/")
        else:
            path = ROOT / name
        if digest(path) != want:
            sys.exit(f"{name} is not the file the card locked")
    return listed


def preflight(rows: list[dict], images: Path) -> None:
    """Every image and mask decodes, before any model is loaded. A broken one stops the run: report it, change nothing."""
    for r in rows:
        for name in [r["image"], *filter(None, r["masks"].split(";"))]:
            with Image.open(images / name) as im:
                im.load()


def note(log: Path, **entry) -> None:
    with open(log, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z")} | entry, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("audit", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", nargs="+", choices=("valid", "test", "outside"), required=True)
    ap.add_argument("--limit", type=int, help="first N images only, for checking the script (not with test or outside)")
    ap.add_argument("--rehearse", action="store_true", help="the same checks and log on the valid part")
    a = ap.parse_args()
    sealed = bool(SEALED & set(a.parts))
    log = a.out.with_suffix(".log.jsonl")
    saved = a.out.with_suffix(".npz")
    if sealed:
        if a.limit or set(a.parts) != SEALED or a.out.resolve() != RESULT:
            sys.exit(f"the held-out parts are scored once: both, all images, into {RESULT.relative_to(ROOT)}")
        if a.out.exists() or (log.exists() and '"finished"' in log.read_text()):
            sys.exit("the held-out parts have already been scored")
    elif a.out.resolve() == RESULT:
        sys.exit("that file is for the held-out result")
    hashes = locked(a.audit) if sealed or a.rehearse else {}
    table = list(csv.DictReader(open(a.audit / "split.csv", newline="")))
    pairs = list(csv.DictReader(open(a.audit / "pairs.csv", newline="")))
    common = shared(table, pairs)
    if any(v for held in common.values() for v in held.values()):
        sys.exit(f"held-out parts share data with what was learned from: {common}")
    where = {r["id"]: r for r in csv.DictReader(open(a.audit / "manifest.csv", newline=""))}
    rows = [{**where[r["id"]], **r} for r in table if r["part"] in a.parts][: a.limit]
    preflight(rows, a.images)
    note(log, event="started", parts=a.parts, images=len(rows), shared=common, sha256=hashes, reuses_saved_outputs=saved.exists())
    try:
        model = json.loads((WEB / "model.json").read_text())
        if saved.exists() and sealed:
            z = np.load(saved)
            got = [{k: z[k][n].item() for k in z.files} for n in range(len(z["id"]))]
            assert [g["id"] for g in got] == [r["id"] for r in rows], "saved outputs are of other images"
        else:
            got = read_all(rows, a.images)
            with open(saved, "wb") as f:  # on disk before any figure exists
                np.savez(f, **{k: np.array([g[k] for g in got]) for k in got[0]})
        result = {"parts": a.parts, "served_gate_mode": json.loads((WEB / "gate.json").read_text())["mode"], "shared_with_learned": common}
        for part in a.parts:
            mine = [g for g, r in zip(got, rows) if r["part"] == part]
            if mine:
                result[part] = {"all": measure(mine, model)} | {s: measure([g for g in mine if g["source"] == s], model) for s in sorted({g["source"] for g in mine})}
        a.out.write_text(json.dumps(result, indent=1) + "\n")
    except BaseException as e:
        note(log, event="failed", error=f"{type(e).__name__}: {e}")
        raise
    note(log, event="finished", result_sha256=digest(a.out), outputs_sha256=digest(saved))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
