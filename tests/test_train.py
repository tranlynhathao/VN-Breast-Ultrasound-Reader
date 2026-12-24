import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
torch = pytest.importorskip("torch")

from train.augment import augment  # noqa: E402
from train.data import build, choose, table  # noqa: E402
from train.evaluate import measure  # noqa: E402


def made_up(tmp: Path) -> tuple[Path, Path]:
    """A tiny audit folder whose sealed rows point at files that do not exist: opening one would fail."""
    from PIL import Image

    audit, root = tmp / "audit", tmp / "x"
    audit.mkdir()
    root.mkdir()
    rows, parts = [], ("train", "valid", "test", "outside")
    for i in range(120):
        source = ("bra", "busi", "uclm")[i % 3]
        part = parts[i // 2 % 4]
        label = ("benign", "malignant", "normal")[i // 6 % 3]
        rows.append((f"{source}/{i}", source, label, f"{source}/g{i}", part))
        if part in ("train", "valid"):
            Image.fromarray(np.full((40, 60), i, np.uint8)).save(root / f"{i}.png")
    for name, head, body in (("split.csv", "id source label group part", rows), ("manifest.csv", "id image masks", [(r[0], f"{r[0].split('/')[1]}.png", "") for r in rows])):
        with open(audit / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head.split())
            w.writerows(body)
    return root, audit


def test_sealed_parts_never_reach_the_cache(tmp_path):
    root, audit = made_up(tmp_path)
    assert {r["part"] for r in table(audit)} == {"train", "valid"}
    build(root, audit, tmp_path / "c.npz")
    d = dict(np.load(tmp_path / "c.npz"))
    assert set(d["part"]) == {"train", "valid"} and d["small"].shape[1:] == (256, 256)
    for split in ("cv0", "lo-busi"):
        a, b = choose(d, split)
        assert len(a) + len(b) == len(d["id"]) and not set(d["group"][a]) & set(d["group"][b])


def test_augmentation_replays_and_keeps_the_mask_on_the_lesion():
    x = torch.zeros(4, 1, 320, 320)
    x[:, :, 100:220, 100:220] = 1
    a = augment(x, x, torch.Generator().manual_seed(3))
    b = augment(x, x, torch.Generator().manual_seed(3))
    assert torch.equal(a[0], b[0]) and a[0].shape == (4, 1, 256, 256)
    assert 0 <= a[0].min() and a[0].max() <= 1
    for img, mask in zip(*a):
        assert img[mask == 1].mean() > img[mask == 0].mean() + 0.2


def test_stopped_run_continues_exactly(tmp_path):
    from train.run import main

    root, audit = made_up(tmp_path)
    build(root, audit, tmp_path / "c.npz")
    common = [str(tmp_path / "c.npz"), "--split", "cv0", "--batch", "2", "--epochs", "1", "--from-scratch", "--score-limit", "2", "--save-every", "1"]
    torch.set_num_threads(1)
    main(common[:1] + [str(tmp_path / "whole")] + common[1:] + ["--max-steps", "3"])
    main(common[:1] + [str(tmp_path / "parts")] + common[1:] + ["--max-steps", "2"])
    main(common[:1] + [str(tmp_path / "parts")] + common[1:] + ["--max-steps", "3"])
    a, b = (torch.load(tmp_path / d / "cv0" / "weights.pt", weights_only=True)["model"] for d in ("whole", "parts"))
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-5) for k in a)


def test_measure_reports_gain_over_baseline():
    n = 60
    label = np.array(["benign", "malignant", "normal"] * 20)
    d = {"label": label, "logit": (label == "malignant").astype(float), "group": np.arange(n).astype(str), "id": np.arange(n).astype(str), "dice": np.ones(n), "area": np.zeros(n)}
    r = measure(d, {str(i): 0.0 for i in range(n)})
    assert r["auroc"] == 1 and r["gain"] == 0.5 and r["images"] == 40


def test_calibration_keeps_the_promised_sensitivity():
    from train.calibrate import calibrate

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    d = {"label": np.where(y == 1, "malignant", "benign"), "logit": rng.normal(y * 2.0, 1), "group": np.arange(600).astype(str), "source": np.array(["bra", "busi"] * 300)}
    numbers, report = calibrate(d)
    assert numbers["scale"] > 0 and 0 < numbers["low"] < numbers["high"] < 1
    assert report["all"]["malignant_called_low"]["value"] <= 0.05 and report["all"]["benign_called_high"]["value"] <= 0.10


def test_a_mask_on_another_frame_only_costs_the_dice():
    pytest.importorskip("onnxruntime")
    from scripts.score_heldout import measure as heldout

    rows = [{"label": lab, "logit": s, "p": s, "group": f"g{i}", "dice": dice, "outlined": True, "gate_far": False, "state_block": st, "state_warn": st}
            for i, (lab, s, dice, st) in enumerate([("benign", 0.1, 0.9, "unsure_low"), ("benign", 0.2, float("nan"), "unsure_low"), ("malignant", 0.8, 0.7, "high"), ("malignant", 0.9, 0.8, "high")])]
    r = heldout(rows, {"low": 0.3, "high": 0.7})
    assert r["dice"]["value"] == 0.8 and r["lesion_images_without_dice"] == 1
    assert r["lesion_images"] == 4 and r["auroc"]["value"] == 1.0
