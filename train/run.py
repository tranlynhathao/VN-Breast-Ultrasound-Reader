"""python -m train.run CACHE.npz OUT_DIR --split cv0 [--max-steps N]: train one split, then score what it never saw.

A checkpoint holds everything, and every random draw comes from (seed, step), so a stopped run continues exactly.
No epoch is chosen by the scored fold: the schedule is fixed and the averaged weights of the last step are used.
"""

import argparse
import copy
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train.augment import augment
from train.data import SPLITS, choose
from train.model import Reader

EPOCHS, BATCH, LR_ENCODER, LR_HEAD, DECAY = 40, 32, 1.5e-4, 1e-3, 0.02


def atomic(obj: dict, path: Path) -> None:
    torch.save(obj, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def loss_of(outline, score, mask, target, positive_weight):
    """target is 0 benign, 1 malignant, -1 normal (no malignancy loss; an empty outline is still learned)."""
    pixel = F.binary_cross_entropy_with_logits(outline, mask)
    p, has = outline.sigmoid(), mask.sum((1, 2, 3)) > 0
    dice = 1 - (2 * (p * mask).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1)
    loss = pixel + (dice * has).sum() / has.sum().clamp(min=1)
    k = target >= 0
    if k.any():
        loss = loss + F.binary_cross_entropy_with_logits(score[k], target[k], pos_weight=positive_weight)
    return loss


def batch_of(train: np.ndarray, weight: torch.Tensor, step: int, size: int, seed: int) -> tuple[np.ndarray, torch.Generator]:
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    return train[torch.multinomial(weight, size, replacement=True, generator=g).numpy()], g


@torch.inference_mode()
def score_all(model, data: dict, index: np.ndarray, device: str) -> dict:
    model.eval()
    logit, dice, area = [], [], []
    for at in range(0, len(index), 16):
        i = index[at : at + 16]
        x = torch.from_numpy(data["small"][i]).to(device).float()[:, None] / 255
        m = torch.from_numpy(data["small_mask"][i]).to(device)[:, None]
        outline, s = model(x)
        p = outline > 0
        dice.append(((2 * (p & m).sum((1, 2, 3)) + 1e-6) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1e-6)).cpu().numpy())
        area.append(p.float().mean((1, 2, 3)).cpu().numpy())
        logit.append(s.float().cpu().numpy())
    out = {k: data[k][index] for k in ("id", "source", "label", "group", "fold")}
    return out | {"logit": np.concatenate(logit), "dice": np.concatenate(dice), "area": np.concatenate(area)}


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, help="stop early (and keep the checkpoint); the schedule is unchanged")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--from-scratch", action="store_true", help="no ImageNet weights (tests only)")
    ap.add_argument("--score-limit", type=int, help="score only this many images (smoke runs only)")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.out / a.split
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    data = dict(np.load(a.cache))
    train, scored = choose(data, a.split)
    label, source = data["label"][train], data["source"][train]
    count = {s: (source == s).sum() for s in set(source)}
    weight = torch.tensor([1 / count[s] ** 0.5 for s in source], dtype=torch.double)
    positive = torch.tensor(float((label == "benign").sum() / max((label == "malignant").sum(), 1)), device=device)
    target = torch.from_numpy(np.select([data["label"] == "malignant", data["label"] == "benign"], [1.0, 0.0], -1.0)).float()

    model = Reader(pretrained=not a.from_scratch).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": LR_ENCODER}, {"params": head, "lr": LR_HEAD}], weight_decay=DECAY)
    per_epoch = max(1, len(train) // a.batch)
    total = per_epoch * a.epochs
    warm = max(1, total // 20)
    shape = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    average = copy.deepcopy(model).eval()
    step, ckpt = 0, out / "last.pt"
    settings = {"split": a.split, "epochs": a.epochs, "batch": a.batch, "seed": a.seed, "train": len(train)}
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=True)
        assert s["settings"] == settings, f"checkpoint was made with {s['settings']}"
        model.load_state_dict(s["model"]), average.load_state_dict(s["average"]), opt.load_state_dict(s["opt"])
        shape.load_state_dict(s["shape"]), scaler.load_state_dict(s["scaler"])
        step = s["step"]
        print("continues from step", step)

    def save() -> None:
        atomic({"settings": settings, "step": step, "model": model.state_dict(), "average": average.state_dict(),
                "opt": opt.state_dict(), "shape": shape.state_dict(), "scaler": scaler.state_dict()}, ckpt)

    stop = min(total, a.max_steps or total)
    images, masks, began = torch.from_numpy(data["large"]), torch.from_numpy(data["large_mask"]), time.time()
    model.train()
    while step < stop:
        i, g = batch_of(train, weight, step, a.batch, a.seed)
        torch.manual_seed(a.seed * 1_000_003 + step)  # dropout
        x, m = augment(images[i].to(device).float()[:, None] / 255, masks[i].to(device).float()[:, None], g)
        with torch.autocast(device, enabled=device == "cuda"):
            outline, score = model(x)
        loss = loss_of(outline.float(), score.float(), m, target[i].to(device), positive)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt), scaler.update(), shape.step()
        step += 1
        keep = min(0.99, step / (step + 10))
        with torch.no_grad():
            for slow, fast in zip(average.state_dict().values(), model.state_dict().values()):
                if slow.dtype.is_floating_point:
                    slow.lerp_(fast, 1 - keep)
                else:
                    slow.copy_(fast)
        if step % 10 == 0 or step == stop:
            print(f"step {step}/{total} loss {loss.item():.3f} {time.time() - began:.0f}s", flush=True)
        if step % a.save_every == 0:
            save()
    save()
    if len(scored):
        result = score_all(average, data, scored[: a.score_limit], device)
        name = "scores.npz" if step == total and not a.score_limit else "scores-partial.npz"
        np.savez(out / name, **result)
        print("scored", len(result["logit"]), "->", out / name)
    atomic({"model": average.state_dict(), "settings": settings, "step": step, "finished": step == total}, out / "weights.pt")
    return out


if __name__ == "__main__":
    main()
