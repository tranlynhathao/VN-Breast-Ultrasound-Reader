"""What the page makes of the network outputs, in Python: the twin of web/lib/decide.js (tests compare the two).

Used to choose the outline rule and to score the held-out parts exactly as the page would.
"""

import numpy as np
from scipy import ndimage

COLOUR_LIMIT = 0.08
FEATURES = ("log_share", "mean", "peak", "logit")


def largest(prob: np.ndarray, threshold: float) -> np.ndarray:
    """The largest 4-connected piece of the outline."""
    pieces, n = ndimage.label(prob > threshold)
    if not n:
        return np.zeros(prob.shape, bool)
    return pieces == 1 + np.argmax(np.bincount(pieces.ravel())[1:])


def evidence(prob: np.ndarray, logit: float, threshold: float) -> dict:
    """What the network itself says about there being a lesion at all."""
    mask = largest(prob, threshold)
    share = float(mask.mean())
    return {"share": share, "mean": float(prob[mask].mean()) if share else 0.0, "peak": float(prob.max()),
            "log_share": float(np.log(max(share, 1e-6))), "logit": float(logit)}


def lesion_score(e: dict, rule: dict) -> float:
    return rule["shift"] + sum(w * e[k] for k, w in rule["weights"].items())


def outlined(e: dict, model: dict) -> bool:
    """Is an outline shown (and a probability given)?"""
    return e["share"] > 0 and e["share"] >= model["smallest"] and lesion_score(e, model["lesion"]) >= model["lesion"]["at_least"]


def probability(logit: float, model: dict) -> float:
    return float(1 / (1 + np.exp(-(model["scale"] * logit + model["shift"]))))


def verdict(*, colour: float, contrast: float, distance: float, gate: dict, e: dict, model: dict) -> str:
    if contrast < gate["flat"]:
        return "flat"
    if colour > COLOUR_LIMIT:
        return "colour"
    if gate["mode"] == "block" and distance > gate["threshold"]:
        return "foreign"
    if not outlined(e, model):
        return "none"
    p = probability(e["logit"], model)
    # Below the low cut point is not called benign: on the held-out data too many malignant lumps may fall there.
    return "unsure_low" if p < model["low"] else "high" if p > model["high"] else "unsure"
