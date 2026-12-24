"""Which images must stay together, which cannot be used, and which part each group goes to."""

import random
from collections import Counter, defaultdict

SAME_BUSI = 0.35  # no patient numbers there: better to join two strangers than to part two views of one lesion
SAME_ELSEWHERE = 0.95  # patient numbers exist; only a copied file may join two of them
COPY = 0.8  # the same recording: two different labels on it cannot both be right
SHARES = {"train": 0.7, "valid": 0.15, "test": 0.15}


def groups(rows: list[dict], pairs: list[dict]) -> dict[str, str]:
    """Image id to group: images of one patient, and images that show the same recording."""
    up = {}

    def root(x: str) -> str:
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    def join(a: str, b: str) -> None:
        a, b = sorted((root(a), root(b)))
        up[b] = a

    for r in rows:
        join(r["id"], r["patient"] or r["id"])
    for p in pairs:
        both_busi = p["a"].startswith("busi/") and p["b"].startswith("busi/")
        if float(p["likeness"]) >= (SAME_BUSI if both_busi else SAME_ELSEWHERE):
            join(p["a"], p["b"])
    return {r["id"]: root(r["id"]) for r in rows}


def contradicted(pairs: list[dict]) -> set[str]:
    """Images whose copy carries another label. Nobody can say which one is right, so neither is used."""
    return {p[k] for p in pairs if float(p["likeness"]) >= COPY and p["label_a"] != p["label_b"] for k in "ab"}


def _deal(rows: list[dict], group: dict[str, str], shares: dict, seed: int) -> dict:
    """Group to part: whole groups, dealt inside each source and gravest label so that every part gets its share of images."""
    grave = {"malignant": 2, "benign": 1, "normal": 0}
    kinds, sizes = {}, Counter()
    for r in rows:
        g = group[r["id"]]
        sizes[g] += 1
        kinds[g] = max(kinds.get(g, (r["source"], 0)), (r["source"], grave[r["label"]]))
    strata, part = defaultdict(list), {}
    for g, k in sorted(kinds.items()):
        strata[k].append(g)
    for k in sorted(strata):
        here = strata[k]
        random.Random(f"{seed}{k}").shuffle(here)
        here.sort(key=lambda g: -sizes[g])  # large groups first, each to the part that lacks most
        total, have = sum(sizes[g] for g in here), Counter()
        for g in here:
            to = max(shares, key=lambda s: shares[s] * total - have[s])
            part[g] = to
            have[to] += sizes[g]
    return part


def assign(rows: list[dict], group: dict[str, str], bad: set[str], outside: str = "breast", seed: int = 0) -> dict[str, str]:
    """Part of every image. One dataset is the outside test; whole groups of the others are dealt."""
    part = _deal([r for r in rows if r["source"] != outside and r["id"] not in bad], group, SHARES, seed)
    return {r["id"]: "left out" if r["id"] in bad else "outside" if r["source"] == outside else part[group[r["id"]]] for r in rows}


def folds(rows: list[dict], n: int = 5, seed: int = 0) -> dict[str, int]:
    """Fold of every image of the train and valid parts together. One validation part of this size is too much a matter of luck."""
    rows = [r for r in rows if r["part"] in ("train", "valid")]
    group = {r["id"]: r["group"] for r in rows}
    fold = _deal(rows, group, {k: 1 / n for k in range(n)}, seed)
    return {i: fold[g] for i, g in group.items()}


def shared(rows: list[dict], pairs: list[dict]) -> dict[str, dict[str, int]]:
    """What a held-out part has in common with the parts that were learned from: groups, and copies of a recording.

    rows are those of split.csv, pairs those of pairs.csv. Every count must be 0.
    """
    part = {r["id"]: r["part"] for r in rows}
    learned = {r["group"] for r in rows if r["part"] in ("train", "valid")}
    out = {}
    for held in ("test", "outside"):
        copies = sum(
            float(p["likeness"]) >= COPY and {part.get(p["a"]), part.get(p["b"])} in ({held, "train"}, {held, "valid"}) for p in pairs
        )
        out[held] = {"groups": len(learned & {r["group"] for r in rows if r["part"] == held}), "copies": copies}
    return out
