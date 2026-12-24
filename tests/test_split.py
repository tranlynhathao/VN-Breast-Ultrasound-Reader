import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bus.split import SHARES, assign, contradicted, folds, groups  # noqa: E402


def row(i, source="busi", label="benign", patient=""):
    return {"id": f"{source}/{i}", "source": source, "label": label, "patient": patient}


def pair(a, b, s, la="benign", lb="benign"):
    return {"a": a, "b": b, "likeness": str(s), "label_a": la, "label_b": lb}


def test_views_of_one_lesion_are_joined_through_a_chain():
    g = groups([row(i) for i in range(4)], [pair("busi/0", "busi/1", 0.4), pair("busi/1", "busi/2", 0.36), pair("busi/2", "busi/3", 0.3)])
    assert g["busi/0"] == g["busi/1"] == g["busi/2"] != g["busi/3"]


def test_patients_are_joined_only_by_a_copied_file():
    rows = [row(1, "uclm", patient="uclm/A"), row(2, "uclm", patient="uclm/A"), row(3, "uclm", patient="uclm/B"), row(4, "uclm", patient="uclm/C")]
    g = groups(rows, [pair("uclm/2", "uclm/3", 1.0), pair("uclm/3", "uclm/4", 0.6)])
    assert g["uclm/1"] == g["uclm/2"] == g["uclm/3"] != g["uclm/4"]


def test_only_a_copy_with_another_label_is_left_out():
    bad = contradicted([pair("a", "b", 0.9, "benign", "malignant"), pair("c", "d", 0.9), pair("e", "f", 0.5, "benign", "malignant")])
    assert bad == {"a", "b"}


def test_groups_stay_whole_and_the_outside_set_stays_outside():
    rows = [row(i, s, "malignant" if i % 3 == 0 else "benign", f"{s}/p{i // 2}") for s in ("bra", "uclm", "breast") for i in range(400)]
    g = groups(rows, [])
    part = assign(rows, g, {"bra/5"})
    seen = {}
    for r in rows:
        if r["id"] != "bra/5":
            assert seen.setdefault(g[r["id"]], part[r["id"]]) == part[r["id"]]
            assert (part[r["id"]] == "outside") == (r["source"] == "breast")
    assert part["bra/5"] == "left out"
    for s, share in SHARES.items():
        assert abs(sum(v == s for k, v in part.items() if k.startswith("bra/")) / 400 - share) < 0.03
    assert part == assign(rows, g, {"bra/5"}) != assign(rows, g, {"bra/5"}, seed=1)


def test_folds_hold_whole_groups_and_never_the_test_parts():
    rows = [{**row(i, label="malignant" if i % 3 == 0 else "benign"), "group": f"g{i // 2}", "part": ("train", "valid", "test", "outside")[i // 2 % 4]} for i in range(800)]
    f = folds(rows)
    assert set(f) == {r["id"] for r in rows if r["part"] in ("train", "valid")}
    assert all(f[f"busi/{i}"] == f[f"busi/{i + 1}"] for i in range(0, 800, 2) if f"busi/{i}" in f)
    assert all(abs(sum(v == k for v in f.values()) - 80) <= 4 for k in range(5))


def test_nothing_held_out_is_shared_with_what_was_learned_from():
    import csv
    import os
    from pathlib import Path

    from bus.split import shared

    rows = [{"id": "a", "group": "g", "part": "train"}, {"id": "b", "group": "g", "part": "test"}, {"id": "c", "group": "h", "part": "outside"}]
    pairs = [{"a": "a", "b": "c", "likeness": "0.9"}]
    assert shared(rows, pairs) == {"test": {"groups": 1, "copies": 0}, "outside": {"groups": 0, "copies": 1}}

    audit = Path(os.environ.get("AUDIT", "data/audit"))
    if (audit / "split.csv").exists():  # the data is not in the repository
        rows, pairs = (list(csv.DictReader(open(audit / f, newline=""))) for f in ("split.csv", "pairs.csv"))
        assert shared(rows, pairs) == {"test": {"groups": 0, "copies": 0}, "outside": {"groups": 0, "copies": 0}}
