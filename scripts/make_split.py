"""python make_split.py AUDIT_DIR OUT.csv: read manifest.csv and pairs.csv, write id, source, label, group and part."""

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bus.split import assign, contradicted, groups  # noqa: E402


def main(audit: Path, out: Path) -> None:
    rows, pairs = (list(csv.DictReader(open(audit / f, newline=""))) for f in ("manifest.csv", "pairs.csv"))
    group, bad = groups(rows, pairs), contradicted(pairs)
    part = assign(rows, group, bad)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("id", "source", "label", "group", "part"))
        w.writerows((r["id"], r["source"], r["label"], group[r["id"]], part[r["id"]]) for r in rows)
    print(hashlib.sha256(out.read_bytes()).hexdigest(), out)
    print("left out because a copy has another label:", len(bad), sorted(bad))
    busi = Counter(group[r["id"]] for r in rows if r["source"] == "busi")
    print("busi:", len(busi), "groups;", sum(n for n in busi.values() if n > 1), "images share a group; largest", busi.most_common(4))
    for s in ("bra", "busi", "uclm", "breast"):
        for p in ("train", "valid", "test", "outside"):
            here = [r for r in rows if r["source"] == s and part[r["id"]] == p]
            if here:
                print(f"{s:7}{p:8}", len(here), "images", len({group[r["id"]] for r in here}), "groups", dict(Counter(r["label"] for r in here)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
