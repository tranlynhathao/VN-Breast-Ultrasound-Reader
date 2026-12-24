"""python scripts/parity.py IMAGES AUDIT TMP_DIR: the page in a browser against the Python scorer, on valid images.

14 images of each hospital, evenly spread over the valid part by id. Needs `make serve` and Playwright (NODE_PATH).
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from score_heldout import read_all  # noqa: E402

EACH = 14


def main(images: Path, audit: Path, tmp: Path) -> None:
    where = {r["id"]: r for r in csv.DictReader(open(audit / "manifest.csv", newline=""))}
    table = sorted((r for r in csv.DictReader(open(audit / "split.csv", newline="")) if r["part"] == "valid"), key=lambda r: r["id"])
    rows = []
    for source in ("bra", "busi", "uclm"):
        mine = [r for r in table if r["source"] == source]
        rows += [where[mine[i]["id"]] | mine[i] for i in np.linspace(0, len(mine) - 1, EACH).astype(int)]
    ours = read_all(rows, images)
    (tmp / "parity-files.json").write_text(json.dumps([str(images / r["image"]) for r in rows]))
    subprocess.run(["node", str(ROOT / "scripts/parity.mjs"), str(tmp / "parity-files.json"), str(tmp / "parity-page.json")], check=True)
    page = json.loads((tmp / "parity-page.json").read_text())
    dp = np.array([abs(a["p"] - b["p"]) for a, b in zip(ours, page["rows"])])
    dd = np.array([abs(a["distance"] - b["distance"]) for a, b in zip(ours, page["rows"])])
    differ = [{"id": a["id"], "python": a["state"], "browser": b["state"]} for a, b in zip(ours, page["rows"]) if a["state"] != b["state"]]
    report = {"images": len(rows), "per_hospital": EACH, "browser_backend": page["backend"],
              "probability_difference": {"median": float(np.median(dp)), "largest": float(dp.max())},
              "gate_distance_difference": {"median": float(np.median(dd)), "largest": float(dd.max())},
              "states": {s: sum(a["state"] == s for a in ours) for s in sorted({a["state"] for a in ours})}, "different_state": differ}
    (ROOT / "audit/browser_parity.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
