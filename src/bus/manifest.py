"""One table over four public breast ultrasound datasets: image, masks, class and the unit that must stay together."""

import csv
import re
from pathlib import Path

FIELDS = ("id", "source", "image", "masks", "label", "patient", "birads", "device")


def _masks(paths: list[Path], root: Path) -> str:
    return ";".join(str(p.relative_to(root)) for p in sorted(paths))


def bus_bra(root: Path) -> list[dict]:
    """Brazil. Biopsy-proven; two views of most lesions, so the case is the unit."""
    here = root / "bra/BUSBRA"
    rows = []
    with open(here / "bus_data.csv", newline="") as f:
        for r in csv.DictReader(f):
            number = r["ID"].removeprefix("bus_")
            rows.append(dict(id=f"bra/{r['ID']}", source="bra", image=f"bra/BUSBRA/Images/{r['ID']}.png", masks=f"bra/BUSBRA/Masks/mask_{number}.png",
                             label=r["Pathology"], patient=f"bra/{r['Case']}", birads=r["BIRADS"], device=r["Device"]))
    return rows


def busi(root: Path) -> list[dict]:
    """Egypt. No patient numbers were released: copies have to be found from the pixels."""
    rows = []
    for p in sorted((root / "busi/Dataset_BUSI_with_GT").glob("*/*).png")):
        masks = [m for m in p.parent.glob("*_mask*.png") if m.name.startswith(p.stem + "_mask")]
        name = re.sub(r"\W+", "-", p.stem).strip("-")
        rows.append(dict(id=f"busi/{name}", source="busi", image=str(p.relative_to(root)), masks=_masks(masks, root), label=p.parent.name, patient="", birads="", device=""))
    return rows


def bus_uclm(root: Path) -> list[dict]:
    """Spain. The letters before the number name the patient."""
    here = next(root.glob("uclm/**/BUS-UCLM/INFO.csv")).parent
    rows = []
    with open(here / "INFO.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            rows.append(dict(id=f"uclm/{r['Image'][:-4]}", source="uclm", image=str((here / "images" / r["Image"]).relative_to(root)), masks=str((here / "masks" / r["Image"]).relative_to(root)),
                             label=r["Label"].strip().lower().replace("malign", "malignant").replace("malignantant", "malignant"), patient=f"uclm/{r['Image'].split('_')[0]}", birads="", device=""))
    return rows


def breast(root: Path, table: Path) -> list[dict]:
    """Poland. One image for each patient. Kept apart for the outside test."""
    import pandas as pd

    here, rows = next(root.glob("breast/*USG*")), []
    for r in pd.read_excel(table).to_dict("records"):
        masks = [r["Mask_tumor_filename"], *str(r["Mask_other_filename"]).split("&")]
        masks = [here / m for m in masks if isinstance(m, str) and m.endswith(".png")]
        rows.append(dict(id=f"breast/{r['Image_filename'][:-4]}", source="breast", image=str((here / r["Image_filename"]).relative_to(root)), masks=_masks(masks, root),
                         label=r["Classification"], patient=f"breast/{r['CaseID']}", birads=str(r["BIRADS"]), device=""))
    return rows


def everything(root: Path, table: Path) -> list[dict]:
    rows = [*bus_bra(root), *busi(root), *bus_uclm(root), *breast(root, table)]
    lost = [p for r in rows for p in (r["image"], *filter(None, r["masks"].split(";"))) if not (root / p).exists()]
    if lost or len({r["id"] for r in rows}) != len(rows):
        raise SystemExit(f"{len(lost)} files are missing, first {lost[:3]}; {len(rows)} rows, {len({r['id'] for r in rows})} names")
    return rows
