"""python scripts/build_site.py DATA_DIR [--web DIR]: web/measured.json from audit/*.json and five sample images.

Sample images come from the held-out parts, which have been scored once (audit/heldout.json), so the model never learned
from them; they are picked to show each thing the page can say. All are CC BY 4.0 (BrEaST, BUS-BRA, BUS-UCLM, HC18).
"""

import csv
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from bus.picture import SIDE, lesion, square  # noqa: E402

NAMES = {"bra": "BUS-BRA (Brazil)", "busi": "BUSI (Egypt)", "uclm": "BUS-UCLM (Spain)"}
CREDIT = {
    "breast": "BrEaST, Pawłowska et al., CC BY 4.0, doi:10.7937/9wkk-q141.",
    "bra": "BUS-BRA, Gómez-Flores et al., CC BY 4.0, doi:10.5281/zenodo.8231412.",
    "uclm": "BUS-UCLM, Vallez et al., CC BY 4.0, doi:10.17632/7fvgj4jsp7.3.",
    "fetal": "HC18, van den Heuvel et al., CC BY 4.0, doi:10.5281/zenodo.1327317.",
}
HELD = "Held-out image the model never learned from; picked as an illustration."
# file, part, dataset, label in the dataset, what the page says about it, name on the page
WANT = (
    ("bra-low", "test", "bra", "benign", "unsure_low", "Sample with a low probability"),
    ("breast-high", "outside", "breast", "malignant", "high", "Sample with a high probability, from an unseen hospital (label in the data set: malignant)"),
    ("bra-middle", "test", "bra", "benign", "unsure", "Sample with a probability in between"),
    ("uclm-normal", "test", "uclm", "normal", "none", "Sample without a lump, by the data set's label"),
)
FETAL = ("fetal", "Sample of a foreign image: a fetal head, not a breast")


def plain(x: float) -> str:
    return f"{x:.3f}"


def percent(x: float) -> str:
    return f"{100 * x:.1f}%"


def span(v: float, interval: list, show=plain) -> str:
    return f"{show(v)} ({show(interval[0])} to {show(interval[1])})"


def wilson(share: float, n: int) -> list[float]:
    z = 1.96
    middle, half = share + z * z / (2 * n), z * (share * (1 - share) / n + z * z / (4 * n * n)) ** 0.5
    return [max(0.0, (middle - half) / (1 + z * z / n)), min(1.0, (middle + half) / (1 + z * z / n))]


def tables(audit: Path, mode: str) -> list[dict]:
    """mode is the gate mode being served (web/models/gate.json), which need not be the one the study ended with."""
    r, base, gate, outline = (json.loads((audit / f"{f}.json").read_text()) for f in ("results", "linear", "gate", "outline"))
    cv, lo = r["cross_validation"], r["hospital_left_out"]
    out = [{"title": "Telling benign from malignant (AUROC, 95% confidence interval). One training run for each split (one random seed).",
            "head": ["Data set", "Cross-validated by patient", "Data set left out of training", "Simple baseline, data set left out"],
            "rows": [[NAMES[s], span(cv[s]["auroc"], cv[s]["interval"]), span(lo[s]["auroc"], lo[s]["interval"]), plain(base[s]["hospital_left_out"])] for s in NAMES]},
           {"title": "At a hospital left out of training: with the threshold set to catch 95% of the malignant cases, this share of the benign ones is correctly cleared. Overlap of the outlines (Dice) in cross-validation.",
            "head": ["Data set", "Benign cases cleared", "Dice (95% interval)"],
            "rows": [[NAMES[s], percent(lo[s]["specificity_at_95"]), span(cv[s]["dice"], cv[s]["dice_interval"])] for s in NAMES]}]
    out = held_out(json.loads((audit / "heldout.json").read_text()), mode) + out
    after = outline["after"]

    def cell(v: dict, kind: str) -> str:
        return "no such images in this set" if v[f"{kind}_outlined"] is None else span(v[f"{kind}_outlined"], v[f"{kind}_interval"], percent)

    for part, title in (("cross_validation", "cross-validated"), ("hospital_left_out", "data set left out of training")):
        out.append({"title": f"Outlines shown, {title}. Higher is better in the first column, lower in the second.",
                    "head": ["Data set", "Images with a lump, outlined", "Images without a lump, outlined anyway"],
                    "rows": [[NAMES[s], cell(after[part][s], "lesion"), cell(after[part][s], "normal")] for s in NAMES]})
    kinds = {"natural": "Everyday photos (Imagenette)", "xray": "Chest X-rays", "fetal": "Fetal ultrasound (HC18)", "noise": "Random noise", "flat": "One flat tone"}
    block = mode == "block"
    does, done = ("blocked", "Blocked") if block else ("flagged", "Flagged")
    note = "" if block else " The check only warns: a flagged image is still read, and only an image of almost one flat tone is refused."
    out.append({"title": f"Images that are not breast ultrasound and were {does}, measured on the half not used to choose the check. Higher is better.{note}", "head": ["Kind of foreign image", "Images", f"{done} correctly (95% interval)"],
                "rows": [[kinds.get(k, k), v["images"], span(v["share"], wilson(v["share"], v["images"]), percent)] for k, v in gate["refused"].items()]})
    out.append({"title": f"Breast ultrasound images wrongly {does}, at a hospital missing from the reference. Lower is better. The check was configured while looking at these three numbers, so they are optimistic.",
                "head": ["Hospital", "Images", f"{done} wrongly (95% interval)"],
                "rows": [[NAMES[s], v["images"], span(v["wrongly_refused"], wilson(v["wrongly_refused"], v["images"]), percent)] for s, v in gate["hospital_not_in_reference"].items()]})
    return out


def shown(f: dict | None, show=percent) -> str:
    return "not measurable" if f is None else span(f["value"], f["interval"], show)


def states(counts: dict) -> str:
    names = {"high": "high probability", "unsure_low": "low probability", "low": "low probability", "unsure": "in between", "none": "no outline",
             "colour": "refused as a colour image", "flat": "refused as one flat tone", "foreign": "refused as foreign"}
    return ", ".join(f"{names[k]} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))


def held_out(result: dict, mode: str) -> list[dict]:
    """The three figures named in advance and those that decided the rules, whatever they turned out to be.

    Scored while "low probability" was still called "leaning benign"; the images below the low cut point are the same ones.
    """
    outside, test = result["outside"]["all"], result["test"]
    both = (outside, test["all"])
    low = "Malignant images below the low threshold"
    main = [["BrEaST (Poland, unseen hospital): AUROC", shown(outside["auroc"], plain)],
            [f"BrEaST: {low.lower()}, of the malignant images given a probability", shown(outside[mode]["malignant_low_of_concluded"])],
            [f"BrEaST: {low.lower()}, of all malignant images", shown(outside[mode]["malignant_low_of_all"])]]
    main += [[f"New patients, {NAMES[s]}: AUROC", shown(test[s]["auroc"], plain)] for s in NAMES if s in test]
    other = [["AUROC", *(shown(p["auroc"], plain) for p in both)],
             [f"{low} (of those given a probability)", *(shown(p[mode]["malignant_low_of_concluded"]) for p in both)],
             ["Malignant images told “no lump that is clear enough”", *(shown(p[mode]["malignant_told_no_lump"]) for p in both)],
             ["Images flagged as foreign", *(percent(p["flagged_by_gate"]) for p in both)],
             ["Images with a lump, outlined", *(percent(p["lesion_images_outlined"]) for p in both)],
             ["Images without a lump, outlined anyway", *(percent(p["normal_images_outlined"]) for p in both)],
             ["Dice", *(shown(p["dice"], plain) for p in both)],
             ["What the page says (images)", *(states(p[mode]["page_states"]) for p in both)]]
    notes = [
        "AUROC covers every image with a lump, including those the page refuses to read.",
        f"BrEaST has {outside['lesion_images']} images with a lump, one for each patient. BUS-UCLM has only {test['uclm']['groups']} groups of patients in this part, so its interval is very wide.",
        f"After scoring, two things on the page changed by rules written beforehand. The check for foreign images now warns instead of blocking (it flagged {percent(outside['flagged_by_gate'])} of BrEaST, above the 10% limit), "
        f"and a low probability no longer counts as a conclusion (the upper bound of the malignant share below the threshold in BrEaST is {percent(outside[mode]['malignant_low_of_concluded']['interval'][1])}).",
        "The first scoring run stopped before it gave any number, because the masks of 13 BUS-UCLM images have another size; only that was fixed, before any result was seen.",
        f"This is why Dice leaves out {test['all']['lesion_images_without_dice']} images with a benign lump from one BUS-UCLM group.",
    ]
    return [{"title": "Held-out images the model never learned from, scored once (95% confidence interval). The unseen hospital comes first.", "head": ["Main figure", "Result"], "rows": main},
            {"title": "The figures that decided the rules, and those beside them.", "head": ["Measure", "BrEaST", "The three known hospitals, new patients"], "rows": other, "notes": notes}]


def annotation(masks: list[Path], to: Path) -> str:
    """The data set's own outline in the frame the model sees, so that the page can compare it; "" when it marks no lump."""
    whole = square(lesion(masks, Image.open(masks[0]).size), SIDE) > 127
    if not whole.any():
        return ""
    Image.fromarray(whole).save(to, optimize=True)
    return to.name


def samples(data: Path, web: Path) -> None:
    """Illustrations, one per thing the page can say: the first held-out image (by id) that the served pipeline reads so."""
    from score_heldout import read_all

    assert (ROOT / "audit/heldout.json").exists(), "the held-out parts must have been scored before their images are shown"
    where = {r["id"]: r for r in csv.DictReader(open(data / "audit/manifest.csv", newline=""))}
    split = sorted(csv.DictReader(open(data / "audit/split.csv", newline="")), key=lambda r: r["id"])
    models, out = web / "models", web / "samples"
    out.mkdir(exist_ok=True)
    block = json.loads((models / "gate.json").read_text())["mode"] == "block"
    listed, notice = [], []

    def keep(file: str, source: Path, name: str, credit: str, masks: list[Path] = ()) -> None:
        shutil.copyfile(source, out / f"{file}.png")
        listed.append({"file": f"{file}.png", "name": name, "credit": credit} | ({"outline": annotation(masks, out / f"{file}.mask.png")} if masks else {}))

    used = set()  # one image for each patient group
    for file, part, source, label, state, name in WANT:
        for r in (x for x in split if x["part"] == part and x["source"] == source and x["label"] == label and x["group"] not in used):
            got = read_all([where[r["id"]] | r], data / "x", models)[0]
            if got["state"] == state and not got["gate_far"] and (state in ("none", "unsure") or got["dice"] > 0.8):
                keep(file, data / "x" / where[r["id"]]["image"], name, f"{CREDIT[source]} {HELD}", [data / "x" / m for m in where[r["id"]]["masks"].split(";")])
                notice.append(f"{file}.png: {r['id']}")
                used.add(r["group"])
                break
        else:
            raise SystemExit(f"no {source} {label} image is read as {state}")
    for path in sorted((data / "negatives/fetal").rglob("*_HC.png")):
        row = {"id": path.stem, "source": "fetal", "label": "normal", "group": path.stem, "image": str(path), "masks": ""}
        got = read_all([row], data, models)[0]
        if got["gate_far"] and (got["state"] == "foreign" or not block):  # refused, or in warn mode flagged
            keep(FETAL[0], path, FETAL[1], CREDIT["fetal"])
            notice.append(f"fetal.png: {path.name}, read as {got['state']}")
            break
    else:
        raise SystemExit("no fetal image is refused or flagged")
    (out / "samples.json").write_text(json.dumps(listed, ensure_ascii=False, indent=1) + "\n")
    (out / "NOTICE.txt").write_text(
        "All CC BY 4.0, unchanged apart from the file name. *.mask.png: the data set's own lesion mask, padded to a square and resized to 256 pixels.\n"
        "breast-*.png: BrEaST, https://doi.org/10.7937/9wkk-q141\n"
        "bra-*.png: BUS-BRA, https://doi.org/10.5281/zenodo.8231412\n"
        "uclm-*.png: BUS-UCLM, https://doi.org/10.17632/7fvgj4jsp7.3\n"
        "fetal.png: HC18, https://doi.org/10.5281/zenodo.1327317\n\n" + "\n".join(notice) + "\n")


if __name__ == "__main__":
    option = lambda name, otherwise: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else otherwise
    data, web = Path(sys.argv[1]), Path(option("--web", ROOT / "web"))  # --web: a copy of the page, to try a setting
    samples(data, web)
    mode = json.loads((web / "models/gate.json").read_text())["mode"]
    (web / "measured.json").write_text(json.dumps({"tables": tables(ROOT / "audit", mode)}, ensure_ascii=False) + "\n")
