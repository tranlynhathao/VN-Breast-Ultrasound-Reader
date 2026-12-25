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

NAMES = {"bra": "BUS-BRA (Brazil)", "busi": "BUSI (Ai Cập)", "uclm": "BUS-UCLM (Tây Ban Nha)"}
CREDIT = {
    "breast": "BrEaST, Pawłowska và cộng sự, CC BY 4.0, doi:10.7937/9wkk-q141.",
    "bra": "BUS-BRA, Gómez-Flores và cộng sự, CC BY 4.0, doi:10.5281/zenodo.8231412.",
    "uclm": "BUS-UCLM, Vallez và cộng sự, CC BY 4.0, doi:10.17632/7fvgj4jsp7.3.",
    "fetal": "HC18, van den Heuvel và cộng sự, CC BY 4.0, doi:10.5281/zenodo.1327317.",
}
HELD = "Ảnh giữ kín, model không học; được chọn để minh họa."
# file, part, dataset, label in the dataset, what the page says about it, name on the page
WANT = (
    ("bra-low", "test", "bra", "benign", "unsure_low", "Mẫu xác suất thấp"),
    ("breast-high", "outside", "breast", "malignant", "high", "Mẫu xác suất cao, từ bệnh viện lạ (nhãn bộ dữ liệu: ác tính)"),
    ("bra-middle", "test", "bra", "benign", "unsure", "Mẫu xác suất ở khoảng giữa"),
    ("uclm-normal", "test", "uclm", "normal", "none", "Mẫu không có u theo nhãn của bộ dữ liệu"),
)
FETAL = ("fetal", "Mẫu ảnh lạ: siêu âm đầu thai nhi, không phải vú")


def vi(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def percent(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def span(v: float, interval: list, show=vi) -> str:
    return f"{show(v)} ({show(interval[0])} đến {show(interval[1])})"


def wilson(share: float, n: int) -> list[float]:
    z = 1.96
    middle, half = share + z * z / (2 * n), z * (share * (1 - share) / n + z * z / (4 * n * n)) ** 0.5
    return [max(0.0, (middle - half) / (1 + z * z / n)), min(1.0, (middle + half) / (1 + z * z / n))]


def tables(audit: Path, mode: str) -> list[dict]:
    """mode is the gate mode being served (web/models/gate.json), which need not be the one the study ended with."""
    r, base, gate, outline = (json.loads((audit / f"{f}.json").read_text()) for f in ("results", "linear", "gate", "outline"))
    cv, lo = r["cross_validation"], r["hospital_left_out"]
    out = [{"title": "Phân biệt lành và ác (AUROC, khoảng tin cậy 95%). Một lần huấn luyện cho mỗi phần chia (một hạt giống).",
            "head": ["Bộ", "Chấm chéo theo bệnh nhân", "Khi không học bộ đó", "Mốc đơn giản khi không học bộ đó"],
            "rows": [[NAMES[s], span(cv[s]["auroc"], cv[s]["interval"]), span(lo[s]["auroc"], lo[s]["interval"]), vi(base[s]["hospital_left_out"])] for s in NAMES]},
           {"title": "Ở bệnh viện chưa từng học: đặt ngưỡng bắt 95% ca ác tính thì chỉ loại đúng chừng này ca lành. Độ trùng đường khoanh (Dice) khi chấm chéo.",
            "head": ["Bộ", "Ca lành loại đúng", "Dice (khoảng 95%)"],
            "rows": [[NAMES[s], percent(lo[s]["specificity_at_95"]), span(cv[s]["dice"], cv[s]["dice_interval"])] for s in NAMES]}]
    out = held_out(json.loads((audit / "heldout.json").read_text()), mode) + out
    after = outline["after"]

    def cell(v: dict, kind: str) -> str:
        return "bộ không có ảnh loại này" if v[f"{kind}_outlined"] is None else span(v[f"{kind}_outlined"], v[f"{kind}_interval"], percent)

    for part, title in (("cross_validation", "chấm chéo"), ("hospital_left_out", "khi không học bộ đó")):
        out.append({"title": f"Đường khoanh được hiện, {title}. Cột đầu càng cao càng tốt, cột sau càng thấp càng tốt.",
                    "head": ["Bộ", "Ảnh có u được khoanh", "Ảnh không có u vẫn bị khoanh"],
                    "rows": [[NAMES[s], cell(after[part][s], "lesion"), cell(after[part][s], "normal")] for s in NAMES]})
    kinds = {"natural": "Ảnh đời thường (Imagenette)", "xray": "X-quang ngực", "fetal": "Siêu âm thai (HC18)", "noise": "Nhiễu ngẫu nhiên", "flat": "Ảnh một màu"}
    block = mode == "block"
    does, done = ("chặn", "Bị chặn") if block else ("cảnh báo", "Bị cảnh báo")
    note = "" if block else " Cửa đang ở chế độ cảnh báo: ảnh bị cảnh báo vẫn được đọc; chỉ ảnh gần như một màu bị từ chối."
    out.append({"title": f"Ảnh không phải siêu âm vú bị {does}, đo trên nửa không dùng để chọn cửa. Càng cao càng tốt.{note}", "head": ["Loại ảnh lạ", "Số ảnh", f"{done} đúng (khoảng 95%)"],
                "rows": [[kinds.get(k, k), v["images"], span(v["share"], wilson(v["share"], v["images"]), percent)] for k, v in gate["refused"].items()]})
    out.append({"title": f"Ảnh siêu âm vú bị {does} nhầm, ở bệnh viện không có trong tham chiếu. Càng thấp càng tốt. Cấu hình cửa được chọn khi nhìn chính ba số này, nên chúng lạc quan.",
                "head": ["Bệnh viện", "Số ảnh", f"{done} nhầm (khoảng 95%)"],
                "rows": [[NAMES[s], v["images"], span(v["wrongly_refused"], wilson(v["wrongly_refused"], v["images"]), percent)] for s, v in gate["hospital_not_in_reference"].items()]})
    return out


def shown(f: dict | None, show=percent) -> str:
    return "không đo được" if f is None else span(f["value"], f["interval"], show)


def states(counts: dict) -> str:
    names = {"high": "xác suất cao", "unsure_low": "xác suất thấp", "low": "xác suất thấp", "unsure": "ở giữa", "none": "không khoanh",
             "colour": "từ chối vì ảnh màu", "flat": "từ chối vì một màu", "foreign": "từ chối là ảnh lạ"}
    return ", ".join(f"{names[k]} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))


def held_out(result: dict, mode: str) -> list[dict]:
    """The three figures named in advance and those that decided the rules, whatever they turned out to be.

    Scored while "xác suất thấp" was still called "leaning benign"; the images below the low cut point are the same ones.
    """
    outside, test = result["outside"]["all"], result["test"]
    both = (outside, test["all"])
    low = "Ảnh ác có xác suất dưới ngưỡng thấp"
    main = [["BrEaST (Ba Lan, bệnh viện lạ): AUROC", shown(outside["auroc"], vi)],
            [f"BrEaST: {low.lower()}, trên ảnh ác được cho xác suất", shown(outside[mode]["malignant_low_of_concluded"])],
            [f"BrEaST: {low.lower()}, trên mọi ảnh ác", shown(outside[mode]["malignant_low_of_all"])]]
    main += [[f"Bệnh nhân mới, {NAMES[s]}: AUROC", shown(test[s]["auroc"], vi)] for s in NAMES if s in test]
    other = [["AUROC", *(shown(p["auroc"], vi) for p in both)],
             [f"{low} (trên ảnh được cho xác suất)", *(shown(p[mode]["malignant_low_of_concluded"]) for p in both)],
             ["Ảnh ác nhận câu “không thấy khối u đủ rõ”", *(shown(p[mode]["malignant_told_no_lump"]) for p in both)],
             ["Ảnh bị cửa ảnh lạ gắn cờ", *(percent(p["flagged_by_gate"]) for p in both)],
             ["Ảnh có u được khoanh", *(percent(p["lesion_images_outlined"]) for p in both)],
             ["Ảnh không có u vẫn bị khoanh", *(percent(p["normal_images_outlined"]) for p in both)],
             ["Dice", *(shown(p["dice"], vi) for p in both)],
             ["Trang nói gì (số ảnh)", *(states(p[mode]["page_states"]) for p in both)]]
    notes = [
        "AUROC tính trên mọi ảnh có u, kể cả ảnh trang từ chối đọc.",
        f"BrEaST có {outside['lesion_images']} ảnh có u, mỗi bệnh nhân một ảnh. BUS-UCLM trong phần này chỉ có {test['uclm']['groups']} nhóm bệnh nhân, nên khoảng rất rộng.",
        f"Sau khi chấm, trang đổi hai điều theo luật viết từ trước: cửa ảnh lạ chuyển từ chặn sang cảnh báo (gắn cờ {percent(outside['flagged_by_gate'])} ảnh BrEaST, quá mức 10%), "
        f"và xác suất thấp không còn được gọi là một kết luận (cận trên tỉ lệ ảnh ác dưới ngưỡng ở BrEaST là {percent(outside[mode]['malignant_low_of_concluded']['interval'][1])}).",
        "Lần chấm đầu dừng trước khi có số nào vì 13 ảnh BUS-UCLM có mặt nạ khác khung; script được sửa đúng chỗ đó khi chưa có kết quả.",
        f"Vì vậy Dice thiếu {test['all']['lesion_images_without_dice']} ảnh có u lành của một nhóm BUS-UCLM.",
    ]
    return [{"title": "Ảnh giữ kín, model không học, chấm một lần (khoảng tin cậy 95%). Bộ bệnh viện lạ đứng trước.", "head": ["Số chính", "Kết quả"], "rows": main},
            {"title": "Các số quyết định và số đi kèm.", "head": ["Số đo", "BrEaST", "Ba bệnh viện đã học, bệnh nhân mới"], "rows": other, "notes": notes}]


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
