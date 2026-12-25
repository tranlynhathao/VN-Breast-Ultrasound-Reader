# VN-Breast-Ultrasound-Reader

A second reader for breast ultrasound. It outlines a lump, gives a probability of malignancy, and says when it will not give one. Everything runs in the browser, so the image never leaves the machine. **A demonstration, not a diagnostic tool.**

**Live demo:** https://tranlynhathao.github.io/VN-Breast-Ultrasound-Reader/

<p align="center"><a href="https://tranlynhathao.github.io/VN-Breast-Ultrasound-Reader/"><img src="docs/img/demo.jpg" width="830" alt="The reader with a breast ultrasound image. Left, the list of images with the result of each. Middle, the image with three outlines of the same lump: the visitor\'s in yellow with its two measuring axes, the model\'s dashed in pink and the data set\'s dotted in blue. Right, the probability of malignancy on a scale that marks the range where the model is often wrong, the size of each outline, and how far each pair overlaps."></a></p>

The page lists every image with its result. An outline drawn by hand is measured and compared with the model's and, for the sample images, with the data set's own. To judge an image before seeing the model's opinion, switch on "Hide until I have answered". Results can be saved as CSV.

<p align="center"><img src="docs/diagrams/reading.svg" width="830" alt="The ultrasound image stays on the device and is turned into a 256 x 256 grayscale square. An image gate checks that it looks like a breast ultrasound, and a network outlines a lump and scores it. Rules calibrate the score and decide when to say nothing. The screen then shows leans malignant, not sure, or no score. It never calls a lump benign."></p>

## Results

### Held-out images, scored once

**A hospital the model never saw (BrEaST, Poland; 252 lesion images, 98 malignant, one image per patient):**

| Figure | Value (95% interval) |
| --- | --- |
| AUROC, benign against malignant | 0.820 (0.767 to 0.869) |
| Malignant images with a probability below the low cut point, of those given a probability | 5.4% (1.1 to 10.3%) |
| The same, of all malignant images | 5.1% (1.0 to 9.2%) |

**New patients of the three hospitals learned from:**

| Dataset | AUROC (95% interval) |
| --- | --- |
| BUS-BRA (Brazil) | 0.962 (0.935 to 0.982) |
| BUSI (Egypt) | 0.953 (0.909 to 0.984) |
| BUS-UCLM (Spain, 8 patient groups) | 0.938 (0.818 to 1.000) |

**The other figures fixed beforehand:**

| Figure | BrEaST | Three hospitals, new patients |
| --- | --- | --- |
| AUROC | 0.820 (0.767 to 0.869) | 0.954 (0.931 to 0.974) |
| Malignant below the low cut point, of those given a probability | 5.4% (1.1 to 10.3%) | 0.7% (0.0 to 2.3%) |
| Malignant images told "no clear lump" | 6.1% (2.0 to 11.2%) | 2.9% (0.0 to 7.5%) |
| Images flagged by the image gate | 12.5% | 0.2% |
| Lesion images outlined | 92.1% | 97.6% |
| Images without a lump still outlined | 25.0% | 13.2% |
| Dice | 0.768 (0.739 to 0.796) | 0.850 (0.827 to 0.870) |
| What the page says (images): high / low / in between / no outline / refused as colour | 104 / 52 / 73 / 23 / 4 | 146 / 157 / 118 / 76 / 0 |

- AUROC counts every lesion image, including those the page refuses to read or does not outline.
- Two things in the page were changed after scoring, both by rules written beforehand: the image gate now warns instead of refusing (it flagged more than 10% of BrEaST), and a low probability is no longer called "leans benign" (on BrEaST the upper bound of the share of malignant images below the cut point is over 10%).
- The first scoring run stopped before producing any figure, because 13 BUS-UCLM masks were drawn on a different frame from their images. The scorer was changed at that one place with no result in hand; Dice therefore leaves out 4 benign lesion images of one BUS-UCLM group.
- BUS-UCLM has only 8 patient groups here, so its intervals are very wide.

The protocol, the rules and what each one led to are in [`eval/heldout_protocol.md`](eval/heldout_protocol.md); every figure is in `audit/heldout.json`.

### Development figures

The figures below come from the images used for development, each scored by a model that did not learn from it: eight sibling models of the one in the page (five cross-validation folds and three with one hospital left out). The model in the page learned from all development images. There is one training run (one seed) per split. 95% intervals are bootstraps over patient or lesion groups and do not include run-to-run variation.

### Benign against malignant (AUROC)

| Dataset | Cross-validation | Hospital left out of training | Linear baseline, left out | Benign correctly excluded at 95% sensitivity, left out |
| --- | --- | --- | --- | --- |
| BUS-BRA (Brazil) | 0.901 (0.880 to 0.921) | 0.831 (0.804 to 0.857) | 0.735 | 31% |
| BUSI (Egypt) | 0.947 (0.919 to 0.971) | 0.875 (0.830 to 0.917) | 0.867 | 45% |
| BUS-UCLM (Spain, 27 patients) | 0.836 (0.721 to 0.909) | 0.842 (0.722 to 0.922) | 0.853 | 46% |

On an unseen hospital the network is clearly better than the baseline on BUS-BRA only (+0.096, 0.064 to 0.129). AUROC is computed over every lesion image, including those for which the page would show no score.

At the page's low cut point, cross-validation puts 5.0% of malignant images in the low band (BUS-BRA: 6.2%). The probability is calibrated on data in which 32.5% of lesion images are malignant, so it is not the risk of a person who walks into a clinic.

### Outline

Dice in cross-validation: 0.874 BUS-BRA, 0.759 BUSI, 0.731 BUS-UCLM.

The network often outlines something where there is no lump. The page therefore shows an outline only when the highest pixel probability reaches 0.988, a threshold chosen on cross-validation so that 95% of lesion images (all datasets together) keep their outline.

| Share of images with an outline | Lesion, cross-validation | No lesion, before → after | Lesion, left out | No lesion, left out, before → after |
| --- | --- | --- | --- | --- |
| BUS-BRA | 98.6% | no such images | 93.7% | no such images |
| BUSI | 90.8% | 62.5% → 22.3% | 92.8% | 75.0% → 44.6% |
| BUS-UCLM | 79.5% | 27.3% → 9.7% | 88.1% | 82.6% → 42.8% |

Intervals are in `audit/outline.json`. Because a lumpless image from an unseen hospital is still outlined more than 40% of the time, the page draws the outline dashed and says it may not be a lump. On BUS-UCLM the rule also hides many correct outlines.

### Image gate

Frozen ImageNet features of the image, cut to its lit region, are compared with those of breast ultrasound. The page warns when an image is unlike them and reads it anyway; only single-colour and colour images are refused. On the half of the unrelated images that played no part in setting it up, it flags 93.3% of fetal ultrasound (88.1 to 96.3%), 99.3% of everyday photographs, and all chest X-rays, noise and single-colour images. It wrongly flags 2.9% / 4.7% / 2.8% of BUS-BRA / BUSI / BUS-UCLM images when that hospital is not in its reference. The configuration was picked from several dozen while looking at these three figures, so they are optimistic.

## How scores were kept honest

- 331 of the 780 BUSI images have another view of the same lesion. Splitting by image instead of by group inflates the baseline from 0.919 to 0.949.
- 11 images have a copy with a different label and are not used.
- The held-out parts were scored once, through the same files and rules as the page.
- The held-out parts share no patient or lesion group and no copied image with the development images (counted, and checked by a test when the data is present).

## Limits

- Three hospitals. Another machine or scanning habit can break it. On an unseen hospital, catching 95% of malignant lumps means flagging more than half of the benign ones.
- A low probability does not mean benign, and the page does not say it does.
- Images without a lump are still outlined 43 to 45% of the time on an unseen hospital.
- One seed per split.
- BUS-BRA images carry calliper marks around the lump, which the model may use. Training adds random marks against this; the effect has not been measured.
- The sample images in the page come from the held-out images and were picked to show each thing the page can say. They say nothing about accuracy.
- No physical sizes: an uploaded image carries no scale.
- Not clinically validated.

## Run it

The page needs no build step:

```bash
node scripts/serve.mjs 8811        # then open http://127.0.0.1:8811/
pip install -r requirements.txt
make test                          # needs node
```

Train, measure and export:

```bash
python -m train.data IMAGES AUDIT CACHE.npz          # development images only
python -m train.run CACHE.npz RUNS --split cv0       # cv0..cv4, lo-bra, lo-busi, lo-uclm, final
python -m train.evaluate RUNS BASELINE.npz audit/results.json
python -m train.outline CACHE.npz RUNS FEATURES.npz audit/outline.json
python -m train.calibrate RUNS audit/outline.json web/models audit/calibration.json
python -m train.export reader RUNS/final/weights.pt web/models/reader.onnx CACHE.npz
python -m train.gate CACHE.npz NEGATIVES web/models audit/gate.json
python scripts/build_site.py DATA_DIR
```

Scoring and parity were run with onnxruntime 1.32.0, numpy 2.5.5, Pillow 13.0.0 and scikit-learn 1.10.0. `scripts/score_heldout.py` scores the held-out parts through the same files and rules as the page. `make release-check` fails while a stand-in model or no measurement is in place.

## Layout

| Path | What is there |
| --- | --- |
| `web/` | The page: rules in `web/lib/`, ONNX models, sample images |
| `src/bus/` | Data preparation, grouped split, the page's rules in Python |
| `train/` | Training, evaluation, calibration, gate, export |
| `audit/` | Measured results as JSON |
| `scripts/` | Data checks, page build, held-out scorer, browser checks |
| `eval/` | Held-out protocol, and the files as they were at scoring |
| `docs/diagrams/` | Source of the diagram |

## Sources and licences

Code: Apache 2.0.

- **[BUS-BRA](https://doi.org/10.5281/zenodo.8231412)** (CC BY 4.0), 1,875 images: development.
- **BUSI** (Al-Dhabyani et al., 2020), 780 images: development. Its licence has not been re-checked at the original source, and none of its images is in this repository.
- **[BUS-UCLM](https://doi.org/10.17632/7fvgj4jsp7.3)** (CC BY 4.0), 683 images: development.
- **[BrEaST](https://doi.org/10.7937/9wkk-q141)** (Pawłowska et al., CC BY 4.0), 256 images: scored once, at the end; one sample image.
- **[HC18](https://doi.org/10.5281/zenodo.1327317)** (CC BY 4.0): fetal ultrasound to test the gate, and one sample image.
- **Sample images** are unchanged apart from the file name; `*.mask.png` are the data sets' own lesion masks, resized; each is credited in the page and in `web/samples/NOTICE.txt`. No BUSI image is in this repository.
- **Models:** EfficientNet-B0 ImageNet weights (Apache 2.0). The baseline uses DINOv2-small (Apache 2.0).
- **Runtime, icons, font:** [ONNX Runtime Web](https://onnxruntime.ai/) (MIT), [Tabler Icons](https://tabler.io/icons) (MIT), Atkinson Hyperlegible Next (SIL OFL).
