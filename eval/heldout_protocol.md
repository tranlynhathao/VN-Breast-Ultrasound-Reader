# Held-out scoring: one run, rules fixed beforehand

## Question

How well does exactly what the page serves read (a) new patients of the three hospitals it learned from and (b) a dataset it never saw (BrEaST, Poland)? Earlier figures were measured on eight sibling models, not on the served one.

## What was scored

753 images: test part 281 (BUS-BRA), 114 (BUSI), 102 (BUS-UCLM); BrEaST 256. No patient or lesion group and no copied image (likeness 0.8 or more) is shared with the development images; the highest likeness was 0.404 for the test part and 0.367 for BrEaST.

## Main figures, named beforehand

1. BrEaST: AUROC, benign against malignant, over every lesion image.
2. BrEaST: share of malignant images with a probability below the low cut point, among those given a probability (and among all).
3. Test part of the three hospitals: AUROC for each.

## Rules, written beforehand and applied in this order

| Step | Condition | Action | Result |
| --- | --- | --- | --- |
| 0. Image gate | Flags more than 10% of BrEaST | The gate warns instead of refusing | 12.5%: **applied** |
| 1. AUROC on BrEaST | Below 0.70: drop the probability. Below 0.775, or lower bound at or below 0.70: add a warning | | 0.820 (0.767 to 0.869): no change |
| 2. False reassurance | Upper bound of malignant-below-the-low-cut-point over 10%, on BrEaST or on the pooled test part | Stop saying "leans benign"; the low band reads "not sure" | BrEaST 5.4% (1.1 to 10.3): **applied**. Test 0.7% (0 to 2.3) |
| 3. "No clear lump" on malignant images | Over 10%, on BrEaST or the pooled test part | Say so in that sentence, with the figure | 6.1% and 2.9%: no change |
| 4. Cross-validation optimism | Upper bound of test AUROC below 0.901 (BUS-BRA) or 0.947 (BUSI) | Lead with the test figures and say so | 0.982 and 0.984: no change |

If step 2 had fewer than 36 malignant images given a probability, its bound counted as over 10%. All main and deciding figures are published whatever they are. No threshold was tuned, nothing was trained and nothing was scored again afterwards.

## Command

```bash
python scripts/score_heldout.py IMAGES AUDIT audit/heldout.json --parts test outside
```

The scorer checks every SHA-256 below before it reads an image, writes the per-image outputs before computing any figure, and refuses a second sealed run. Since the page changed afterwards (steps 0 and 2), today's files no longer match the table and the sealed run is refused, as intended.

## Incidents

- The first run (18:22) stopped before any figure or output file: one BUS-UCLM mask did not have the frame of its image. Counted by file size, without the model: 13 images of one patient group (9 without a lump, 4 benign, 0 malignant). The scorer was changed only to leave the Dice out for such images and to count them; every other figure still covers all 753 images. The change was reviewed before the second run. This departs from the rule "rerun only unchanged", decided with no result in hand.
- `audit/heldout.log.jsonl` is the log of both runs. After the runs, the local folder of the trained weights in it was replaced by `WEIGHTS/`; hashes and times are untouched.

## Files as they were at scoring

The scorer used was `eval/as_scored/score_heldout.py`. `AUDIT/` holds the data tables and `WEIGHTS/` the trained weights; neither is in the repository.

| File | SHA-256 at scoring | Copy |
| --- | --- | --- |
| `web/models/reader.onnx` | 60a0edf03409f43bc7f77bf03e08b796db32f6e9481dab8c60783492b59bec4a | unchanged |
| `web/models/gate.onnx` | 6eb12ed2d342266a85168cba0679defdcaa496838517a4bfda8176861f0d80e9 | unchanged |
| `web/models/model.json` | f63d025f075182eb05a875fb2af2fd1c2b7f68c0a9d206e8c5aa655ed4d43fb0 | unchanged |
| `web/models/gate.json` | f0f10f9381d6a44b5c66fa6f2107ee1bc9dcc7bb6cf6985ebbda8e683067aae6 | `eval/as_scored/gate.json` |
| `scripts/score_heldout.py` | c406609185be065a57b3de579e17b8f69bdda3050c004cd22c71d8351e42e3cd | `eval/as_scored/score_heldout.py` |
| `src/bus/reading.py` | 243b5bcbba21ee79d0e99eb9dfd120478374deece5a9c138f097497ed4531cca | `eval/as_scored/reading.py` |
| `src/bus/picture.py` | c4195205d679222587350901512fa4e566e57131269626ed7704858c380ab0f3 | unchanged |
| `src/bus/split.py` | a9a150375ef48bb79e9734a88b3b162c0547d85ea64f9dd9ae68a7c7bde40a65 | unchanged |
| `train/evaluate.py` | 1de9352e6efcc0eb05094144a787faf6aa564ead4ab6232853e2c9765fb29ac4 | unchanged |
| `web/lib/decide.js` | 8311da303f55e8f50cb2ccb52c9a8f27625dad7d42366f4d3f85b0150bd87cfd | `eval/as_scored/decide.js` |
| `web/lib/picture.js` | c74fc069dd07db71bd6d82f97f846fac0f508a32063880e071478d0d6ef67415 | unchanged |
| `web/app.js` | a070f869311255acecca8565f711d25050438303954fb33ada7fc76a99d1f2c6 | `eval/as_scored/app.js` |
| `AUDIT/split.csv` | f1ce5586fc1f79a59bdfc235bdfe23ce50b90df8831e7ec34d945e4fb4eb8a8f | outside the repository |
| `AUDIT/manifest.csv` | fcb432ece4b47296a9c1b125383cc4a62ec160336b1065868f7314b93127b21d | outside the repository |
| `AUDIT/pairs.csv` | 841b7b86006c70d3a0b0947071c2b0adab855f6535352363577a0a69ccfb5068 | outside the repository |
| `WEIGHTS/three-hospitals/seed-0/final-model/final/weights.pt` | b03e0f41b70f8873c81408ba143d1e6c8693a8eb5f4ccc2e5881cf323def04a3 | outside the repository |

## Versions

onnxruntime 1.32.0, numpy 2.5.5, Pillow 13.0.0, scikit-learn 1.10.0.
