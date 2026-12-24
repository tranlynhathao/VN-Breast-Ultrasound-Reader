"""python scripts/check_release.py: fails if the page is not fit to publish (stand-in model, missing files)."""

import json
import sys
from pathlib import Path

web = Path(__file__).resolve().parents[1] / "web"
model, gate = (json.loads((web / "models" / f).read_text()) for f in ("model.json", "gate.json"))
problems = []
if model["fake"] or (web / "models/fake.onnx").exists():
    problems.append("the stand-in model is still in web/models")
problems += [f"missing models/{m['file']}" for m in (model, gate) if not (web / "models" / m["file"]).exists()]
if not (web.parent / "audit/results.json").exists():
    problems.append("no measured results for the trained network")
if problems:
    sys.exit("NOT FOR RELEASE: " + "; ".join(problems))
print("fit for release")
