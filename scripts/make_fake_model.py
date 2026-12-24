"""python scripts/make_fake_model.py web/models: a stand-in with the same inputs and outputs, to build the page before
training. It is NOT a model: the outline is just the dark pixels near the middle, the score just the contrast."""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "src")]
from bus.picture import SMALLEST  # noqa: E402
from train.export import export  # noqa: E402


class Fake(nn.Module):
    def forward(self, x):
        soft = F.avg_pool2d(x, 15, stride=1, padding=7)
        ramp = torch.linspace(-1, 1, x.shape[-1])
        window = torch.sigmoid((0.45 - (ramp[None, :] ** 2 + ramp[:, None] ** 2).sqrt()) * 20)
        dark = torch.sigmoid((soft.mean() * 0.7 - soft) * 40)
        return dark * window, (x.std() * 12 - 2.5).reshape(1)


models = Path(sys.argv[1])
export(Fake(), models / "fake.onnx", ("outline", "logit"))
(models / "model.json").write_text(json.dumps({"file": "fake.onnx", "fake": True, "scale": 1, "shift": 0, "low": 0.15, "high": 0.6, "outline": 0.5, "smallest": SMALLEST, "lesion": {"weights": {}, "shift": 0, "at_least": -1}, "unseen_normals_outlined": 1}, indent=1) + "\n")
