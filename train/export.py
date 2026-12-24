"""python -m train.export reader WEIGHTS.pt web/models/reader.onnx: a trained network to ONNX, checked against torch.

Input: gray [1,1,256,256] in 0..1. Outputs: outline probability [1,1,256,256] and the raw malignancy logit [1].
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from bus.picture import SIDE
from train.model import Reader


class Served(nn.Module):
    def __init__(self, reader: nn.Module):
        super().__init__()
        self.reader = reader

    def forward(self, x):
        outline, score = self.reader(x)
        return outline.sigmoid(), score


def compare(module: nn.Module, out: Path, outputs: tuple[str, ...], pictures: np.ndarray) -> dict[str, float]:
    """Largest absolute difference between torch and ONNX Runtime, one picture at a time."""
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = dict.fromkeys(outputs, 0.0)
    for picture in pictures:
        x = picture[None, None].astype(np.float32)
        with torch.inference_mode():
            want = module(torch.from_numpy(x))
        want = want if isinstance(want, tuple) else (want,)
        for name, a, b in zip(outputs, want, session.run(None, {"picture": x})):
            worst[name] = max(worst[name], float(np.abs(a.numpy() - b).max()))
    return worst


def export(module: nn.Module, out: Path, outputs: tuple[str, ...]) -> None:
    """One self-contained file, then the same numbers from ONNX Runtime as from torch or it is an error."""
    module.eval()
    x = torch.rand(1, 1, SIDE, SIDE, generator=torch.Generator().manual_seed(0))
    out.parent.mkdir(parents=True, exist_ok=True)
    program = torch.onnx.export(module, (x,), dynamo=True, input_names=["picture"], output_names=list(outputs), opset_version=18, verbose=False)
    program.save(out, external_data=False)
    with torch.inference_mode():
        want = module(x)
    want = want if isinstance(want, tuple) else (want,)
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"picture": x.numpy()})
    for name, a, b in zip(outputs, want, got):
        worst = float(np.abs(a.numpy() - b).max())
        assert worst < 1e-3 * max(1.0, float(a.abs().max())), f"{name} differs by {worst}"
    print(out, round(out.stat().st_size / 1e6, 1), "MB")


def load(weights: Path) -> Reader:
    model = Reader(pretrained=False)
    s = torch.load(weights, map_location="cpu", weights_only=True)
    assert s["finished"] and s["settings"]["split"] == "final", "only the finished final run goes to the page"
    model.load_state_dict(s["model"])
    return model


if __name__ == "__main__":
    assert sys.argv[1] == "reader"
    served, out = Served(load(Path(sys.argv[2]))), Path(sys.argv[3])
    export(served, out, ("outline", "logit"))
    if len(sys.argv) > 4:  # CACHE.npz: the same check on real images, written down
        real = np.load(sys.argv[4])["small"][:: 30].astype(np.float32) / 255
        report = {"images": len(real), "largest_absolute_difference": compare(served, out, ("outline", "logit"), real)}
        (Path(__file__).resolve().parents[1] / "audit/export.json").write_text(json.dumps(report, indent=1) + "\n")
        print(report)
