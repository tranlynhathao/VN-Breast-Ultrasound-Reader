"""EfficientNet-B0 with a light decoder for the lesion outline and one number for malignancy.

The malignancy head reads the whole image and, separately, the features under the predicted outline.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import EfficientNetConfig, EfficientNetModel

ENCODER, REVISION = "google/efficientnet-b0", "3d8d75d0812b65064f0151b456f869c6344bf20c"
TAPS, CHANNELS, WIDTH = (1, 3, 5, 11, 16), (16, 24, 40, 112, 320), 64
MEAN, STD = 0.449, 0.226  # ImageNet statistics, averaged over the three colours


def encoder(pretrained: bool) -> EfficientNetModel:
    if pretrained:
        return EfficientNetModel.from_pretrained(ENCODER, revision=REVISION)
    return EfficientNetModel(EfficientNetConfig.from_pretrained(ENCODER, revision=REVISION))


def block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, a, 3, padding=1, groups=a, bias=False), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Reader(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = encoder(pretrained)
        self.side = nn.ModuleList(nn.Conv2d(c, WIDTH, 1) for c in CHANNELS)
        self.up = nn.ModuleList(block(WIDTH, WIDTH) for _ in CHANNELS[:-1])
        self.outline = nn.Conv2d(WIDTH, 1, 1)
        self.drop = nn.Dropout(0.3)
        self.grade = nn.Linear(1280 + WIDTH, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gray [B,1,H,W] in 0..1 to outline logits [B,1,H,W] and malignancy logits [B]."""
        out = self.encoder(((x - MEAN) / STD).expand(-1, 3, -1, -1), output_hidden_states=True)
        taps = [out.hidden_states[i] for i in TAPS]
        y = self.side[-1](taps[-1])
        for i in range(len(taps) - 2, -1, -1):
            y = self.up[i](self.side[i](taps[i]) + F.interpolate(y, size=taps[i].shape[-2:], mode="bilinear"))
        outline = self.outline(y)
        w = outline.sigmoid()
        inside = (y * w).sum((2, 3)) / (w.sum((2, 3)) + 1)
        score = self.grade(self.drop(torch.cat([out.last_hidden_state.mean((2, 3)), inside], 1)))[:, 0]
        return F.interpolate(outline, size=x.shape[-2:], mode="bilinear"), score
