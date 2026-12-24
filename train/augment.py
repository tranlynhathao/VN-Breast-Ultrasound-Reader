"""Batch augmentations on the GPU, aimed at what differs between ultrasound machines and hospitals.

framing and zoom (probe, depth setting) · gamma and contrast (dynamic range) · gain by depth (TGC) · blur and sharpening
(focus, post-processing) · speckle and noise · low-frequency spectrum (overall tone of a machine) · burned-in marks.
"""

import math

import torch
import torch.nn.functional as F

from bus.picture import SIDE


def augment(x: torch.Tensor, mask: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """x and mask are [B,1,R,R] in 0..1; returns [B,1,SIDE,SIDE]. g is a CPU generator, so a step can be replayed."""
    b, device = len(x), x.device

    def u(lo: float, hi: float) -> torch.Tensor:
        return (torch.rand(b, generator=g) * (hi - lo) + lo).to(device)

    def some(p: float) -> torch.Tensor:
        return (torch.rand(b, generator=g) < p).to(device)[:, None, None, None]

    angle, zoom, aspect = u(-12, 12) * math.pi / 180, u(math.log(0.7), math.log(1.5)).exp(), u(math.log(0.8), math.log(1.25)).exp()
    flip = torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 0, 1] = angle.cos() / zoom * aspect.sqrt() * flip, -angle.sin() / zoom
    theta[:, 1, 0], theta[:, 1, 1] = angle.sin() / zoom * flip, angle.cos() / zoom / aspect.sqrt()
    theta[:, 0, 2], theta[:, 1, 2] = u(-0.15, 0.15), u(-0.15, 0.15)
    grid = F.affine_grid(theta, [b, 1, SIDE, SIDE], align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    mask = (F.grid_sample(mask, grid, align_corners=False) > 0.5).float()
    seen = F.grid_sample(torch.ones(b, 1, 8, 8, device=device), grid, mode="nearest", align_corners=False)

    spectrum = torch.fft.rfft2(x)
    fy = torch.fft.fftfreq(SIDE, device=device).abs()[:, None]
    fx = torch.fft.rfftfreq(SIDE, device=device)[None]
    low = (torch.maximum(fy, fx) <= 4 / SIDE)[None, None]
    gain = (torch.rand(spectrum.shape, generator=g).to(device) * 0.8 + 0.6)
    x = torch.where(some(0.5), torch.fft.irfft2(torch.where(low, spectrum * gain, spectrum), s=(SIDE, SIDE)), x).clamp(0, 1)

    depth = torch.linspace(-0.5, 0.5, SIDE, device=device)[None, None, :, None]
    x = x * (1 + some(0.5) * u(-0.6, 0.6)[:, None, None, None] * depth)
    x = x.clamp(0, 1) ** u(math.log(0.6), math.log(1.6)).exp()[:, None, None, None]
    x = (x - 0.3) * u(0.7, 1.35)[:, None, None, None] + 0.3 + u(-0.08, 0.08)[:, None, None, None]

    k = torch.tensor([1.0, 4, 6, 4, 1], device=device) / 16
    soft = F.conv2d(F.conv2d(x, k.view(1, 1, 1, 5), padding=(0, 2)), k.view(1, 1, 5, 1), padding=(2, 0))
    x = x + (some(0.25).float() * u(0, 1.5)[:, None, None, None]) * (x - soft)
    x = torch.where(some(0.2), soft, x)
    coarse = F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True)
    x = torch.where(some(0.2), F.interpolate(coarse, size=(SIDE, SIDE), mode="bilinear"), x)

    speckle = F.interpolate(torch.randn(b, 1, SIDE // 2, SIDE // 2, generator=g).to(device), size=(SIDE, SIDE), mode="bilinear")
    x = x * (1 + some(0.5) * u(0, 0.25)[:, None, None, None] * speckle)
    x = x + some(0.3) * u(0, 0.05)[:, None, None, None] * torch.randn(x.shape, generator=g).to(device)

    # Small bright crosses like callipers, anywhere: a mark must not tell the class.
    at = (torch.rand(b, 4, 2, generator=g) * (SIDE - 8) + 4).long().tolist()
    marked = (torch.rand(b, generator=g) < 0.15).tolist()
    for i, on in enumerate(marked):
        if on:
            for row, col in at[i]:
                x[i, 0, row, col - 3 : col + 4] = 1
                x[i, 0, row - 3 : row + 4, col] = 1
    return x.clamp(0, 1) * seen, mask
