"""The one way an image becomes model input. web/lib/picture.js does the same; tests compare the two."""

from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 256  # what the networks see
ROOMY = 320  # training crops come from this larger copy
# Smallest share of the frame that counts as an outline: just under the smallest real lesion of the open data
# (0.114% of the 256 square, BUS-UCLM; 2,356 lesion images).
SMALLEST = 0.001
# A picture whose gray levels spread less than this (standard deviation, 0..255) is refused as flat. The flattest open
# breast image measures 17.7; a single colour measures 0.
FLAT = 8
# The gate (only the gate) first cuts to the lit region: rows and columns where more than BUSY of the pixels are above LIT.
LIT, BUSY, NARROW = 0.04, 0.05, 16


def square(im: Image.Image, side: int) -> np.ndarray:
    """Gray, black padding to a square, then an antialiased bilinear resize."""
    im = im.convert("L")
    n = max(im.size)
    canvas = Image.new("L", (n, n), 0)
    canvas.paste(im, ((n - im.width) // 2, (n - im.height) // 2))
    return np.array(canvas.resize((side, side), Image.Resampling.BILINEAR))


def stretch(x: np.ndarray, side: int) -> np.ndarray:
    """Plain bilinear resize of a float image to side x side, pixel centres aligned (no antialiasing)."""
    for axis in (0, 1):
        n = x.shape[axis]
        at = np.maximum((np.arange(side) + 0.5) * (n / side) - 0.5, 0)
        a = np.minimum(at.astype(int), n - 1)
        w = (at - a).astype(np.float32)
        w = w[:, None] if axis == 0 else w[None, :]
        x = np.take(x, a, axis) * (1 - w) + np.take(x, np.minimum(a + 1, n - 1), axis) * w
    return x


def trim(small: np.ndarray) -> np.ndarray:
    """What the gate sees: the square gray image cut to its lit region and stretched back, float 0..1."""
    x = small.astype(np.float32) / 255
    on = x > LIT
    ys, xs = np.flatnonzero(on.mean(1) > BUSY), np.flatnonzero(on.mean(0) > BUSY)
    if len(ys) > NARROW and len(xs) > NARROW:
        x = x[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
    return stretch(x, small.shape[0])


def lesion(paths: list[Path], size: tuple[int, int]) -> Image.Image:
    """Union of the mask files. Any colour counts: one dataset paints the class as red or green."""
    union = np.zeros((size[1], size[0]), bool)
    for p in paths:
        with Image.open(p) as m:
            union |= np.array(m.convert("RGB")).max(2) > 127
    return Image.fromarray(union.astype(np.uint8) * 255)
