"""Image effects for reFrame's saved extras: vignette and three glitches.

Ported from tools/effects_compare.py, which is the reference implementation.
Each takes a 600x400 RGB PIL image (already adjusted and tone-curved, just
before dithering) and a NumPy random generator, and returns a new image.
"""
import zlib

import numpy as np
from PIL import Image

RGB_SPLIT_PX = 6            # how far red and blue are pulled apart (pixels)
PIXEL_SORT_LOW = 0.35       # only sort runs brighter than this (0-1)
PIXEL_SORT_HIGH = 0.92      # ...and darker than this (0-1)
STRIPS_COUNT = 14           # number of shifted bands
STRIPS_MAX_SHIFT = 60       # furthest a band can slide (pixels)
VIGNETTE_STRENGTH = 0.8     # 0 = none, 1 = black corners


def _luma(arr):
    return (arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722) / 255.0


def _shift(channel, dx):
    """Slide a channel sideways, repeating the edge pixels rather than wrapping."""
    out = np.roll(channel, dx, axis=1)
    if dx > 0:
        out[:, :dx] = channel[:, :1]
    elif dx < 0:
        out[:, dx:] = channel[:, -1:]
    return out


def rgb_split(img, rng):
    a = np.asarray(img).copy()
    a[..., 0] = _shift(a[..., 0], -RGB_SPLIT_PX)
    a[..., 2] = _shift(a[..., 2], RGB_SPLIT_PX)
    return Image.fromarray(a)


def pixel_sort(img, rng):
    a = np.asarray(img).copy()
    lum = _luma(a.astype(np.float32))
    mask = (lum > PIXEL_SORT_LOW) & (lum < PIXEL_SORT_HIGH)
    for y in range(a.shape[0]):
        row, m, l = a[y], mask[y], lum[y]
        # find each continuous run of qualifying pixels and sort it
        edges = np.flatnonzero(np.diff(np.concatenate(([0], m.astype(np.int8), [0]))))
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start > 3:
                order = np.argsort(l[start:end], kind="stable")
                row[start:end] = row[start:end][order]
    return Image.fromarray(a)


def shifted_strips(img, rng):
    a = np.asarray(img).copy()
    h = a.shape[0]
    for _ in range(STRIPS_COUNT):
        band = int(rng.integers(3, 28))
        y = int(rng.integers(0, h - band))
        dx = int(rng.integers(-STRIPS_MAX_SHIFT, STRIPS_MAX_SHIFT + 1))
        seg = a[y:y + band].copy()
        for c in range(3):
            seg[..., c] = _shift(seg[..., c], dx)
        if rng.random() < 0.3:  # occasionally swap colour channels too
            seg = seg[..., rng.permutation(3)]
        a[y:y + band] = seg
    return Image.fromarray(a)


def vignette(img, rng):
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    # distance from centre, 0 in the middle, 1 at the corners
    d = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / np.sqrt(2)
    fall = 1.0 - VIGNETTE_STRENGTH * np.clip((d - 0.25) / 0.75, 0, 1) ** 1.5
    return Image.fromarray(np.clip(a * fall[..., None], 0, 255).astype(np.uint8))


# Saved file suffix -> effect
EFFECTS = {
    "vignette": vignette,
    "rgb_split": rgb_split,
    "pixel_sort": pixel_sort,
    "strips": shifted_strips,
}


def apply(name, img, photo_id):
    """Apply one effect. Its randomness is fixed per photo, so remaking a
    photo's extras gives the same glitch."""
    rng = np.random.default_rng([zlib.crc32(photo_id.encode()), zlib.crc32(name.encode())])
    return EFFECTS[name](img, rng)
