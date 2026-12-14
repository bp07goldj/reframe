"""Extra dithering for reFrame: tone curves, Knoll blue-noise pattern dithering,
and Atkinson / Stucki error diffusion.

Ported from tools/dither_compare.py, which is the reference implementation.

Numba compiles the per-pixel loops (about 0.1 s each on a Pi Zero 2 W instead
of 40-75 s in plain Python). Importing Numba takes a few seconds, so warm_up()
is called from a background thread and nothing on the shutter path waits for
it. Until it is ready, Knoll uses a slower vectorised NumPy version and the
error-diffusion extras are not made.
"""
import logging
import os
import threading

import numpy as np

BLUE_NOISE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "blue_noise_64.npy")

DEFAULT_TONE_CURVE = "lift_shadows_strong"
TONE_CURVES = ("none", "lift_shadows_gentle", "lift_shadows_strong", "s_curve_gentle", "s_curve_strong")

# (dx, dy, weight), divisor
KERNELS = {
    "atkinson": ([(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)], 8),
    "stucki": ([(1, 0, 8), (2, 0, 4),
                (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
                (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)], 42),
}

KNOLL_CANDIDATES = 16

numba_ready = threading.Event()
_compiled = {}
_lut_cache = {}
_lut_lock = threading.Lock()
_blue_noise = None


# ---------------------------------------------------------------------------
# Tone curves, applied after brightness/colour and just before dithering
# ---------------------------------------------------------------------------
def _curve_values(name):
    x = np.arange(256) / 255.0
    if name == "lift_shadows_gentle":
        y = x + 0.06 * x * (1 - x) ** 2 / (4 / 27)
    elif name == "lift_shadows_strong":
        y = x + 0.12 * x * (1 - x) ** 2 / (4 / 27)
    elif name == "s_curve_gentle":
        y = x - 0.04 * np.sin(2 * np.pi * x)
    elif name == "s_curve_strong":
        y = x - 0.08 * np.sin(2 * np.pi * x)
    else:
        return None
    return np.clip(np.round(y * 255), 0, 255).astype(np.uint8)


def apply_tone_curve(image, name):
    """Apply a named tone curve to an RGB PIL image ("none" returns it unchanged)."""
    lut = _curve_values(name)
    if lut is None:
        return image
    return image.point(list(lut) * 3)


def apply_grade(image, gains=(1, 1, 1), lift=0, black=0):
    """Colour grade for the dial's film looks, as one lookup table per channel:
    multiply each channel by its gain, crush everything below `black` to black,
    then raise black to `lift` (all on a 0-255 scale)."""
    x = np.arange(256, dtype=np.float32)
    lut = []
    for gain in gains:
        y = x * gain
        if black:
            y = (y - black) * 255.0 / (255 - black)
        if lift:
            y = lift + y * (255 - lift) / 255.0
        lut += list(np.clip(np.round(y), 0, 255).astype(np.uint8))
    return image.point(lut)


# ---------------------------------------------------------------------------
# Palette lookup tables
# ---------------------------------------------------------------------------
def _rgb_to_lab(rgb):
    c = rgb / 255.0
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = lin @ M.T
    xyz[:, 0] /= 0.95047
    xyz[:, 2] /= 1.08883
    f = np.where(xyz > 0.008856, np.cbrt(xyz), (903.3 * xyz + 16.0) / 116.0)
    lab = np.empty_like(xyz)
    lab[:, 0] = 116.0 * f[:, 1] - 16.0
    lab[:, 1] = 500.0 * (f[:, 0] - f[:, 1])
    lab[:, 2] = 200.0 * (f[:, 1] - f[:, 2])
    return lab


def _lut(pal, metric):
    """Nearest palette index for every 6-bit-per-channel RGB value (cached)."""
    key = (pal.tobytes(), metric)
    with _lut_lock:
        if key not in _lut_cache:
            v = np.arange(64, dtype=np.float32) * 4 + 2
            rr, gg, bb = np.meshgrid(v, v, v, indexing="ij")
            allrgb = np.stack([rr, gg, bb], -1).reshape(-1, 3)
            a, p = (_rgb_to_lab(allrgb), _rgb_to_lab(pal)) if metric == "lab" else (allrgb, pal)
            best = np.zeros(len(a), dtype=np.uint8)
            best_d = np.full(len(a), np.inf, dtype=np.float32)
            for i in range(len(p)):  # one colour at a time keeps memory low
                d = ((a - p[i]) ** 2).sum(-1)
                closer = d < best_d
                best[closer] = i
                best_d[closer] = d[closer]
            _lut_cache[key] = best
        return _lut_cache[key]


def _texture():
    global _blue_noise
    if _blue_noise is None:
        _blue_noise = np.load(BLUE_NOISE_PATH).astype(np.float32)
    return _blue_noise


# ---------------------------------------------------------------------------
# Per-pixel loops (compiled by Numba in warm_up())
# ---------------------------------------------------------------------------
def _diffuse(img, pal, lut, kdx, kdy, kw, serpentine, bits):
    h, w = img.shape[0], img.shape[1]
    buf = img.copy()
    out = np.zeros((h, w), dtype=np.uint8)
    shift = 8 - bits
    nk = kw.shape[0]
    for y in range(h):
        rev = serpentine and (y % 2 == 1)
        for i in range(w):
            x = w - 1 - i if rev else i
            step = -1 if rev else 1
            r = min(max(buf[y, x, 0], 0.0), 255.0)
            g = min(max(buf[y, x, 1], 0.0), 255.0)
            b = min(max(buf[y, x, 2], 0.0), 255.0)
            key = ((int(r) >> shift) << (2 * bits)) | ((int(g) >> shift) << bits) | (int(b) >> shift)
            idx = lut[key]
            out[y, x] = idx
            er = r - pal[idx, 0]
            eg = g - pal[idx, 1]
            eb = b - pal[idx, 2]
            for k in range(nk):
                yy = y + kdy[k]
                xx = x + kdx[k] * step  # mirror the kernel on reversed rows
                if yy < h and 0 <= xx < w:
                    f = kw[k]
                    buf[yy, xx, 0] += er * f
                    buf[yy, xx, 1] += eg * f
                    buf[yy, xx, 2] += eb * f
    return out


def _knoll_loop(img, pal, lut, order, tex, n):
    h, w = img.shape[0], img.shape[1]
    th, tw = tex.shape[0], tex.shape[1]
    npal = order.shape[0]
    out = np.zeros((h, w), dtype=np.uint8)
    counts = np.zeros(npal, dtype=np.int64)
    for y in range(h):
        for x in range(w):
            r = img[y, x, 0]
            g = img[y, x, 1]
            b = img[y, x, 2]
            er = np.float32(0.0)
            eg = np.float32(0.0)
            eb = np.float32(0.0)
            for i in range(n):
                qr = int(min(max(r + er, 0.0), 255.0)) >> 2
                qg = int(min(max(g + eg, 0.0), 255.0)) >> 2
                qb = int(min(max(b + eb, 0.0), 255.0)) >> 2
                idx = lut[(qr << 12) | (qg << 6) | qb]
                counts[idx] += 1
                er += r - pal[idx, 0]
                eg += g - pal[idx, 1]
                eb += b - pal[idx, 2]
            # The candidates sorted dark to light are runs of each palette
            # colour in `order`; walk them to the one the texture picks.
            pick = min(int(tex[y % th, x % tw] * n), n - 1)
            seen = 0
            for o in range(npal):
                c = order[o]
                seen += counts[c]
                if pick < seen:
                    out[y, x] = c
                    break
            for o in range(npal):
                counts[o] = 0
    return out


def _knoll_numpy(arr, pal, lut, luma, tex, n):
    """Vectorised fallback used until Numba is ready (about 3 s on the Pi)."""
    h, w = arr.shape[:2]
    err = np.zeros_like(arr)
    cand = np.empty((n, h, w), dtype=np.uint8)
    for i in range(n):
        q = np.clip(arr + err, 0, 255).astype(np.int32) >> 2
        idx = lut[(q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]]
        cand[i] = idx
        err += arr - pal[idx]
    cand = np.take_along_axis(cand, np.argsort(luma[cand], axis=0, kind="stable"), 0)
    tiled = np.tile(tex, ((h + tex.shape[0] - 1) // tex.shape[0], (w + tex.shape[1] - 1) // tex.shape[1]))[:h, :w]
    pick = np.minimum((tiled * n).astype(np.int64), n - 1)
    return np.take_along_axis(cand, pick[None], 0)[0]


def warm_up():
    """Import Numba and compile the loops. Call from a background thread.

    Returns True when the fast versions are ready. Safe to call more than once.
    """
    if numba_ready.is_set():
        return True
    try:
        from numba import njit
    except Exception as error:
        logging.info(f"Numba not available, dither extras disabled: {error}")
        return False
    try:
        # nogil lets the camera's own threads keep running while these work.
        _compiled["diffuse"] = njit(cache=True, nogil=True)(_diffuse)
        _compiled["knoll"] = njit(cache=True, nogil=True)(_knoll_loop)
        # Compile now (or load the on-disk cache) with a tiny image.
        pal = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.float32)
        tiny = np.zeros((2, 2, 3), dtype=np.float32)
        lut = np.zeros(64 ** 3, dtype=np.uint8)
        k = np.array([1], dtype=np.int64)
        _compiled["diffuse"](tiny, pal, lut, k, k, np.ones(1, dtype=np.float32), True, 6)
        _compiled["knoll"](tiny, pal, lut, np.arange(2, dtype=np.int64), np.zeros((2, 2), dtype=np.float32), 2)
        _texture()
    except Exception as error:
        logging.warning(f"Numba compile failed, dither extras disabled: {error}")
        _compiled.clear()
        return False
    numba_ready.set()
    return True


def preload(pal):
    """Build the colour lookup tables for this palette ahead of first use (~1 s)."""
    _lut(pal, "lab")
    _lut(pal, "rgb")


# ---------------------------------------------------------------------------
# Public entry points. image: RGB PIL image, already adjusted and curved.
# pal: (7, 3) float32 palette. Each returns palette indices (h, w) uint8.
# ---------------------------------------------------------------------------
def knoll(image, pal):
    """Thomas Knoll's pattern dithering with a blue-noise threshold texture.

    For each pixel it picks 16 palette colours whose average matches the
    pixel, sorts them dark to light, and the texture chooses one. Unlike
    plain ordered dithering it keeps the average colour, so this uneven
    palette doesn't shift hue.
    """
    arr = np.asarray(image, dtype=np.float32)
    lut = _lut(pal, "lab")
    luma = (pal @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).astype(np.float32)
    if numba_ready.is_set():
        order = np.argsort(luma, kind="stable").astype(np.int64)
        return _compiled["knoll"](arr, pal, lut, order, _texture(), KNOLL_CANDIDATES)
    return _knoll_numpy(arr, pal, lut, luma, _texture(), KNOLL_CANDIDATES)


def error_diffusion(image, pal, kernel):
    """Atkinson or Stucki error diffusion (serpentine). Needs warm_up() first."""
    if not numba_ready.is_set():
        raise RuntimeError("Numba is not ready")
    taps, div = KERNELS[kernel]
    kdx = np.array([t[0] for t in taps], dtype=np.int64)
    kdy = np.array([t[1] for t in taps], dtype=np.int64)
    kw = np.array([t[2] / div for t in taps], dtype=np.float32)
    arr = np.asarray(image, dtype=np.float32)
    return _compiled["diffuse"](arr, pal, _lut(pal, "rgb"), kdx, kdy, kw, True, 6)
