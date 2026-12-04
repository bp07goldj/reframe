#!/usr/bin/env python3
"""
reFrame dither comparison
=========================

Takes your original reFrame photos and dithers each one with several methods,
then lays them out side by side on one contact sheet per photo.

The first two methods reproduce your camera's current behaviour exactly
(copied from reframe.py), so they act as the baseline. Everything else is new.

    1. Original (after your brightness/colour adjustments) - the target
    2. Current camera: Floyd-Steinberg (Pillow)
    3. Current camera: Ordered (Bayer 2x2, your settings.json default)
    4. Floyd-Steinberg, serpentine
    5. Atkinson
    6. Stucki
    7. Jarvis-Judice-Ninke
    8. Blue noise (Knoll pattern dithering)
    9. Floyd-Steinberg + perceptual (Lab) colour matching

Only one thing changes between neighbouring methods where possible, so you can
tell what each difference is actually doing:
  - 2 vs 4: Pillow's raster scan vs a serpentine (back-and-forth) scan
  - 4-7:    same matching, different error-spreading patterns
  - 3 vs 8: both ordered (no error carried between pixels). 3 is the camera's
            method, which shifts colours badly on this uneven 6-colour palette;
            8 uses Knoll's palette-aware method with a blue-noise texture,
            which keeps colours accurate
  - 4 vs 9: same kernel, RGB vs perceptual colour matching

Usage (on your Mac):
    pip install pillow numpy                # only needed once
    python3 dither_compare.py               # uses ~/Desktop/test-reframe
    python3 dither_compare.py /some/folder --brightness 1.0 --colour 1.2 --saturation 0.6
    python3 dither_compare.py --lab         # run kernels 4-7 with Lab matching too
    python3 dither_compare.py --bayer 4     # match a camera set to Bayer 4 (2, 4 or 8)
    python3 dither_compare.py --curves      # extra sheet: tone curves before dithering

Output goes in a "comparisons" folder inside the photo folder.
View the sheets at 100% zoom (Preview: View > Actual Size, or Cmd-0) - dither
patterns look completely different when scaled.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont


# ---------------------------------------------------------------------------
# Copied from reframe.py so the comparison matches the camera exactly
# ---------------------------------------------------------------------------
DISPLAY_IMAGE_SIZE = (600, 400)

DESATURATED_PALETTE = [
    [0, 0, 0], [255, 255, 255], [0, 255, 0],
    [0, 0, 255], [255, 0, 0], [255, 255, 0],
]
SATURATED_PALETTE = [
    [57, 48, 57], [255, 255, 255], [40, 91, 58],
    [0, 128, 255], [156, 72, 75], [208, 190, 71],
]
COLOR_INDICES = [0, 1, 5, 4, 0, 3, 2]  # black, white, yellow, red, black, blue, green

BAYER = {
    2: np.array([[0, 2], [3, 1]], dtype=np.float32) / 4.0,
    4: np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                 [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0,
    8: np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                 [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                 [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                 [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]],
                dtype=np.float32) / 64.0,
}


def blended_palette(saturation):
    """reframe.py palette_blend(): the 7 colours the dither actually picks from."""
    pal = []
    for i in COLOR_INDICES:
        s = [c * saturation for c in SATURATED_PALETTE[i]]
        d = [c * (1.0 - saturation) for c in DESATURATED_PALETTE[i]]
        pal.append([int(s[k] + d[k]) for k in range(3)])
    return np.array(pal, dtype=np.float32)


def prepare(path, brightness, colour):
    """Load, reduce to 600x400 and adjust, exactly as reframe.py does."""
    img = Image.open(path).convert("RGB")
    w, h = DISPLAY_IMAGE_SIZE
    if img.size == (w * 2, h * 2):
        img = img.reduce(2)  # the camera's own path for its 1200x800 captures
    else:
        # Not a reFrame capture: centre-crop to 3:2 first so it isn't squashed.
        # (The camera itself would stretch it; this is the only deviation.)
        iw, ih = img.size
        target = w / h
        if iw / ih > target:
            nw = int(ih * target)
            img = img.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = int(iw / target)
            img = img.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
        img = img.resize(DISPLAY_IMAGE_SIZE, Image.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(brightness)
    img = ImageEnhance.Color(img).enhance(colour)
    return img


# ---------------------------------------------------------------------------
# Colour matching: lookup tables from quantised RGB to nearest palette entry
# ---------------------------------------------------------------------------
def rgb_to_lab(rgb):
    """(N,3) sRGB 0-255 -> CIELAB (same maths as reframe.py)."""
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


def build_lut(pal, bits, metric):
    """Nearest palette index for every quantised RGB value."""
    levels = 1 << bits
    step = 256 // levels
    v = np.arange(levels, dtype=np.float32) * step + step // 2
    rr, gg, bb = np.meshgrid(v, v, v, indexing="ij")
    allrgb = np.stack([rr, gg, bb], -1).reshape(-1, 3)
    if metric == "lab":
        a, p = rgb_to_lab(allrgb), rgb_to_lab(pal)
    else:
        a, p = allrgb, pal
    d = ((a[:, None, :] - p[None, :, :]) ** 2).sum(-1)
    return np.argmin(d, axis=1).astype(np.uint8)


# ---------------------------------------------------------------------------
# Error diffusion
# ---------------------------------------------------------------------------
# (dx, dy, weight), divisor
KERNELS = {
    "floyd_steinberg": ([(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)], 16),
    "atkinson": ([(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)], 8),
    "stucki": ([(1, 0, 8), (2, 0, 4),
                (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
                (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)], 42),
    "jarvis": ([(1, 0, 7), (2, 0, 5),
                (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
                (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1)], 48),
}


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


def diffuse(img, pal, kernel, metric="rgb", serpentine=True, bits=6):
    taps, div = KERNELS[kernel]
    kdx = np.array([t[0] for t in taps], dtype=np.int64)
    kdy = np.array([t[1] for t in taps], dtype=np.int64)
    kw = np.array([t[2] / div for t in taps], dtype=np.float32)
    lut = build_lut(pal, bits, metric)
    arr = np.asarray(img, dtype=np.float32)
    return _diffuse(arr, pal, lut, kdx, kdy, kw, serpentine, bits)


# ---------------------------------------------------------------------------
# Ordered dithering (reframe.py method) with a swappable threshold texture
# ---------------------------------------------------------------------------
def tile_to(texture, h, w):
    th, tw = texture.shape
    return np.tile(texture, ((h + th - 1) // th, (w + tw - 1) // tw))[:h, :w]


def ordered(img, pal, texture, threshold_scale=1.0):
    """reframe.py apply_ordered_dithering(), with a swappable threshold texture."""
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    tiled = tile_to(texture, h, w)
    thresholds = np.array([np.max(np.diff(np.sort(pal[:, c]))) for c in range(3)],
                          dtype=np.float32) * threshold_scale
    noisy = np.clip(arr + (tiled[..., None] - 0.5) * thresholds, 0, 255)
    q = np.clip((noisy / 8).astype(np.int32), 0, 31)
    keys = (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
    return build_lut(pal, 5, "lab")[keys]


def knoll(img, pal, texture, n=16, multiplier=1.0):
    """Thomas Knoll's pattern dithering - a palette-aware ordered dither.

    For each pixel it builds a list of n palette colours whose average equals the
    pixel's colour (each pick corrects the running error of the earlier ones),
    sorts them dark to light, then the threshold texture chooses which to show.
    Unlike plain ordered dithering, the average colour is preserved, so uneven
    palettes like Spectra 6 don't shift hue.
    """
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape[:2]
    lut = build_lut(pal, 6, "lab")
    err = np.zeros_like(arr)
    cand = np.empty((n, h, w), dtype=np.uint8)
    for i in range(n):
        q = np.clip(arr + err * multiplier, 0, 255).astype(np.int32) >> 2
        idx = lut[(q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]]
        cand[i] = idx
        err += arr - pal[idx]
    luma = pal @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    cand = np.take_along_axis(cand, np.argsort(luma[cand], axis=0, kind="stable"), 0)
    pick = np.minimum((tile_to(texture, h, w) * n).astype(np.int64), n - 1)
    return np.take_along_axis(cand, pick[None], 0)[0]


def blue_noise(n=64, sigma=1.5, seed=7):
    """Void-and-cluster blue noise (Ulichney 1993). Returns n x n ranks in [0,1)."""
    rng = np.random.default_rng(seed)
    d = np.arange(n)
    d = np.minimum(d, n - d).astype(np.float64)
    g = np.exp(-(d ** 2) / (2 * sigma ** 2))
    K = np.fft.rfft2(np.outer(g, g))

    def energy(pattern):
        return np.fft.irfft2(np.fft.rfft2(pattern) * K, s=pattern.shape)

    total = n * n
    ones = total // 10
    proto = np.zeros(total, dtype=bool)
    proto[rng.choice(total, ones, replace=False)] = True
    proto = proto.reshape(n, n)

    # Relax the initial pattern: move tightest cluster into largest void
    while True:
        e = energy(proto.astype(np.float64))
        c = np.argmax(np.where(proto, e, -np.inf))
        proto.flat[c] = False
        e = energy(proto.astype(np.float64))
        v = np.argmin(np.where(proto, np.inf, e))
        proto.flat[v] = True
        if v == c:
            break

    rank = np.zeros(total, dtype=np.int64)
    # Phase 1: remove ones, tightest cluster first, ranks ones-1 .. 0
    b = proto.copy()
    for r in range(ones - 1, -1, -1):
        e = energy(b.astype(np.float64))
        c = np.argmax(np.where(b, e, -np.inf))
        b.flat[c] = False
        rank[c] = r
    # Phase 2: fill largest voids up to half full
    b = proto.copy()
    for r in range(ones, total // 2):
        e = energy(b.astype(np.float64))
        v = np.argmin(np.where(b, np.inf, e))
        b.flat[v] = True
        rank[v] = r
    # Phase 3: fill tightest clusters of zeros until full
    for r in range(total // 2, total):
        e = energy((~b).astype(np.float64))
        c = np.argmax(np.where(b, -np.inf, e))
        b.flat[c] = True
        rank[c] = r
    return (rank.reshape(n, n) / total).astype(np.float32)


# ---------------------------------------------------------------------------
# Tone curves, applied after brightness/colour and just before dithering
# ---------------------------------------------------------------------------
def lift_shadows(x, s):
    """Soft toe: raises dark tones most (by up to s at 1/3 brightness), so they
    keep detail instead of dithering to solid black. Highlights barely move."""
    return x + s * x * (1 - x) ** 2 / (4 / 27)


def s_curve(x, s):
    """Classic S-curve: darkens below mid-grey and brightens above it, by up to s."""
    return x - s * np.sin(2 * np.pi * x)


CURVES = [
    ("No curve", None, 0.0),
    ("Lift shadows, gentle", lift_shadows, 0.06),
    ("Lift shadows, stronger", lift_shadows, 0.12),
    ("S-curve, gentle", s_curve, 0.04),
    ("S-curve, stronger", s_curve, 0.08),
]


def apply_curve(img, curve, strength):
    if curve is None:
        return img
    x = np.arange(256) / 255.0
    lut = np.clip(np.round(curve(x, strength) * 255), 0, 255).astype(np.uint8)
    return img.point(list(lut) * 3)


# ---------------------------------------------------------------------------
# Running the comparison
# ---------------------------------------------------------------------------
def current_camera_fs(img, saturation):
    """reframe.py apply_dithering() default path, untouched."""
    flat = [int(v) for v in blended_palette(saturation).flatten()]
    pimg = Image.new("P", (1, 1))
    pimg.putpalette(flat + [0, 0, 0] * (256 - len(flat) // 3))
    return img.quantize(palette=pimg, dither=Image.FLOYDSTEINBERG).convert("RGB")


def to_rgb(indices, pal):
    return Image.fromarray(pal.astype(np.uint8)[indices], "RGB")


def load_font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf",
              "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def contact_sheet(tiles, title, cols=3):
    w, h = DISPLAY_IMAGE_SIZE
    label_h, pad, head = 34, 12, 46
    rows = (len(tiles) + cols - 1) // cols
    W = cols * w + (cols + 1) * pad
    H = head + rows * (h + label_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (245, 245, 242))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 12), title, fill=(20, 20, 20), font=load_font(22))
    font = load_font(18)
    for i, (label, im) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = head + pad + r * (h + label_h + pad)
        sheet.paste(im, (x, y))
        draw.text((x, y + h + 7), f"{i + 1}. {label}", fill=(30, 30, 30), font=font)
    return sheet


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(Path.home() / "Desktop" / "test-reframe"))
    ap.add_argument("--saturation", type=float, default=0.6)
    ap.add_argument("--brightness", type=float, default=1.0)
    ap.add_argument("--colour", "--color", dest="colour", type=float, default=1.2)
    ap.add_argument("--bayer", type=int, choices=(2, 4, 8), default=2,
                    help="Bayer size for the camera's ordered method (default 2)")
    ap.add_argument("--threshold-scale", type=float, default=1.0,
                    help="threshold scale for the camera's ordered method (default 1.0)")
    ap.add_argument("--curves", action="store_true",
                    help="also make a tone-curve sheet (FS, Atkinson, Stucki x 5 curves)")
    ap.add_argument("--lab", action="store_true",
                    help="also run kernels 4-7 with perceptual Lab matching")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    photos = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("."))
    if not photos:
        sys.exit(f"No .jpg/.png photos in {folder}")

    out = folder / "comparisons"
    out.mkdir(exist_ok=True)
    pal = blended_palette(args.saturation)

    print("Generating blue-noise texture...", end=" ", flush=True)
    t = time.time()
    bn = blue_noise()
    print(f"{time.time() - t:.1f}s")

    settings = f"saturation {args.saturation}, brightness {args.brightness}, colour {args.colour}"
    print(f"Settings: {settings}\n{len(photos)} photo(s) -> {out}  (about 15s each)\n")

    for p in photos:
        t0 = time.time()
        img = prepare(p, args.brightness, args.colour)
        tiles = [
            ("Original (adjusted, before dithering)", img),
            ("Current camera: Floyd-Steinberg", current_camera_fs(img, args.saturation)),
            (f"Current camera: Ordered (Bayer {args.bayer}x{args.bayer})",
             to_rgb(ordered(img, pal, BAYER[args.bayer], args.threshold_scale), pal)),
            ("Floyd-Steinberg, serpentine", to_rgb(diffuse(img, pal, "floyd_steinberg"), pal)),
            ("Atkinson", to_rgb(diffuse(img, pal, "atkinson"), pal)),
            ("Stucki", to_rgb(diffuse(img, pal, "stucki"), pal)),
            ("Jarvis-Judice-Ninke", to_rgb(diffuse(img, pal, "jarvis"), pal)),
            ("Blue noise (Knoll)", to_rgb(knoll(img, pal, bn), pal)),
            ("Floyd-Steinberg + Lab matching",
             to_rgb(diffuse(img, pal, "floyd_steinberg", metric="lab"), pal)),
        ]
        if args.lab:
            for k, name in (("atkinson", "Atkinson"), ("stucki", "Stucki"), ("jarvis", "Jarvis")):
                tiles.append((f"{name} + Lab matching",
                              to_rgb(diffuse(img, pal, k, metric="lab"), pal)))

        stem = p.stem
        each = out / stem
        each.mkdir(exist_ok=True)
        for stale in each.glob("*.png"):  # clear the last run's files
            stale.unlink()
        for i, (label, im) in enumerate(tiles, 1):
            safe = "".join(ch if ch.isalnum() else "_" for ch in label).strip("_")
            im.save(each / f"{i:02d}_{safe}.png")
        contact_sheet(tiles, f"{p.name}   -   {settings}").save(out / f"{stem}_compare.png")
        if args.curves:
            curve_tiles = []
            for method in ("Floyd-Steinberg (camera)", "Atkinson", "Stucki"):
                for label, curve, strength in CURVES:
                    adjusted = apply_curve(img, curve, strength)
                    if method.startswith("Floyd"):
                        dithered = current_camera_fs(adjusted, args.saturation)
                    else:
                        dithered = to_rgb(diffuse(adjusted, pal, method.lower()), pal)
                    curve_tiles.append((f"{method}: {label}", dithered))
            contact_sheet(curve_tiles, f"{p.name}   -   tone curves   -   {settings}",
                          cols=len(CURVES)).save(out / f"{stem}_curves.png")
        print(f"  {p.name}: {time.time() - t0:.1f}s")

    print(f"\nDone. Open the *_compare.png sheets in {out} at 100% zoom (Cmd-0 in Preview).")


if __name__ == "__main__":
    main()
