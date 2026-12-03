#!/usr/bin/env python3
"""
reFrame effects comparison
==========================

Applies a set of effects to your original reFrame photos, dithers every result
with your camera's current Floyd-Steinberg method, and lays them side by side
on one contact sheet per photo.

Effects slot in exactly where they would on the camera: after the photo is
reduced to 600x400 and your brightness/colour are applied, and just before
dithering. Your original JPEGs are never touched.

    1. No effect (what your camera does now) - the baseline
    2. Glitch: RGB split       - red and blue channels pulled apart
    3. Glitch: pixel sort      - bright runs in each row sorted by brightness
    4. Glitch: shifted strips  - random horizontal bands slid sideways
    5. Film: vignette          - corners darkened
    6. Film: grain             - clumped monochrome film grain
    7. Film: light leak        - warm orange glow bleeding in from one edge
    8. Palette: black, white and red only
    9. Palette: blue, black and white only (cyanotype)

Usage (on your Mac):
    python3 effects_compare.py              # uses ~/Desktop/test-reframe
    python3 effects_compare.py --seed 5     # different random glitches and leaks
    python3 effects_compare.py /some/folder --brightness 1.0 --colour 1.2 --saturation 0.6

Output goes in an "effects" folder inside the photo folder.
View the sheets at 100% zoom (Preview: View > Actual Size, or Cmd-0).

Every effect's strength is in the EFFECT SETTINGS block below - change a
number and rerun to see what it does.
"""

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

# ---------------------------------------------------------------------------
# EFFECT SETTINGS - tweak these and rerun
# ---------------------------------------------------------------------------
RGB_SPLIT_PX = 6            # how far red and blue are pulled apart (pixels)
PIXEL_SORT_LOW = 0.35       # only sort runs brighter than this (0-1)
PIXEL_SORT_HIGH = 0.92      # ...and darker than this (0-1)
STRIPS_COUNT = 14           # number of shifted bands
STRIPS_MAX_SHIFT = 60       # furthest a band can slide (pixels)
VIGNETTE_STRENGTH = 0.8     # 0 = none, 1 = black corners
GRAIN_STRENGTH = 14         # grain amplitude (0-255 scale)
GRAIN_CLUMP = 0.8           # grain blur radius - bigger = coarser grain
LEAK_STRENGTH = 1.0         # 0 = none, 1 = blown out
LEAK_COLOUR = (255, 120, 40)


# ---------------------------------------------------------------------------
# Copied from reframe.py so the results match the camera exactly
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
BLACK, WHITE, YELLOW, RED, _BLACK2, BLUE, GREEN = range(7)


def blended_palette(saturation):
    """reframe.py palette_blend(): the 7 colours the dither actually picks from."""
    pal = []
    for i in COLOR_INDICES:
        s = [c * saturation for c in SATURATED_PALETTE[i]]
        d = [c * (1.0 - saturation) for c in DESATURATED_PALETTE[i]]
        pal.append([int(s[k] + d[k]) for k in range(3)])
    return pal


def prepare(path, brightness, colour):
    """Load, reduce to 600x400 and adjust, exactly as reframe.py does."""
    img = Image.open(path).convert("RGB")
    w, h = DISPLAY_IMAGE_SIZE
    if img.size == (w * 2, h * 2):
        img = img.reduce(2)  # the camera's own path for its 1200x800 captures
    else:
        # Not a reFrame capture: centre-crop to 3:2 so it isn't squashed.
        iw, ih = img.size
        if iw / ih > w / h:
            nw = int(ih * w / h)
            img = img.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = int(iw * h / w)
            img = img.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
        img = img.resize(DISPLAY_IMAGE_SIZE, Image.BILINEAR)
    img = ImageEnhance.Brightness(img).enhance(brightness)
    img = ImageEnhance.Color(img).enhance(colour)
    return img


def dither(img, colours):
    """reframe.py's Floyd-Steinberg, restricted to the given palette colours."""
    flat = [v for c in colours for v in c]
    # Pad with a copy of the first colour, NOT black - black padding would
    # quietly sneak black back into a restricted palette.
    flat += list(colours[0]) * (256 - len(colours))
    pimg = Image.new("P", (1, 1))
    pimg.putpalette(flat)
    return img.quantize(palette=pimg, dither=Image.FLOYDSTEINBERG).convert("RGB")


# ---------------------------------------------------------------------------
# Effects. Each takes and returns a 600x400 RGB image.
# ---------------------------------------------------------------------------
def luma(arr):
    return (arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722) / 255.0


def shift(channel, dx):
    """Slide a channel sideways, repeating the edge pixels rather than wrapping."""
    out = np.roll(channel, dx, axis=1)
    if dx > 0:
        out[:, :dx] = channel[:, :1]
    elif dx < 0:
        out[:, dx:] = channel[:, -1:]
    return out


def rgb_split(img, rng):
    a = np.asarray(img).copy()
    a[..., 0] = shift(a[..., 0], -RGB_SPLIT_PX)
    a[..., 2] = shift(a[..., 2], RGB_SPLIT_PX)
    return Image.fromarray(a)


def pixel_sort(img, rng):
    a = np.asarray(img).copy()
    lum = luma(a.astype(np.float32))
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
            seg[..., c] = shift(seg[..., c], dx)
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


def grain(img, rng):
    a = np.asarray(img).astype(np.float32)
    noise = rng.normal(0, 1, a.shape[:2]).astype(np.float32)
    if GRAIN_CLUMP > 0:  # soften so grains clump like film, not TV static
        n = Image.fromarray(((noise - noise.min()) / np.ptp(noise) * 255).astype(np.uint8))
        noise = np.asarray(n.filter(ImageFilter.GaussianBlur(GRAIN_CLUMP)), dtype=np.float32)
        noise = (noise - noise.mean()) / (noise.std() + 1e-6)
    # film grain shows most in the midtones
    mid = 1.0 - (2 * luma(a) - 1) ** 2
    a += (noise * GRAIN_STRENGTH * (0.4 + 0.6 * mid))[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def light_leak(img, rng):
    a = np.asarray(img).astype(np.float32) / 255.0
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    side = int(rng.integers(0, 4))  # which edge the leak comes from
    cx = [w * 1.05, -w * 0.05, w * rng.uniform(0.2, 0.8), w * rng.uniform(0.2, 0.8)][side]
    cy = [h * rng.uniform(0.2, 0.8), h * rng.uniform(0.2, 0.8), -h * 0.05, h * 1.05][side]
    r = np.hypot((xx - cx) / (w * 0.8), (yy - cy) / (h * 1.0))
    glow = (np.clip(1 - r, 0, 1) ** 1.2) * LEAK_STRENGTH
    leak = np.array(LEAK_COLOUR, dtype=np.float32) / 255.0
    # "screen" blend, like light hitting film: brightens, never darkens
    out = 1 - (1 - a) * (1 - glow[..., None] * leak)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def cyanotype_tone(img, black, blue, white):
    """Map brightness onto black -> blue -> white so the dither works along it.

    The panel's blue is fairly light, so blue and white alone can't make deep
    shadows; black underneath gives the depth a real cyanotype print has.
    """
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=1)
    return ImageOps.colorize(gray, black=tuple(black), mid=tuple(blue),
                             white=tuple(white), midpoint=110)


# ---------------------------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------------------------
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
    ap.add_argument("--seed", type=int, default=1,
                    help="change for different random glitches and light leaks")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    photos = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("."))
    if not photos:
        sys.exit(f"No .jpg/.png photos in {folder}")

    out = folder / "effects"
    out.mkdir(exist_ok=True)
    pal = blended_palette(args.saturation)
    full = pal  # all 7 entries, exactly as the camera uses them
    bwr = [pal[BLACK], pal[WHITE], pal[RED]]
    cyan = [pal[BLACK], pal[BLUE], pal[WHITE]]

    settings = (f"saturation {args.saturation}, brightness {args.brightness}, "
                f"colour {args.colour}, seed {args.seed}")
    print(f"Settings: {settings}\n{len(photos)} photo(s) -> {out}\n")

    for p in photos:
        t0 = time.time()
        img = prepare(p, args.brightness, args.colour)

        def fx(effect):
            # fresh, repeatable randomness per effect, so one photo's glitch
            # doesn't change when you add or remove another effect
            return effect(img, np.random.default_rng([args.seed, zlib.crc32(effect.__name__.encode())]))

        tiles = [
            ("No effect (camera now)", dither(img, full)),
            ("Glitch: RGB split", dither(fx(rgb_split), full)),
            ("Glitch: pixel sort", dither(fx(pixel_sort), full)),
            ("Glitch: shifted strips", dither(fx(shifted_strips), full)),
            ("Film: vignette", dither(fx(vignette), full)),
            ("Film: grain", dither(fx(grain), full)),
            ("Film: light leak", dither(fx(light_leak), full)),
            ("Palette: black, white & red", dither(img, bwr)),
            ("Palette: cyanotype (blue, black & white)", dither(cyanotype_tone(img, *cyan), cyan)),
        ]

        each = out / p.stem
        each.mkdir(exist_ok=True)
        for stale in each.glob("*.png"):  # clear the last run's files
            stale.unlink()
        for i, (label, im) in enumerate(tiles, 1):
            safe = "".join(ch if ch.isalnum() else "_" for ch in label).strip("_")
            im.save(each / f"{i:02d}_{safe}.png")
        contact_sheet(tiles, f"{p.name}   -   {settings}").save(out / f"{p.stem}_effects.png")
        print(f"  {p.name}: {time.time() - t0:.1f}s")

    print(f"\nDone. Open the *_effects.png sheets in {out} at 100% zoom (Cmd-0 in Preview).")


if __name__ == "__main__":
    main()
