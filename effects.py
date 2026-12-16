"""Image effects for reFrame: vignette and three glitches (saved extras and dial
looks), and melting and Matrix code (dial looks only).

The first four are ported from tools/effects_compare.py, the reference implementation.
Each takes a 600x400 RGB PIL image (already adjusted and tone-curved, just
before dithering) and a NumPy random generator, and returns a new image.
"""
import zlib

import numpy as np
from PIL import Image, ImageFilter, ImageOps

RGB_SPLIT_PX = 6            # how far red and blue are pulled apart (pixels)
PIXEL_SORT_LOW = 0.35       # only sort runs brighter than this (0-1)
PIXEL_SORT_HIGH = 0.92      # ...and darker than this (0-1)
STRIPS_COUNT = 14           # number of shifted bands
STRIPS_MAX_SHIFT = 60       # furthest a band can slide (pixels)
VIGNETTE_STRENGTH = 0.8     # 0 = none, 1 = black corners
MATRIX_DARK = 115           # code only falls where the photo is darker than this (0-255)
MATRIX_GREEN = (24, 156, 34)  # the green ink at the default saturation, 0.6

# Matrix characters: mirrored katakana and digits, 5x7 dots, rows split by "/".
MATRIX_GLYPHS = """
#####/....#/..##./..#../..#../.#.../#....
....#/...#./..#../.##../#.#../..#../..#..
..#../#####/#...#/....#/....#/...#./..#..
...../#####/..#../..#../..#../..#../#####
...#./#####/...#./..##./.#.#./#..#./...#.
.#.../#####/.#..#/.#..#/.#..#/.#..#/#..#.
..#../#####/..#../#####/..#../..#../..#..
.####/.#..#/#...#/....#/...#./..#../.#...
.#.../.####/#..#./...#./...#./..#../.#...
#####/....#/....#/....#/....#/....#/#####
.#.#./#####/.#.#./.#.#./...#./..#../.#...
#####/....#/...#./...#./..#../.#.#./#...#
.#.../#####/.#..#/.#.#./.#.../.#.../..###
.####/.#..#/#.#.#/...##/...#./..#../.#...
#.#.#/#.#.#/....#/....#/...#./..#../.#...
.#.../.#.../.#.../.##../.#.#./.#.../.#...
..#../..#../#####/..#../..#../.#.../#....
...../.###./...../...../...../...../#####
...#./...#./...#./.#.#./.#..#/#...#/#...#
#...#/#...#/#...#/....#/...#./..#../.#...
#####/#...#/#...#/#...#/#...#/#...#/#####
.###./#...#/#..##/#.#.#/##..#/#...#/.###.
..#../.##../..#../..#../..#../..#../.###.
#####/...#./..#../...#./....#/#...#/.###.
#####/#..../####./....#/....#/#...#/.###.
#####/....#/...#./..#../.#.../.#.../.#...
.###./#...#/#...#/.###./#...#/#...#/.###.
""".split()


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


def _smooth_noise(rng, n, scale):
    """n random values from 0 to 1 that drift gently, about `scale` apart."""
    points = rng.random(n // scale + 3)
    x = np.arange(n) / scale
    i = x.astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    return points[i] * (1 - f) + points[i + 1] * f


def melting(img, rng):
    """Each column is untouched down to its own line, then runs like wet paint."""
    a = np.asarray(img)
    h, w = a.shape[:2]
    start = h * (0.3 + 0.2 * _smooth_noise(rng, w, 70) + 0.25 * _smooth_noise(rng, w, 13))
    y = np.arange(h)[:, None]
    over = np.maximum(y - start, 0)
    src = np.where(over > 0, start + 28 * (1 - np.exp(-over / 28)) + over * 0.06, y)
    return Image.fromarray(a[np.clip(src, 0, h - 1).astype(int), np.arange(w)[None, :]])


def matrix(img, rng):
    """The photo in black, green and white, with code falling through its darker
    parts. Skin-coloured areas are left clear so faces stay readable."""
    w, h = img.size
    lum = np.asarray(ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2))
    tones = np.arange(256)
    ramp = np.stack([np.interp(tones, (0, 50, 150, 255), (0, 0, c, 255)) for c in MATRIX_GREEN], -1)
    out = ramp.astype(np.uint8)[lum]

    # 5x7 characters at double size in 12x16 cells
    cells = np.zeros((len(MATRIX_GLYPHS), 16, 12), dtype=bool)
    for i, glyph in enumerate(MATRIX_GLYPHS):
        dots = np.array([[dot == "#" for dot in row] for row in glyph.split("/")])[:, ::-1]
        cells[i, 1:15, 1:11] = dots.repeat(2, 0).repeat(2, 1)
    rows, cols = h // 16 + 1, w // 12 + 1
    picks = cells[rng.integers(0, len(cells), (rows, cols))]
    code = picks.transpose(0, 2, 1, 3).reshape(rows * 16, cols * 12)[:h, :w]

    # every column is a run of lit characters, a white one at its end, then a gap
    length = rng.integers(10, 24, cols)
    step = (np.arange(rows)[:, None] + rng.integers(0, 24, cols)) % length
    head = step == length - 1
    lit = step > length * 0.35

    # Judge whole characters, so none is cut off part-way.
    small = np.asarray(img.resize((cols, rows), Image.BOX).convert("YCbCr")).astype(int)
    skin = (small[..., 1] > 77) & (small[..., 1] < 127) & (small[..., 2] > 133) & (small[..., 2] < 173)
    skin = np.asarray(Image.fromarray(skin.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
    dark = np.asarray(Image.fromarray(lum).resize((cols, rows), Image.BOX)) < MATRIX_DARK
    lit &= dark & ~skin

    def spread(cell_mask):
        return cell_mask.repeat(16, 0).repeat(12, 1)[:h, :w]

    out[code & spread(lit)] = MATRIX_GREEN
    out[code & spread(lit & head)] = 255
    return Image.fromarray(out)


# Effect name (and saved file suffix, for the extras) -> effect
EFFECTS = {
    "vignette": vignette,
    "rgb_split": rgb_split,
    "pixel_sort": pixel_sort,
    "strips": shifted_strips,
    "melting": melting,
    "matrix": matrix,
}


def apply(name, img, photo_id):
    """Apply one effect. Its randomness is fixed per photo, so remaking a
    photo's extras gives the same glitch."""
    rng = np.random.default_rng([zlib.crc32(photo_id.encode()), zlib.crc32(name.encode())])
    return EFFECTS[name](img, rng)
