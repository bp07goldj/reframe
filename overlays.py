"""Overlays drawn onto dithered 600x400 palette images: the 90s-style date
stamp (saved photo only) and the battery/time strip (screen only).

Both draw solid palette colours straight onto the dithered image, so they
stay crisp instead of being dithered.
"""
from PIL import ImageDraw, ImageFont

# Indices into reframe.py's dither palette
BLACK, WHITE, YELLOW, RED = 0, 1, 2, 3
STAMP_COLOURS = {"red": RED, "yellow": YELLOW, "white": WHITE}
STAMP_CORNERS = ("bottom_right", "bottom_left", "top_right", "top_left")

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
STRIP_HEIGHT = 20

# Seven-segment digits, like a film camera's date back.
#  aaa
# f   b
#  ggg
# e   c
#  ddd
_SEGMENTS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}
DIGIT_W, DIGIT_H, STROKE, GAP = 9, 17, 2, 4
MARGIN = 14

_font = None


def _segment_boxes(x, y):
    w, h, t = DIGIT_W, DIGIT_H, STROKE
    mid = y + (h - t) // 2
    return {
        "a": (x + t, y, x + w - t - 1, y + t - 1),
        "b": (x + w - t, y + t, x + w - 1, mid - 1),
        "c": (x + w - t, mid + t, x + w - 1, y + h - t - 1),
        "d": (x + t, y + h - t, x + w - t - 1, y + h - 1),
        "e": (x, mid + t, x + t - 1, y + h - t - 1),
        "f": (x, y + t, x + t - 1, mid - 1),
        "g": (x + t, mid, x + w - t - 1, mid + t - 1),
    }


def stamp_text(when):
    """Film-camera order and spacing, e.g. '26 12 4."""
    return f"'{when:%y} {when.month} {when.day}"


def _stamp_width(text):
    widths = {" ": DIGIT_W + GAP, "'": STROKE + GAP}
    return sum(widths.get(ch, DIGIT_W + GAP) for ch in text) - GAP


def add_date_stamp(image, when, corner="bottom_right", colour="red"):
    """Return a copy of a palette image with the date stamped in a corner."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    fill = STAMP_COLOURS.get(colour, RED)
    text = stamp_text(when)
    w, h = out.size
    x = MARGIN if corner.endswith("left") else w - MARGIN - _stamp_width(text)
    y = MARGIN if corner.startswith("top") else h - MARGIN - DIGIT_H
    for ch in text:
        if ch == " ":
            x += DIGIT_W + GAP
        elif ch == "'":
            draw.rectangle((x, y, x + STROKE - 1, y + 4), fill=fill)
            x += STROKE + GAP
        else:
            boxes = _segment_boxes(x, y)
            for seg in _SEGMENTS[ch]:
                draw.rectangle(boxes[seg], fill=fill)
            x += DIGIT_W + GAP
    return out


def _strip_font():
    global _font
    if _font is None:
        try:
            _font = ImageFont.truetype(FONT_PATH, 13)
        except OSError:
            _font = ImageFont.load_default()
    return _font


def add_info_strip(image, battery_level, charging, when, label=None):
    """Return a copy with a white strip along the bottom: battery left, time right,
    and the dial's look (label) in the middle when the dial is on."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    draw.rectangle((0, h - STRIP_HEIGHT, w - 1, h - 1), fill=WHITE)
    battery = "battery --" if battery_level is None else f"battery {round(battery_level)}%"
    if charging:
        battery += " charging"
    font = _strip_font()
    y = h - STRIP_HEIGHT + 3
    low = battery_level is not None and battery_level <= 20 and not charging
    draw.text((8, y), battery, fill=RED if low else BLACK, font=font)
    taken = f"{when:%H:%M}"
    draw.text((w - 8 - draw.textlength(taken, font=font), y), taken, fill=BLACK, font=font)
    if label:
        draw.text(((w - draw.textlength(label, font=font)) / 2, y), label, fill=BLACK, font=font)
    return out
