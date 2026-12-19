# reFrame — Josh's fork

DIY e-paper camera. Fork of kaloyaan/reframe at github.com/bp07goldj/reframe.
Read this before changing anything, and keep it up to date when something here
stops being true.

## Hardware

- **Raspberry Pi Zero 2 W** (aarch64, 512MB RAM, slow). Keep processing light;
  numpy and Pillow are available. Anything heavy must not delay the shutter.
- **Camera Module 3** (IMX708, 12MP, autofocus) on a 15-to-22-pin ribbon.
  `camera_auto_detect=1` must be in `/boot/firmware/config.txt` or the camera
  isn't found.
- **Waveshare 4" Spectra 6 (E6) HAT+**, 600x400, six colours, SPI. Uses GPIO
  8, 10, 11 (SPI), 17 (RST), 18 (PWR), 24 (BUSY), 25 (DC). A full refresh takes
  about 20 seconds and there is no partial refresh. The display socket covers the
  whole 40-pin header.
- **PiSugar 3** battery board under the Pi, connected by pogo pins. Talks over
  **I2C bus 1** at `0x57` (RTC at `0x68`). The **shutter button is wired to the
  PiSugar**, and reFrame reads it over I2C — so I2C problems look like a dead
  button. Short press (<2s) = capture; long press = power.
- **USB-C charging breakout** without CC resistors: only USB-A-to-C cables charge it.
- **Dial:** Pimoroni RGB Encoder Breakout (PIM522) on the same I2C bus 1 at
  `0x0F`, wired to the PiSugar's extension header (SDA, SSCL, GND) and the Pi's
  3.3 V (pin 1). INT is not wired, so it's polled. Clockwise counts up. Lives
  in a reprinted, 5 mm deeper enclosure (25 mm standoffs); CAD in
  `/Volumes/storage/Projects/CAD/src/reframe_dial/` on Josh's Mac.
- Free GPIO for future controls: 5, 6, 12, 13, 16, 19, 20, 21, 26.

## Access

- SSH: `ssh cam@reframe.local` (key authentication from Josh's Mac; the
  password is not kept in this repo).
- Dashboard: `http://reframe.local:8000` (takes ~4 minutes after boot to come up).
  The page is `dashboard.html` (phone-first: gallery, photo page, bottom bar
  with look/shutter/battery, settings in six sections). The previous page is
  still inside `dashboard.py` at `/old`; remove it once the new one has proved
  itself. `dashboard.py` serves files and proxies to the hardware API in
  `reframe.py` (127.0.0.1:8077). The page only refreshes while it's on screen,
  because asking for photos keeps the camera awake.
- PiSugar web page: `http://reframe.local:8421`.
- Code on the Pi: `~/reframe`, running as the `reframe` systemd service
  (plus `reframe-dashboard` and `reframe-dashboard-proxy`).
- The Pi's `origin` points at this fork. The dashboard's **Update** button
  fetches from origin, runs `scripts/reframe-apply-update`, then reboots.
  That is the normal way to deploy changes.
- Rebuild recipe: `~/Desktop/setup.sh` on Josh's Mac (also `~/setup.sh` on the
  Pi). It sets up system-level things, then clones this fork. System-level
  changes (sudoers, udev, cron, networks) must be added to setup.sh or the
  installer, or they are lost on reflash.

## Home server

Ubuntu laptop, hostname `homeserver`, user `josh`, wired `192.168.1.68`
(WiFi `.194`). Runs Immich and Pi-hole. SSH uses key authentication.

## Hard-won lessons — do not repeat these

- **The camera switches itself off after 10 minutes idle.** Tell Josh when to
  power it on, and work in short sessions, or temporarily raise
  `auto_timeout_minutes`. A dropped connection mid-task usually means this.
- **Never cut power during a write or a display refresh.** The SD card has been
  corrupted twice this way. Long operations over SSH go inside `tmux`.
- **The display "busy" flag:** presses during a refresh are ignored by design.
  Don't add anything that can leave it stuck.
- **Settings validation:** `validate_settings()` in `dashboard.py` rejects any
  value it doesn't know. **Every new setting must be added there, to the
  defaults, to `settings.example.json` and to the dashboard form**, or saving
  settings fails with "error saving settings". Old settings files without the
  new keys must keep working.
- **New dithering method names must be added to the allowed set** in
  `validate_settings()` (currently `floyd_steinberg`, `knoll`, and `ordered`,
  the old name for `knoll`).
- `cdn.pisugar.com` doesn't resolve on Josh's broadband; the installer needs
  `163.181.246.195 cdn.pisugar.com` in `/etc/hosts` (setup.sh adds it).
- **The old Bayer "ordered" dither shifted colours badly** on this uneven
  palette, so it was replaced by Knoll pattern dithering with a blue-noise
  texture (colour error 33 → 2.3 in testing).
- **Numba** (`python3-numba`, installed with `--no-install-recommends`; with
  recommends it pulls in ~600 MB) compiles the per-pixel loops in
  `dithering.py`. Importing it takes 4-14 s, so it loads in a background
  thread 10 s after start-up and nothing on the shutter path waits for it.
- **HDR only works in the 2304x1296 sensor mode.** The sensor's 12MP mode
  needs HDR off and more CMA than the 64 MB default (tested: it fails to
  allocate). Josh chose HDR, so full-resolution originals
  (`camera.full_resolution_originals`, default on) are 1944x1296, the 3:2 crop
  of the HDR mode.

## Image pipeline (reframe.py)

Capture (1200x800 by default) → `reduce(2)` to 600x400 → brightness, then colour
enhancement → tone curve (`processing.tone_curve`, default
`lift_shadows_strong`) → dither against the 7-entry palette from `palette_blend()` (mix of
`SATURATED_PALETTE` and `DESATURATED_PALETTE` by `saturation`, default 0.6) →
display. Original JPEGs go to `photos/`, dithered PNGs to `dithered_photos/`.
With full-resolution originals, one exposure gives a 1944x1296 YUV main stream
(encoded to JPEG in the background save thread) and a 1200x800 YUV lores stream
that becomes the 600x400 display image.
Screen methods: Floyd-Steinberg (Pillow, ~0.1 s) or Knoll (`dithering.py`,
~0.3 s with Numba). After each save, a low-priority thread also writes
Atkinson and Stucki versions to `dithered_photos/extras/` (~0.3 s each).
They stay on the camera (not uploaded to Immich), the gallery can switch
between them, deleting a photo deletes them, and photos taken since the
feature first ran that missed theirs are caught up at the next start.
`overlays.py` draws the date stamp (saved dithered PNG only,
`processing.date_stamp`/`date_stamp_colour`) and the screen-only battery/time
strip (`display.info_strip`; battery from the PiSugar server at
127.0.0.1:8423, read every minute in the background). Both use local time; the
Pi's time zone is Europe/London (set by setup.sh).
Josh's settings: saturation 0.6, brightness 1.0, colour 1.2, sharpness 3.

`dial.py` (setting `dial.enabled`, default off): turning the dial picks a look
from `LOOKS` for the next photo. A look replaces some processing settings and
can add to the exposure value (applied when the dial turns, never at capture).
The knob LED shows the look's colour for 3 s after the last click; the look's
name goes in the middle of the info strip and at the end of the PNG's EXIF
description. The current look is kept in `.runtime/dial_look.json`.
Looks can also set `grade` (`dithering.apply_grade()`: channel gains, black
lift or crush), `effect` (a name in `effects.EFFECTS`, applied after the
grade), `mono` (greyscale before dithering), `inks` (dither with only
some inks; the others are replaced by black in the palette so the panel
mapping is unchanged) and `dithering_method: atkinson` (falls back to
Floyd-Steinberg until Numba has loaded). Looks: Standard, Punchy, Bright +1,
Crisp, Black and white, Warm negative, Slide film, Vignette, RGB split,
Pixel sort, Melting, Matrix (these two are dial only, with a new random pattern
for every photo). Saved extras (Atkinson,
Stucki, effects) ignore grade/mono/inks.

The dashboard can show any saved photo in any look (`LookPreviews` in
`reframe.py`): rendered from the original on request, one at a time in a
low-priority thread outside `_operation_lock`, with the photo id as the
effect seed, cached in `.runtime/look_previews/` (newest 120 kept, deleted
with the photo). Bright +1 is approximated by brightening. It can also pick
the look for the next photo (`Dial.choose()`; last one picked wins; only the
dial thread touches the knob) and **upload a picture** (`/api/upload`, raw
file as the body): cropped to fill 1200x800 and saved as a normal numbered
photo with look "Uploaded"; "bold" means `tone_curve: none`. It's sent to the
screen only if the screen is free, and saved either way.

`tools/dither_compare.py` and `tools/effects_compare.py` reproduce this pipeline
exactly for side-by-side testing on a Mac. Prototype image changes there first.

## How to work

- Explain the plan and ask questions before writing code.
- One feature per branch, small commits, existing code style. Merge to `main`
  only when Josh has tested it on the camera.
- Never slow the path from shutter press to capture.
- New features default to **off** unless Josh says otherwise.
- Test on the camera, not just locally, and tell Josh exactly what to check.
- Keep changes upstream-friendly where possible; Josh may contribute some back.
