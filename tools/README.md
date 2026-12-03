# Comparison tools

Scripts for trying image changes on a Mac before touching the camera. Both copy
reFrame's pipeline (reduce to 600x400, brightness, colour, then dither against
the camera's palette), so the results match what the camera would show.

They need Python 3 with Pillow and numpy:

```bash
pip install pillow numpy
```

Each script takes a folder of photos (default `~/Desktop/test-reframe`) and
writes one contact sheet per photo into a subfolder. View the sheets at 100%
zoom: dither patterns look completely different when scaled.

- **`dither_compare.py`** compares dithering methods side by side: the
  camera's current Floyd-Steinberg and ordered dithers, other error-diffusion
  kernels, blue-noise Knoll dithering and Lab colour matching. Output goes in
  `comparisons/`.
- **`effects_compare.py`** applies effects before dithering (glitches,
  vignette, grain, light leak, reduced palettes) using the camera's
  Floyd-Steinberg dither. Output goes in `effects/`. Effect strengths are at
  the top of the script.

Run either with `--help` for the options, for example `--saturation`,
`--brightness` and `--colour` to match your camera settings.
