# Project 1: characterizing my iPhone 17 Pro Max main camera

EE 513, Fall 2026 · Andrei Perez

Apple's spec sheet for this camera says 48 MP, 24 mm, f/1.78 and nothing else. For Project 1 I measured the rest from raw captures: distortion, sharpness across the frame, the noise model, dynamic range and colour accuracy. Every number below comes with an uncertainty and a note on how I got it.

All captures are from the main camera at 1× (`iPhone 17 Pro Max back camera 6.765mm f/1.78`), saved as Bayer DNG with Lightroom on iOS. The DNGs are BGGR, 12-bit, black level 528, 4032 × 3024. That is the binned 12 MP output of the 48 MP sensor. Before anything is fitted, the code checks the `lens_id` of all 65 files to make sure they came from the same camera.

## Reproduce

From this folder (`Project1/`), with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra test                                   # Python 3.10+, numpy, OpenCV, rawpy, colour-science, pytest
# raw captures: download captures.zip from this repo's Releases and unzip it at the repo root (see data/README.md)
uv run python -m camchar.run --config config.json      # about 2 min; writes results.json, results/results_full.json, results/figures/
uv run pytest -q                                       # 34 tests, no captures needed
```

One stage alone: `uv run python -m camchar.run --only geometry` (or `mtf`, `noise`, `color`). `config.json` holds the capture folders and the board size; the run log of the submitted numbers is `results/run_log.txt`.

## Method

| Measurement | Captures | How | Code |
|---|---|---|---|
| Geometry | 19 checkerboard views (9 × 6 inner corners, 20.0 ± 0.5 mm squares) | Zhang's method (OpenCV), k₃ fixed at 0 after comparing models. Uncertainty: the larger of OpenCV's standard deviation and a leave-one-view-out jackknife | `camchar/geometry.py` |
| MTF | 10 captures of a slanted-edge target, 5 squares across the field | ISO 12233-style slanted edge on one green plane of the raw mosaic, so no demosaicing is measured | `camchar/mtf.py` |
| Noise, dynamic range | 10 flat-field pairs (ISO 64), 4 dark frames | Photon transfer curve on pair differences, which cancel fixed-pattern noise; dark current from the dark frames; dynamic range = full scale / read noise | `camchar/noise.py` |
| Colour | 3 ColorChecker Minis under 3 lights, plus a white sheet per light | Von Kries white balance on a mid grey, 3 × 3 least-squares matrix to XYZ (D50), CIEDE2000 against the post-2014 ColorChecker values | `camchar/color.py` |
| Vendor cross-checks | the same DNGs | Apple's NoiseProfile, ForwardMatrix and lens-shading opcode, read from the files | `camchar/dng.py` |

The tests in `tests/` check each measurement on synthetic data with a known answer (a simulated flat-field pair with known K and read noise, a synthetic slanted edge, a known colour matrix, and so on).

## Results

| | Quantity | Value | Notes |
|---|---|---|---|
| Geometry | f<sub>x</sub>, f<sub>y</sub> | 2924.8 ± 14.1, 2927.4 ± 13.6 px | 17 of 19 views detected |
| | f | 7.08 ± 0.15 mm | EXIF says 6.765 mm; see the report |
| | c<sub>x</sub>, c<sub>y</sub> | 2024.1 ± 4.3, 1513.5 ± 4.0 px | image centre is 2016, 1512 |
| | k<sub>1</sub>, k<sub>2</sub> | +0.182 ± 0.006, −0.522 ± 0.038 | k<sub>3</sub> fixed at 0 |
| | p<sub>1</sub>, p<sub>2</sub> | −0.0023 ± 0.0006, −0.0008 ± 0.0006 | |
| | RMS reprojection | 0.665 ± 0.055 px | |
| MTF | MTF50, centre | 0.285 ± 0.021 cy/px (59 ± 4 cy/mm) | green plane, Nyquist = 0.5; includes the printed edge's own blur, see Limitations |
| | MTF50, outer squares | 0.170 to 0.234 cy/px | 0.72 ± 0.02 of the centre, as measured |
| | MTF at Nyquist, centre | 0.205 ± 0.026 | a diffraction-limited lens would give 0.78 |
| Noise, ISO 64 | gain K | 0.273 ± 0.014 DN/e⁻ | |
| | read noise | 6.7 ± 0.6 e⁻ | |
| | full scale | 13,080 ± 680 e⁻ | where the ADC clips |
| | dark current | ≤ 8.4 e⁻/s | an upper bound, see Limitations |
| Dynamic range | | 10.93 ± 0.09 stops | floor = read noise (10.83 with the floor at SNR = 1) |
| Colour | mean ΔE<sub>00</sub> | 11.74 → 2.45 ± 0.11 | before/after the colour matrix; worst patch 5.2 (purplish blue) |

The ± values are 1σ:
- **Geometry:** the larger of OpenCV's estimate and a leave-one-view-out jackknife. The jackknife was the larger one, by about 5×, for f<sub>x</sub>.
- **MTF:** the spread over 10 repeated captures.
- **Noise:** from the fit.
- **Colour:** the spread over three charts.

The MTF is in cycles per pixel of the raw green plane. That plane is sampled every second pixel, so divide by 2 to get cycles per sensor pixel.

`results.json` uses the course template. The full results (each edge, each patch, each PTC point) are in `results/results_full.json`.

### Against the camera's own metadata

Apple doesn't publish noise or colour figures, but every DNG carries some of Apple's own calibration. I compared against that:

- **Noise profile.** It implies K = 0.316 DN/e⁻ and a read noise of 11.2 e⁻. I get 0.273 DN/e⁻ and 6.7 e⁻. Apple's numbers match my data only at high signal (more in the report).
- **Colour matrix (ForwardMatrix).** It gives ΔE<sub>00</sub> = 6.3 on my charts, against 2.45 for my fitted matrix.
- **Lens-shading correction.** Its centre is 7 px from my principal point, which is an independent check on the calibration.

## What's in here

- `camchar/`: the measurement code; `camchar/run.py` is the one command above.
- `tests/`: unit tests on synthetic data with known answers.
- `config.json`: capture folders and target sizes. `pyproject.toml` and `uv.lock`: the environment.
- `report/`: the submitted report (`Project1EE513.pdf`) and its LaTeX source (`Project1EE513/`, compiles on Overleaf).
- `results.json`: the headline numbers, in the course template (`results.template.json`).
- `results/`: the full results (`results_full.json`), the run log and the figures used in the report.

The measurements build on my Exercise 2–4 notebooks (`../A2`, `../A3`, `../A4`) and use the same raw files. Those are not in git (about 690 MB): download `captures.zip` from the repo's Releases page and unzip it at the top of the repo. See [`data/README.md`](data/README.md).

## Limitations

- **Distortion.** My calibration views only put board corners within 57 % of the way out to the frame corners. Inside that radius the distortion model is solid. Outside it, models that agree in the middle disagree by about 250 px at the corner, so I don't trust it there.
- **Frame corners.** The "corner" squares of the slanted-edge target sit about 40 % of the way out, not in the frame corners. Sharpness drops quickly with distance from the centre, so the real corners are softer than anything reported here.
- **The MTF includes the printed edge.** The 95 mm centre square spans about 470 green-plane pixels, so one green-plane pixel covers about 0.20 mm of paper, and 0.285 cy/px is about 1.4 cy/mm on the paper. A laser print on plain paper has an MTF50 of about 2 cy/mm on its own (about 0.40 cy/px here), so the print is roughly half the blur at the centre. If the two blurs add like Gaussians (1/MTF50² adds), the camera alone is near 0.4 cy/px at the centre and about 0.24 at the outer squares: the drop across the field is larger than the measured 0.72 ratio suggests. I did not measure my own print's MTF, so these corrected values are estimates; the table keeps the measured ones.
- **Dark current is an upper bound.** These are the same 1 s darks as in Exercise 3, and they read brighter at the centre: 13.9 e⁻/s in the central patch against 8.4 e⁻/s over the whole frame. Real dark current would give the same number both ways, while light leaking past the cover would look exactly like this, so part of the signal is light and the true dark current is at most 8.4 e⁻/s. A retake with the rear camera pressed against a dark cloth, under a box in a dark room, would settle it. I also only have three exposure times, and I didn't record the phone's temperature.
- **Noise model.** It is for ISO 64. The apparent gain drifts by about 40 % from dark to bright, so the iPhone's raw output isn't a perfectly linear shot-plus-read-noise chain. The quoted K uncertainty is widened to cover that.
