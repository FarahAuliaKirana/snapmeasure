# SnapMeasure

**Measure an object's length and width in millimetres from a single photo. No ruler, no fixed camera rig, just a printed marker.**

On 24 photos taken under three lighting setups, four rotations and two camera heights, SnapMeasure measured a 165 × 75 mm smartphone with a mean absolute error of **1.97 mm in length and 0.97 mm in width** (about 1.2% of the true size), and it measured all 24 photos.

![Pipeline on one photo: marker detection, Otsu and adaptive masks, final measurements](results/demo_samping_r30_d30.png)

## Background

Checking the dimensions of a part is one of the most common steps in quality inspection. It is usually done by hand with a ruler or calipers, which is slow, depends on the person measuring, and leaves no record. Camera-based measurement solves this, but most setups need a fixed, calibrated camera mounted at a known height.

SnapMeasure asks a simpler question: **can a phone photo with a cheap paper reference give millimetre-level measurements, even when the camera height, lighting and object orientation change between shots?**

## What makes it work

- **Calibration in every photo.** A printed ArUco marker (38 mm) sits next to the object, so each photo carries its own millimetre-per-pixel scale. The camera can move between shots without recalibrating. Compared with an earlier round that used one fixed scale per camera height, this cut the mean length error from 3.56 mm to 2.01 mm (both methods combined).
- **Shadow removal.** Shadows are dark like the phone, so a plain threshold reads them as part of the object. SnapMeasure scans the brightness profile across every edge of the detected box and pulls the edge back to where the object really ends. This reduced the width error from 4.09 mm to 0.97 mm, and from 6.68 mm to 1.12 mm under side lighting.
- **Two segmentation methods, compared on the same data.** Global Otsu thresholding and local adaptive thresholding run on every photo, so their strengths and failure modes can be compared directly.
- **Privacy by default.** The sticker on the back of the phone shows its IMEI number. SnapMeasure locates it from the phone's geometry and blurs it in every saved or displayed image, while measuring on the original pixels.

## Pipeline

1. **Calibrate:** detect the ArUco marker (DICT_4X4_50, ID 0) and compute millimetres per pixel.
2. **Segment:** grayscale, Gaussian blur, then Otsu or adaptive thresholding. The marker area is masked out.
3. **Clean up:** morphological opening and closing, then the largest contour is taken as the object.
4. **Fit:** convex hull and minimum-area rotated rectangle, so rotated objects are handled.
5. **Correct shadows:** adjust each side of the rectangle from its brightness profile.
6. **Evaluate:** compare against ruler measurements and report MAE, bias, standard deviation and failures.

## Results

| Method | Photos measured | MAE length | MAE width |
|---|---|---|---|
| Adaptive threshold | 24 / 24 | 1.97 mm | 0.97 mm |
| Otsu threshold | 23 / 24 | 2.06 mm | 1.12 mm |

![Measured size of every photo against the true size](results/grafik_konsistensi.png)

![Error by lighting condition](results/grafik_cahaya.png)

**Where it fails, and why.** Otsu failed on one photo where a lamp reflection made part of the black phone as bright as the white paper. A single global threshold cut that part away. Adaptive thresholding computes a threshold for each neighbourhood, so it still found the edges. Errors were lowest under bright, even light and highest under side light, where shadows are longest.

Full numbers are in [`results/metrics.csv`](results/metrics.csv) (every photo) and [`results/summary.csv`](results/summary.csv) (grouped by lighting, rotation and distance). Annotated output for each photo is in [`results/images`](results/images).

## What did not work (yet): perspective correction

A tilted camera makes the far end of an object look shorter, so the natural next step was to straighten every photo with a homography computed from the four marker corners (`--perspektif`). On the same 24 photos with adaptive thresholding:

| | MAE length | MAE width | Worst length error |
|---|---|---|---|
| Default (marker scale only) | 1.96 mm | 0.97 mm | 4.93 mm |
| With perspective correction | 2.21 mm | 0.74 mm | 5.88 mm |

Width improved by 24%, but length got worse. The marker is only 38 mm wide and sits near the bottom edge of the frame, where lens distortion is strongest. A homography fitted to such a small, slightly distorted square has to be extrapolated across a 165 mm object, so small corner errors grow into millimetres. The camera was also nearly level already (marker sides differed by only 1 to 2%), so there was little real tilt to remove.

The feature stays in the code as an option, off by default. The fix is a larger reference rather than a different formula: four markers at the corners of the sheet, so the homography is interpolated inside the markers instead of extrapolated beyond one of them.

## Limitations and next steps

- Tested on one dark phone on a white background. Light objects on light backgrounds need different settings.
- The marker must lie at the same height as the top of the object. A height difference shows up directly as scale error.
- Lens distortion is not corrected, and perspective correction from a single small marker does not help yet (see above). A four-marker board and checkerboard camera calibration are the next steps.
- Only length and width are measured, not thickness.

## Getting started

```
pip install -r requirements.txt
python src/main.py
python src/main.py --foto dataset/raw/samping_r30_d30.jpg
```

The second command measures every photo in `dataset/raw` and writes results to `results/`. The third measures one photo and shows each step in a window. Add `--perspektif` to either command to try the perspective correction.

Raw photos are not included in this repository. To use your own, print ArUco marker DICT_4X4_50 ID 0, measure its black square, set `MARKER_MM` in `src/calibration.py`, and name photos `<light>_r<rotation>_d<distance>.jpg`, for example `terang_r30_d40.jpg`. Code comments and CSV column names are in Indonesian.

## Project structure

| Path | Contents |
|---|---|
| `src/main.py` | Entry point: batch mode and single-photo mode |
| `src/calibration.py` | Marker detection, pixel-to-millimetre scale, optional perspective correction |
| `src/segmentation.py` | Otsu and adaptive thresholding, morphology |
| `src/measurement.py` | Contour fitting, shadow correction, label blurring |
| `src/evaluate.py` | Error metrics and charts |
| `dataset/annotations/ground_truth.csv` | True dimensions measured with a ruler |
| `results/` | Metrics, charts and annotated images |

Built with Python, OpenCV, NumPy and Matplotlib as the final project for a university Computer Vision course.
