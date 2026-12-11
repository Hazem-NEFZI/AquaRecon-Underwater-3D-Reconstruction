# AquaRecon: experiment report

## Scope

The dataset has 80 real underwater photographs (Submerged3D: 4 scenes × 20 images, 1280×720) and two input variants, raw and CLAHE. Each run produces a sparse structure-from-motion reconstruction; the raw runs also get a dense multi-view stereo reconstruction. No metric reference (scale bar, survey or scan) exists for these scenes, so every figure below measures internal consistency, not ground-truth accuracy.

All numbers in this report come from the files in this repository (`<Scene>/<variant>/metrics.json`, `dense_metrics.json`, `validation.json`, `benchmark.csv`) or from the experiments described here, run with PyCOLMAP 4.2.1 and OpenCV 4.11 on a 4-core CPU.

## Summary of changes

| Area | Previous version | This version | Why |
|---|---|---|---|
| Camera model | `SIMPLE_RADIAL` (f, cx, cy, k) | `OPENCV` (fx, fy, cx, cy, k1, k2, p1, p2) | the images have non-square pixels (see below) |
| Features | SIFT, 8,192 per image, default threshold | DSP-SIFT with affine shape, 16,384 per image, peak threshold 0.0045 | more repeatable features on low-contrast, blurred underwater texture |
| Sparse filter | ≥ 3 views, ≤ 2 px | ≥ 3 views, ≤ 2 px, triangulation angle ≥ 2° | removes poorly conditioned depths |
| Dense pairs | 8 consecutive image pairs | up to 3 partners per view, ranked by shared sparse points and angle; unrectifiable pairs replaced | uses every view, avoids small baselines |
| Rectification | `stereoRectify(alpha=0)`, output cropped to the input size | Bouguet rotations, custom full-resolution cameras on a canvas that holds both images | `alpha=0` zoomed up to 74× on rotated pairs |
| Disparity search | fixed 256 px, no padding | from the pair's sparse points, padded so every column is searchable | see bug 2 |
| Dense output | concatenated pairwise points (every third pixel) | per-view depth maps, ≥ 4-view consistency fusion, voxel merge, outlier removal, normals | consistent, de-duplicated surface |
| Validation | sparse reprojection audit only | + COLMAP/OpenCV camera equivalence, dense-vs-sparse depth agreement, 11 unit tests, headless browser check, CI | measurable dense quality |
| Output files | ASCII PLY | binary PLY, normals for dense | about 4× fewer bytes per point, faster to load |

### Bugs fixed in the previous code

1. **Missing results folder.** `validate.py`, `build_demo.py` and `export_clouds.py` read from a `results/` folder, but the repository stores runs in `<Scene>/<variant>/`. As a result, the README's `python validate.py` failed on a fresh clone. All three now take `--results`, which defaults to the repository root.
2. **A fifth of each image could not be matched.** OpenCV SGBM only computes disparities for columns `[minDisparity + numDisparities, width + minDisparity)`. With a fixed `numDisparities = 256` and no padding, 256 of the 1,280 columns (20 %) could never receive depth. The images are now padded and the search range comes from the sparse points.
3. **Half-pixel principal point offset.** COLMAP puts the centre of the top-left pixel at (0.5, 0.5); OpenCV puts it at (0, 0). The old code passed COLMAP's cx and cy straight to OpenCV, shifting every ray by half a pixel. `geometry.opencv_calibration` now converts them, and a test checks the conversion against `pycolmap.Camera.img_from_cam`.
4. **Heavy zoom on rotated pairs.** `stereoRectify(alpha=0)` keeps only the valid region at the input size. On rotated pairs that zoom reached 74×, so some pairs returned almost no points. The pair is now rectified at the original focal length on a canvas that holds both images.
5. **Hard-coded image count.** The viewer showed "/20" in the benchmark table instead of each run's real number of input images.
6. **Missing licence file.** The README referenced a `LICENSE` that did not exist. It has been added (MIT, code only).

## Finding: the images have non-square pixels

With the OPENCV model, all eight runs independently estimate a ratio of horizontal to vertical focal length of **1.185–1.187**:

| Run | fx / fy |
|---|---|
| Cormoran raw / CLAHE | 548.3 / 462.7 = 1.185 · 548.6 / 463.0 = 1.185 |
| Isro raw / CLAHE | 547.7 / 462.1 = 1.185 · 547.7 / 461.6 = 1.187 |
| Kwaj raw / CLAHE | 667.5 / 562.5 = 1.187 · 667.3 / 562.5 = 1.186 |
| Tokai raw / CLAHE | 549.9 / 463.8 = 1.186 · 549.8 / 463.7 = 1.186 |

This matches 32/27 = 1.185, the factor that appears when a 3:2 photograph is resized to 16:9 (1280×720) without cropping. A single-focal camera model cannot represent the stretch, so it absorbs it as residual error. On these images, allowing fx ≠ fy more than halves the mean reprojection error (ablation below), increases the number of retained points, and improves the dense results (Isro: dense coverage 74.9 % → 89.2 % and points more than 10 % off the sparse depth 11.6 % → 1.1 %, measured with the same dense settings on a RADIAL and an OPENCV model).

The resize itself is an inference from the measured ratio; the dataset does not document its processing history.

## Sparse ablation (raw images)

Each step was run once on the raw images. Each cell gives the filtered points (≥ 3 views, ≤ 2 px; the angle filter was added later), the mean reprojection error and the mean track length. Run-to-run variation is at most 0.7 % (see Repeatability below).

| Configuration | Cormoran | Isro | Kwaj | Tokai (19/20 registered) |
|---|---|---|---|---|
| Original configuration (SIFT 8k, SIMPLE_RADIAL) | 7,928 · 0.89 px · 3.88 | 6,299 · 0.87 px · 3.96 | 16,038 · 0.67 px · 4.51 | 7,942 · 0.91 px · 3.45 |
| + RADIAL camera | 8,200 · 0.84 px · 3.87 | 6,463 · 0.79 px · 3.95 | 16,046 · 0.67 px · 4.51 | 8,777 · 0.75 px · 3.48 |
| + OPENCV camera (fx, fy) | 9,839 · 0.32 px · 4.13 | 7,151 · 0.34 px · 4.17 | 16,743 · 0.26 px · 4.62 | 9,205 · 0.38 px · 3.54 |
| SIFT 16k, low peak threshold, RADIAL | 9,889 · 0.85 px · 3.87 | 7,532 · 0.82 px · 3.98 | 21,106 · 0.68 px · 4.42 | 10,826 · 0.76 px · 3.50 |
| SIFT 8k + guided matching, RADIAL | 11,171 · 0.87 px · 3.92 | 9,384 · 0.89 px · 4.08 | 21,269 · 0.88 px · 5.05 | 12,769 · 0.81 px · 3.55 |
| DSP-SIFT 16k, RADIAL | 13,638 · 0.88 px · 3.92 | 8,308 · 0.82 px · 3.93 | 27,407 · 0.73 px · 4.55 | 15,056 · 0.78 px · 3.53 |
| **DSP-SIFT 16k + OPENCV (adopted)** | **16,610 · 0.38 px · 4.25** | **9,303 · 0.41 px · 4.15** | **28,485 · 0.31 px · 4.72** | **15,883 · 0.40 px · 3.56** |
| adopted + re-triangulation and BA | 16,618 · 0.38 px · 4.25 | 9,344 · 0.42 px · 4.15 | 28,524 · 0.31 px · 4.72 | 15,901 · 0.40 px · 3.56 |
| adopted, global SfM (GLOMAP) instead of incremental | 16,576 · 0.38 px · 4.26 | 9,258 · 0.43 px · 4.16 | 28,407 · 0.32 px · 4.72 | 15,891 · 0.40 px · 3.57 (20/20) |

Decisions:
- **OPENCV camera:** adopted. It gave the largest single gain in reprojection error and points.
- **DSP-SIFT:** adopted. It gave the most points in three of four scenes. Extraction takes 35–85 s per scene instead of about 8 s.
- **Guided matching:** not the default. With RADIAL it beat DSP-SIFT on Isro (9,384 vs 8,308 points) but lost on the other three scenes, and it raised matching time from 9–21 s to 118–349 s per scene, and with 16k features on 4 threads it ran out of memory (14 GB). It remains available as `--guided-matching`, which limits itself to 2 threads.
- **Re-triangulation:** not adopted. It changed the results by at most +0.4 %.
- **Global SfM:** not adopted. It matched incremental SfM on three scenes. On Tokai it registered the 20th image, but that image's pose rests on only 12 observations, too few to trust.
- **Learned features (ALIKED + LightGlue):** not evaluated, because the PyCOLMAP pip wheel is built without ONNX support.

## Final sparse results

The final runs (`reconstruct.py` defaults) add the 2° triangulation-angle filter. That filter removed 0 points on Cormoran and Tokai, 46–70 on Isro and 144–158 on Kwaj.

| Scene | Input | Registered views | Filtered 3D points | Mean reprojection error | Mean track length | Seconds |
|---|---|:---:|---:|---:|---:|---:|
| Cormoran | raw | 20/20 | 16,559 | 0.378 px | 4.25 | 80 |
| Cormoran | CLAHE | 20/20 | 17,446 | 0.377 px | 4.22 | 108 |
| Isro | raw | 20/20 | 9,221 | 0.412 px | 4.16 | 42 |
| Isro | CLAHE | 20/20 | 10,024 | 0.423 px | 4.20 | 57 |
| Kwaj | raw | 20/20 | 28,317 | 0.308 px | 4.73 | 110 |
| Kwaj | CLAHE | 20/20 | 26,925 | 0.315 px | 4.71 | 116 |
| Tokai | raw | 19/20 | 15,862 | 0.395 px | 3.56 | 68 |
| Tokai | CLAHE | 19/20 | 16,915 | 0.375 px | 3.55 | 82 |

### Before and after

Both versions are measured with the same metric definitions. "Observations" counts the image measurements behind the filtered points.

| Scene | Input | Filtered points | Mean reprojection error | Observations |
|---|---|---:|---:|---:|
| Cormoran | raw | 7,958 → 16,559 (+108 %) | 0.888 → 0.378 px | 30,874 → 70,392 |
| Cormoran | CLAHE | 7,321 → 17,446 (+138 %) | 0.917 → 0.377 px | 28,793 → 73,667 |
| Isro | raw | 6,375 → 9,221 (+45 %) | 0.897 → 0.412 px | 24,827 → 38,343 |
| Isro | CLAHE | 7,344 → 10,024 (+36 %) | 0.925 → 0.423 px | 29,416 → 42,102 |
| Kwaj | raw | 16,045 → 28,317 (+76 %) | 0.674 → 0.308 px | 72,340 → 133,808 |
| Kwaj | CLAHE | 15,904 → 26,925 (+69 %) | 0.695 → 0.315 px | 70,561 → 126,837 |
| Tokai | raw | 7,941 → 15,862 (+100 %) | 0.912 → 0.395 px | 27,427 → 56,520 |
| Tokai | CLAHE | 8,243 → 16,915 (+105 %) | 0.896 → 0.375 px | 28,650 → 60,044 |

The independent reprojection audit in `validation.json` covers every observation of every saved model. Its observation-weighted RMSE fell from 0.89–1.16 px to **0.49–0.62 px**. Both versions have zero observations behind a camera.

### Repeatability

COLMAP's multi-threaded bundle adjustment is not bit-reproducible, so all eight sparse runs were repeated from scratch with identical inputs and configuration (same fingerprint):

| Scene | Input | Registered (run 1 / run 2) | Filtered points (run 1 / run 2) | Mean error (run 1 / run 2) |
|---|---|:---:|---:|---:|
| Cormoran | raw | 20 / 20 | 16,559 / 16,576 (+0.1 %) | 0.378 / 0.378 |
| Cormoran | CLAHE | 20 / 20 | 17,446 / 17,481 (+0.2 %) | 0.377 / 0.377 |
| Isro | raw | 20 / 20 | 9,221 / 9,241 (+0.2 %) | 0.412 / 0.412 |
| Isro | CLAHE | 20 / 20 | 10,024 / 9,958 (−0.7 %) | 0.423 / 0.422 |
| Kwaj | raw | 20 / 20 | 28,317 / 28,301 (−0.1 %) | 0.308 / 0.308 |
| Kwaj | CLAHE | 20 / 20 | 26,925 / 26,896 (−0.1 %) | 0.315 / 0.315 |
| Tokai | raw | 19 / 19 | 15,862 / 15,874 (+0.1 %) | 0.395 / 0.398 |
| Tokai | CLAHE | 19 / 19 | 16,915 / 16,971 (+0.3 %) | 0.375 / 0.376 |

Point counts vary by at most 0.7 % between runs, and registration is identical. The dense stage is deterministic: regenerating all four dense clouds from the same models gave bit-identical output.

### Raw vs CLAHE

| Scene | Filtered points, CLAHE vs raw | Mean error, raw → CLAHE |
|---|---:|---:|
| Cormoran | +5.4 % | 0.378 → 0.377 px |
| Isro | +8.7 % | 0.412 → 0.423 px |
| Kwaj | −4.9 % | 0.308 → 0.315 px |
| Tokai | +6.6 % | 0.395 → 0.375 px |

With the new pipeline, CLAHE retained more points on three scenes and fewer on Kwaj. Every difference is several times larger than the run-to-run variation. Four scenes from one dataset do not support a general rule, so enhancement remains a per-scene choice. The two variants are separate fits to different feature observations, so a lower reprojection error alone does not show better geometry.

**Tokai image 2026** is unregistered in every incremental run, raw and enhanced. Global SfM can place it, but only from about a dozen triangulated observations.

## Dense multi-view stereo

### Method (`densify.py`)

1. **Views and pairs.** Each registered view takes up to 3 stereo partners, ranked by the number of shared filtered sparse points (at least 40) weighted by their median triangulation angle. The weight grows up to 6°, pairs below 2° are rejected and pairs above 35° are down-weighted. If a pair cannot be rectified (one camera nearly in front of the other, as when swimming forward), the next-best partner is used instead.
2. **Rectification.** Bouguet rotations (`cv2.stereoRectify`) are kept, but the rectified cameras keep the original focal length and sit on a canvas large enough to hold both rotated images, up to 2× the image area. The images are remapped once from the original photographs, which undistorts them at the same time.
3. **Matching.** OpenCV SGBM (3-way, block size 5). The disparity range covers the pair's sparse points with a margin: from about 0.6× the nearest to 1.5× the farthest sparse depth, at most 384 px. The image is padded so that every column can be matched. Disparities are kept only if they pass a left-right check in both directions (≤ 1 px), a local texture-variance test and source-image validity masks.
4. **Depth maps.** Every pair yields depth for both of its views, sampled onto each view's undistorted pinhole grid. A view's hypotheses from its different pairs are combined by a per-pixel median.
5. **Fusion.** Every second pixel of each depth map is back-projected and tested against the other covisible views. A view agrees when its depth matches within 1 % and the reverse projection lands within 1.5 px. A pixel is kept only if **at least 3 other views agree** (4 depth maps in total), and the agreeing estimates are averaged.
6. **Merge and clean-up.** Points are averaged on a voxel grid of 3 ground-sampling distances, weighted by the number of agreeing observations. Points whose mean distance to their 8 nearest neighbours exceeds the mean by 2.5 σ are removed. Normals come from the depth maps.

### Evaluation metric

For each dense cloud, `validate.dense_agreement` renders a front-most depth buffer into every registered view at ¼ resolution. At every observation of a filtered sparse point (≥ 3 views, ≤ 2 px), it compares the rendered dense depth with the sparse depth. It reports four quantities:
- **Coverage:** the share of sparse observations where the dense cloud has a surface.
- **Median absolute relative depth difference.**
- **Within 2 % / beyond 10 %:** the share of observations inside or outside those tolerances.
- **In front by more than 5 %:** the share of observations with a floating dense point more than 5 % in front of the sparse point.

The sparse points come from feature tracks that are independent of the stereo matching, so floating outliers and misplaced surfaces show up directly. The metric shares the cameras with the dense stage, so it measures consistency, not absolute accuracy. Part of the remaining disagreement belongs to the sparse reference itself: on Isro, the median difference is 1.08 % for sparse points triangulated at 2–6° and 0.52 % for points above 20°.

### Final dense results (raw images, final sparse models)

| Scene | Stereo pairs | Fused points | Views with depth | Sparse observations covered | Median relative depth difference | Within 2 % | Beyond 10 % | In front > 5 % | Seconds |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| Cormoran | 36 | 233,376 | 20/20 | 91.9 % | 0.24 % | 97.8 % | 1.22 % | 0.02 % | 45 |
| Isro | 38 | 187,384 | 20/20 | 88.3 % | 0.62 % | 88.2 % | 1.33 % | 1.22 % | 41 |
| Kwaj | 42 | 341,644 | 20/20 | 94.8 % | 0.20 % | 97.7 % | 0.34 % | 0.16 % | 46 |
| Tokai | 32 | 399,925 | 19/19 | 86.6 % | 0.20 % | 98.8 % | 0.65 % | 0.01 % | 37 |

### Like-for-like comparison of the dense methods

To separate the dense-method gain from the sparse gain, the new dense stage was also run on the **original** sparse models (SIMPLE_RADIAL, 8k SIFT). Both clouds were scored against those same original models:

| Scene | Points (old → new) | Coverage | Median relative depth difference | Within 2 % | Beyond 10 % | In front > 5 % |
|---|---:|---:|---:|---:|---:|---:|
| Cormoran | 87,389 → 108,597 | 47.5 → 76.3 % | 0.77 → 0.68 % | 81.2 → 85.4 % | 5.60 → 1.90 % | 2.14 → 0.73 % |
| Isro | 46,313 → 87,787 | 42.4 → 70.8 % | 2.89 → 1.42 % | 39.4 → 60.0 % | 12.66 → 7.83 % | 22.33 → 10.56 % |
| Kwaj | 177,191 → 279,620 | 44.8 → 90.0 % | 0.97 → 0.61 % | 76.4 → 83.1 % | 1.01 → 0.48 % | 2.75 → 2.48 % |
| Tokai | 143,422 → 114,454 | 54.9 → 55.3 % | 0.58 → 0.31 % | 87.3 → 94.1 % | 3.81 → 1.60 % | 1.32 → 0.65 % |

On the same models, the new method is better than the old one on every agreement measure in every scene. Its Tokai cloud has fewer points: the 4-view consistency test discards depth that only one pair supports. The remaining step up to the final table (for example Isro: 70.8 % → 88.3 % coverage, 1.42 % → 0.62 % median) comes from the better sparse models, mainly the OPENCV camera.

Old dense point counts include overlapping duplicates from different pairs. New counts are de-duplicated on the voxel grid.

## AI reconstruction (MapAnything)

### Model selection

Feed-forward multi-view 3D models on Hugging Face were screened for licence and for the ability to use this project's calibration:

| Model | Licence | Takes intrinsics / poses as input |
|---|---|---|
| VGGT-1B | CC-BY-NC 4.0 | no |
| VGGT-1B-Commercial | gated, custom licence | no |
| Pi3 | BSD-2 tag, commercial use "contact the authors" | no |
| Pi3X, Pi4 (CUDA only) | CC-BY-NC | no |
| Depth Anything 3 (large) | CC-BY-NC | no |
| `facebook/map-anything` | CC-BY-NC | yes |
| **`facebook/map-anything-apache`** | **Apache-2.0** | **yes** |

`facebook/map-anything-apache` (1.23 B parameters, code commit `3d10cf7`) was used. The checkpoint's SHA-256 (`fa06c0fd…5201`) matches the Hub's.

### Method (`ai_reconstruct.py`)

1. **Input.** Each photo is resized so its longest side is at most 518 px with both sides multiples of 14. In `calibrated` and `posed` mode the photos are first undistorted with the COLMAP OPENCV model. Then they are resampled to **square pixels** (504×336), because the network was measured to ignore fx ≠ fy in given intrinsics.
2. **Network.** One forward pass over all 20 views (fp32, CPU, 4 threads). It returns per-view camera pose, intrinsics, depth and a validity mask (edges masked). In `posed` mode the COLMAP poses are passed with `is_metric_scale=False`.
3. **Frame.**
   - `posed`: views are fused with their given COLMAP cameras. Depth receives one global scale, the median ratio to the filtered sparse depths. This is needed because the network's depth scale can differ from the scale of its own camera translations (Tokai: 0.44 vs 0.56; without it the Tokai cloud's median error was 26.7 %). Views COLMAP did not register are not fused in this mode.
   - `images` / `calibrated`: a robust Umeyama similarity (5 rounds, keeping residuals ≤ 2.5 × median) on sparse-point correspondences moves the network's world into the COLMAP frame. The fused cameras are the network's own.
4. **Fusion.** `densify.fuse` with a 2 % depth and 1 px reprojection tolerance, keeping a pixel when at least 3 other views agree. This is followed by voxel merging and isolated-point removal.
5. **Scoring.**
   - Relative rotation and translation-direction errors over all registered view pairs, which need no alignment.
   - Per-view depth against the sparse depths after a single global scale.
   - The fused cloud scored with the same `dense_agreement` as the SGBM dense clouds.

**Fusion-tolerance check** (Kwaj posed, cached network outputs): 1 % → 203,280 points, 84 % coverage, median 1.43 %; 2 % → 291,667 points, 91 %, 1.45 %; 3 % → 331,831 points, 92 %, 1.46 %. On Kwaj images-only, the median stayed at 3.17–3.18 % across all three. 2 % was chosen.

**Rejected variant:** fusing posed views with the network's own predicted intrinsics instead of COLMAP's made every scene worse (Kwaj median 1.45 → 2.88 %, Isro 3.20 → 5.44 %). The network's predicted focal length is about 40 % too long on Cormoran and Tokai even when the true intrinsics are given (column *fx net / COLMAP*, original 1280×720 pixels).

### Results

| Scene | Mode | Rel. rotation | Rel. translation dir. | Centre error (of extent) | fx net / COLMAP | Depth vs sparse (median) | Fused points | Coverage | Cloud median | Within 2 % | Beyond 10 % | In front > 5 % | Network time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cormoran | posed | 0.56° | 0.46° | 0.3 % | 774 / 548 | 5.63 % | 195,773 | 76 % | 5.94 % | 21 % | 11.2 % | 42.2 % | 163 s |
| Cormoran | calibrated | 6.74° | 4.75° | 11.1 % | 804 / 548 | 4.17 % | 269,841 | 78 % | 3.32 % | 27 % | 6.5 % | 19.5 % | 188 s |
| Cormoran | images | 7.57° | 6.01° | 18.8 % | 802 / 548 | 5.42 % | 222,081 | 81 % | 3.84 % | 25 % | 11.0 % | 14.2 % | 152 s |
| Isro | posed | 0.32° | 0.37° | 0.2 % | 577 / 548 | 3.71 % | 275,148 | 82 % | 3.20 % | 33 % | 12.7 % | 23.6 % | 161 s |
| Isro | calibrated | 2.94° | 7.31° | 7.3 % | 579 / 548 | 4.47 % | 334,839 | 82 % | 3.96 % | 25 % | 14.0 % | 23.0 % | 155 s |
| Isro | images | 5.45° | 14.03° | 21.5 % | 591 / 548 | 7.79 % | 280,767 | 83 % | 3.98 % | 26 % | 11.4 % | 22.0 % | 133 s |
| Kwaj | posed | 0.43° | 0.46° | 0.3 % | 691 / 667 | 1.89 % | 291,667 | 91 % | 1.45 % | 65 % | 1.2 % | 7.3 % | 168 s |
| Kwaj | calibrated | 3.32° | 3.78° | 3.7 % | 703 / 667 | 3.11 % | 331,537 | 91 % | 2.24 % | 46 % | 5.1 % | 15.9 % | 168 s |
| Kwaj | images | 8.01° | 12.02° | 36.1 % | 1032 / 667 | 5.28 % | 260,060 | 77 % | 3.18 % | 30 % | 12.2 % | 19.3 % | 280 s |
| Tokai | posed | 0.40° | 0.72° | 0.3 % | 770 / 550 | 4.63 % | 55,686 | 23 % | 4.17 % | 23 % | 12.9 % | 15.9 % | 165 s |
| Tokai | calibrated | 16.47° | 8.31° | 9.0 % | 775 / 550 | 6.57 % | 85,918 | 23 % | 9.64 % | 13 % | 48.7 % | 45.1 % | 154 s |
| Tokai | images | 16.18° | 9.21° | 14.3 % | 788 / 550 | 11.44 % | 51,902 | 17 % | 9.59 % | 14 % | 48.5 % | 30.5 % | 420 s |

For reference, the SGBM dense clouds score a median of 0.20–0.62 % at 87–95 % coverage.

### Findings

- **Poses from photos only are not competitive with COLMAP here.** Relative rotation errors are 5.5–16°, and on Kwaj the predicted focal length is 55 % too long. Giving the intrinsics (`calibrated`) helps on Isro and Kwaj (about 3°) but not on Tokai (16°).
- **AI depth on COLMAP cameras is the useful mode.** On Kwaj it reaches a 1.45 % median at 91 % coverage. On the other scenes it gives 3–6 % medians, with 11–13 % of observations off by more than 10 %. That is 5–10× less precise than SGBM.
- **Tokai is the hardest scene for the network.** Only 17–25 % of the sparse observations are covered by points that pass the multi-view test, because the network's depth maps do not agree with each other across views.
- **The `images` mode does give a pose to the Tokai photo COLMAP could not register.** This pose cannot be verified.
- **Network time on CPU is 2–7 minutes per scene** (20 views). A GPU is used automatically when present.

**Conclusion:** the AI reconstruction is included as an independent, permissively licensed alternative and a quick first look. It is shown as separate viewer layers. The classical SfM + SGBM pipeline remains the primary result.

## Verification

- **Unit tests** (`python -m pytest tests`, 15 tests):
  - Rectification geometry and the COLMAP→OpenCV camera conversion for every supported model.
  - Rejection of unsupported models and a binary PLY round trip.
  - Exact depth recovery from synthetic disparities for right, left, down and up baselines: median relative error < 0.2 %, 99th percentile < 1 %.
  - Multi-view fusion consistency.
  - `dense_agreement` on synthetic scenes: a perfect cloud scores 100 % agreement, and injected floaters are detected.
  - Umeyama similarity recovery, frame- and scale-invariance of the relative pose errors, robust similarity with 15 % gross outliers, and the AI input size/intrinsics scaling.
- **Saved-model audit** (`python validate.py`, written to `validation.json`):
  - Every model is reloaded and every observation is reprojected through `pycolmap`. There are no non-finite values and no observations behind a camera.
  - Registered and filtered counts match `metrics.json`, and every filtered point satisfies the filter.
  - Every dense cloud is scored against its sparse model.
- **Viewer:** `node tests/viewer_check.js AquaRecon.html` opens the built viewer in headless Chromium. It exercises all 8 runs × 4 geometry layers (dense, sparse and the two AI layers, falling back to sparse where a layer is absent) × 4 colour modes, the camera toggle, reset, distance measurement, the benchmark table and the phone-width layout, and it fails on any console error. Current result: `PASS: 8 runs, 128 layer/colour combinations, camera toggle, reset, measurement, benchmark table and phone layout; no console errors.`
- **CI:** `.github/workflows/tests.yml` runs pyflakes, the unit tests and the validation audit on every push.

## What is not established

- No held-out evaluation, ground-truth surface error, metric scale or calibrated uncertainty is available.
- No explicit refraction model was used.
- There is no automated damage detection. The only learned method compared is MapAnything (above), on 20-view scenes without a GPU.
- Dense clouds are fused point sets, not meshes.
- Planar rectification cannot use forward-motion pairs; a plane-sweep or PatchMatch matcher would be needed for those.

The delivered work is a reproducible inspection research prototype.

## Attribution

- **Dataset:** Submerged3D, Jiang and Anantrasirichai (University of Bristol), 2025. DOI: 10.5281/zenodo.15482420, CC BY 4.0.
- **Geometry engine:** COLMAP/PyCOLMAP.
- **Dense matcher:** OpenCV SGBM.
- **AI model:** MapAnything, Keetha et al., 2025 (`facebook/map-anything-apache`, Apache-2.0).
