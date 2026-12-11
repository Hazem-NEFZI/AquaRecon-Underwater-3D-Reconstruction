<div align="center">

# AquaRecon
### Underwater Stereo and Multi-View 3D Reconstruction of Shipwrecks

**Hazem NEFZI** · Innovative Mechanisms and Robots (IMR), SIGMA Clermont

[![Live demo](https://img.shields.io/badge/Live%20demo-Open%20the%203D%20viewer-0A7EA4?style=for-the-badge&logo=googlechrome&logoColor=white)](https://hazem-nefzi.github.io/AquaRecon-Underwater-3D-Reconstruction/AquaRecon.html)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![COLMAP](https://img.shields.io/badge/COLMAP-PyCOLMAP%204.2-1F6FEB)
![NumPy](https://img.shields.io/badge/NumPy-2.3-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.17-8CAAE6?logo=scipy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-6.5-3F4F75?logo=plotly&logoColor=white)
![License: MIT](https://img.shields.io/badge/Code-MIT-green)
![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)

<img src="reconstruction_preview.png" alt="AquaRecon: photographs of four shipwrecks next to their dense 3D reconstructions, rendered from the same camera and from a rotated viewpoint" width="85%">

</div>

---

## Overview

AquaRecon reconstructs **real deep-sea shipwrecks in 3D** from **80 underwater photographs** (4 scenes × 20 images, 720p). It recovers camera poses and sparse 3D structure with **structure-from-motion and bundle adjustment**, densifies the geometry with **multi-view stereo and depth-map fusion**, and lets you inspect every result in an **interactive 3D viewer** that runs directly in the browser.

The project also asks a practical question: **does contrast enhancement help underwater reconstruction?** Each scene is reconstructed twice, from the raw images and from CLAHE-enhanced images, and the results are compared with quantitative metrics.

> **Scope.** AquaRecon targets the *visual survey stage* of underwater inspection: recover the visible structure, review the photographic evidence and spot missing observations. It is a reproducible research prototype, not a certified measurement tool.

---

## Key results

| Scene | Input | Registered views | Filtered 3D points | Mean reprojection error | Dense fused points |
|---|---|:---:|---:|---:|---:|
| Cormoran | raw | 20/20 | 16,559 | 0.378 px | 233,376 |
| Cormoran | CLAHE | 20/20 | 17,446 | 0.377 px | – |
| Isro | raw | 20/20 | 9,221 | 0.412 px | 187,384 |
| Isro | CLAHE | 20/20 | 10,024 | 0.423 px | – |
| **Kwaj** | **raw** | **20/20** | **28,317** | **0.308 px** | **341,644** |
| Kwaj | CLAHE | 20/20 | 26,925 | 0.315 px | – |
| Tokai | raw | 19/20 | 15,862 | 0.395 px | 399,925 |
| Tokai | CLAHE | 19/20 | 16,915 | 0.375 px | – |

- **79 of 80 cameras registered** across the four wrecks. The unregistered Tokai image shares only about a dozen triangulated points with the others, too few for a reliable pose.
- **The images have non-square pixels.** All eight runs independently estimate a horizontal/vertical focal-length ratio of **1.185–1.187**, which matches 32/27 = 1.185: 3:2 photographs resized to 16:9. Modelling it (OPENCV camera) more than halves the reprojection error.
- **Sparse:** 36–138 % more quality-filtered 3D points than the previous version of this pipeline, with mean reprojection error down from 0.67–0.93 px to **0.31–0.42 px**.
- **Dense:** every fused point is supported by at least four agreeing depth maps. Rendered into each view, the dense clouds agree with the independent sparse points to a **median relative depth difference of 0.20–0.62 %**, covering 87–95 % of the sparse observations.
- **AI comparison:** the open-source MapAnything network (Apache-2.0) also builds every scene ([details](#ai-reconstruction-mapanything)). Its depth fused on the COLMAP cameras reaches a 1.45 % median on Kwaj but 3–6 % elsewhere, and from photos alone its camera rotations are off by 5–16°, so the classical pipeline stays the primary result.
- **Enhancement is scene-dependent:** CLAHE retained more sparse points on Cormoran, Isro and Tokai and fewer on Kwaj. It is not assumed to help every scene.

Full results: [`benchmark.csv`](benchmark.csv) · [`validation.json`](validation.json) · [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) (ablation, before/after comparison, repeatability)

### What changed in this version

| | Previous version | This version |
|---|---|---|
| Camera model | `SIMPLE_RADIAL` (one focal length) | `OPENCV` (fx, fy, radial + tangential) |
| Features | SIFT, 8,192 per image | DSP-SIFT with affine shape, 16,384 per image, lower peak threshold |
| Sparse filter | ≥ 3 views, ≤ 2 px | ≥ 3 views, ≤ 2 px, triangulation angle ≥ 2° |
| Dense stereo | 8 consecutive pairs, fixed 256 px search, pairwise points | pairs chosen by shared points and angle, search range from sparse points, depth maps for both views, 4-view consistency fusion |
| Dense vs sparse agreement, Kwaj (median) | 0.97 % (45 % of observations covered) | 0.20 % (95 % covered) |

---

## Example: stereo on the Kwaj wreck

| Rectified stereo pair | Disparity map (SGBM, rejected pixels dark) |
|:---:|:---:|
| <img src="Kwaj/raw/rectified.jpg" alt="Rectified stereo pair" width="100%"> | <img src="Kwaj/raw/disparity.jpg" alt="Disparity map" width="100%"> |

Each pair is **rectified** at full resolution with the camera poses and calibration estimated by structure-from-motion, then matched with **OpenCV SGBM** in both directions. The shown pair is the scene's most productive one.

---

## Pipeline

```mermaid
flowchart LR
    A[80 underwater images] --> B[Image audit<br/>SHA-256 fingerprints]
    B --> C{Input variant}
    C -->|raw| D[DSP-SIFT + RootSIFT<br/>affine shape, 16k features]
    C -->|CLAHE on luminance| D
    D --> E[Exhaustive matching<br/>+ geometric verification]
    E --> F[Incremental SfM<br/>+ bundle adjustment<br/>OPENCV camera]
    F --> G[Quality filtering<br/>≥ 3 views, ≤ 2 px, ≥ 2°]
    G --> H[View selection<br/>+ full-resolution rectification<br/>+ SGBM depth maps]
    H --> K[Multi-view consistency<br/>fusion + voxel merge]
    G --> I[Benchmark metrics<br/>CSV + validation]
    K --> I
    K --> J[Interactive 3D viewer<br/>HTML + Plotly]
    I --> J
```

1. **Image audit:** all 80 images are fingerprinted with SHA-256, so every run is traceable to its exact inputs and configuration.
2. **Two input variants:** original RGB images and CLAHE applied to the luminance channel only (clip limit 2, 8×8 tiles).
3. **Structure-from-motion (PyCOLMAP):** DSP-SIFT features with affine-shape estimation and RootSIFT normalisation (up to 16,384 per image, peak threshold 0.0045 for low-contrast water), exhaustive matching, robust geometric verification, incremental reconstruction and **bundle adjustment**, with one shared `OPENCV` camera per scene.
4. **Quality filtering:** only 3D points seen in **at least 3 images**, with a **mean reprojection error ≤ 2 px** and a **triangulation angle ≥ 2°**, are kept.
5. **Dense stereo:** for every view, up to three partners are chosen by the number of shared sparse points and their triangulation angle (pairs that cannot be rectified, such as forward motion, are replaced by the next best). Each pair is rectified straight from the photographs onto a full-resolution canvas, matched with **SGBM** in a disparity range set by the sparse points, and filtered with a two-way left-right check, texture and validity masks. Each pair gives depth maps for both of its views.
6. **Fusion:** a pixel's 3D point is kept only if it agrees in depth (1 %) and reprojection (1.5 px) with **at least three other views' depth maps**. Agreeing estimates are averaged, merged on a voxel grid of three ground-sampling distances, and isolated points are removed. Normals come from the depth maps.
7. **Validation:** unit tests (synthetic stereo, camera models, fusion, metrics), an independent reprojection of every saved model, and a dense-vs-sparse depth agreement check for every dense cloud.
8. **Inspection viewer:** a single self-contained HTML file with camera poses and viewing directions, colouring by reprojection error, triangulation angle or track length, raw vs enhanced image comparison and point-to-point distance measurement.

---

## AI reconstruction (MapAnything)

`ai_reconstruct.py` adds an open-source neural network that estimates the cameras and a depth map for every photo in one forward pass, then builds the whole scene by fusing those depth maps with the same multi-view consistency test as `densify.py`.

**Model choice.** Open feed-forward 3D models on Hugging Face were checked for licence and fit. VGGT-1B, Pi3X, Pi4, Depth Anything 3 and `facebook/map-anything` are CC-BY-NC (non-commercial), VGGT-1B-Commercial is gated, and Pi3 asks commercial users to contact the authors. **[`facebook/map-anything-apache`](https://huggingface.co/facebook/map-anything-apache)** (1.2 B parameters, **Apache-2.0**) was chosen: it is permissively licensed and, unlike the others, it can also *take* known intrinsics and camera poses as input, which fits this project's calibrated COLMAP models.

**Three modes:**

| Mode | The network is given | Use |
|---|---|---|
| `images` | photos only | a full scene without COLMAP (cameras, intrinsics and depth all predicted) |
| `calibrated` | photos + COLMAP intrinsics (undistorted) | predicted poses with known lenses |
| `posed` (default) | photos + COLMAP intrinsics and poses | AI depth maps fused on the COLMAP cameras |

Adaptations made for this data (each one measured):
- **Non-square pixels.** The network ignores fx ≠ fy in given intrinsics, so calibrated/posed inputs are undistorted and resampled to square pixels (1280×720 → 504×336). On Kwaj (posed) this cut depth errors beyond 10 % from 1.75 % to 0.32 %.
- **Depth scale.** In posed mode the network's depth scale does not always match its camera translations (Tokai: 0.44 vs 0.56), so depth gets one global scale from the sparse depths. This reduced the Tokai cloud's median error from 26.7 % to 4.2 %.
- **Fusion tolerance.** 2 % instead of 1 %: on Kwaj it raised coverage from 84 % to 91 % with the same median error (1.43–1.45 %).
- Images-only and calibrated outputs are placed in the COLMAP frame with a robust similarity on sparse-point correspondences, only so they can be compared and shown together.

**Results** (CPU, about 2.5–7 minutes per scene; pose errors are relative-pose errors against COLMAP, which needs no alignment; the cloud is compared with the filtered sparse points as for the dense layer):

| Scene | Mode | Relative rotation error | Fused points | Coverage | Median depth difference | Beyond 10 % |
|---|---|---:|---:|---:|---:|---:|
| Cormoran | posed | 0.56° | 195,773 | 76 % | 5.94 % | 11.2 % |
| Cormoran | images | 7.6° | 222,081 | 81 % | 3.84 % | 11.0 % |
| Isro | posed | 0.32° | 275,148 | 82 % | 3.20 % | 12.7 % |
| Isro | images | 5.5° | 280,767 | 83 % | 3.98 % | 11.5 % |
| Kwaj | posed | 0.43° | 291,667 | 91 % | 1.45 % | 1.2 % |
| Kwaj | images | 8.0° | 260,060 | 77 % | 3.18 % | 12.2 % |
| Tokai | posed | 0.40° | 55,686 | 23 % | 4.17 % | 12.9 % |
| Tokai | images | 16.2° | 51,902 | 17 % | 9.59 % | 48.5 % |

**Verdict.** The AI scenes are useful as a quick first look and for photos COLMAP cannot register, but on these underwater images they are **less accurate than the classical pipeline**: the SGBM dense clouds agree with the sparse points to a median of 0.20–0.62 % at 87–95 % coverage. The AI layers are therefore provided for comparison in the viewer, not as a replacement. Full tables, including the calibrated mode: [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md#ai-reconstruction-mapanything).

```bash
pip install -r requirements-ai.txt
pip install --no-deps uniception==0.1.7 "mapanything @ git+https://github.com/facebookresearch/map-anything.git@3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"
python ai_reconstruct.py --images /path/to/Submerged3D/Kwaj/input --model Kwaj/raw --mode posed
python ai_reconstruct.py --images /path/to/Submerged3D/Kwaj/input --model Kwaj/raw --mode images
```

The weights (about 5 GB) are downloaded from Hugging Face on the first run; pass `--weights <folder>` to use a local copy. A GPU is used when available; `--reuse-network` re-runs only fusion and scoring from the cached network outputs. Outputs go to `<model>/ai_<mode>/`: `ai_cloud.npz`, `ai_cloud.ply`, `ai_cameras.json` and `ai_metrics.json`. The model's weights are Apache-2.0; please cite MapAnything (Keetha et al., 2025) when using it.

---

## Try the interactive viewer

**[Open the live 3D viewer](https://hazem-nefzi.github.io/AquaRecon-Underwater-3D-Reconstruction/AquaRecon.html)** (Chrome, Edge or Firefox, with WebGL enabled), or download the repository and open `AquaRecon.html` locally. No installation or server is needed.

- Select a wreck and rotate the reconstruction.
- Switch between the **dense multi-view stereo** cloud (raw-image runs) and the **filtered sparse** cloud.
- Compare with the two **AI layers** (raw-image runs): MapAnything depth fused on the COLMAP cameras, and the scene MapAnything builds from the photos alone, with its own estimated cameras.
- Colour sparse points by **reprojection error**, **triangulation angle** or **track length**.
- Show or hide **camera positions** and viewing directions.
- Select two points to measure their separation (in arbitrary reconstruction units).

---

## Repository structure

```
AquaRecon/
├── AquaRecon.html          # Self-contained interactive 3D viewer
├── reconstruct.py          # Sparse reconstruction pipeline (raw vs CLAHE)
├── densify.py              # Multi-view stereo: view selection, SGBM depth maps, consistency fusion
├── ai_reconstruct.py       # AI reconstruction with MapAnything (Apache-2.0), fused and scored against COLMAP
├── validate.py             # Geometry self-tests, reprojection audit, dense-vs-sparse agreement
├── build_demo.py           # Builds the viewer and benchmark.csv from the run folders
├── export_clouds.py        # Exports dense clouds to binary PLY with normals (CloudCompare, MeshLab)
├── geometry.py             # Shared camera, pose and PLY helpers
├── viewer_template.html    # Viewer template
├── tests/                  # Unit tests (pytest) and a headless-browser check of the viewer
├── EXPERIMENT_REPORT.md    # Detailed experiment report
├── requirements.txt
├── requirements-ai.txt     # Extra dependencies for ai_reconstruct.py (PyTorch, MapAnything)
├── benchmark.csv           # Metrics for all 8 runs
├── validation.json         # Reprojection and dense agreement checks per run
└── <Scene>/<raw|clahe>/    # Cormoran, Isro, Kwaj, Tokai: COLMAP models, sparse clouds, metrics;
                            # raw runs also hold dense.npz, dense_metrics.json, stereo examples
                            # and ai_posed/, ai_images/, ai_calibrated/ (AI clouds, cameras, metrics)
```

---

## Reproduce the experiments

Requirements: Python 3.12 (64-bit). No GPU is needed.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Full benchmark (4 scenes × 2 variants), then dense stereo for one run:

```bash
python reconstruct.py --data /path/to/Submerged3D --out rerun_results
python densify.py --model rerun_results/Kwaj/raw --images /path/to/Submerged3D/Kwaj/input
```

Checks, viewer and PLY export for the rerun folder (omit `--results` to use the runs bundled in this repository):

```bash
python validate.py --results rerun_results
python build_demo.py --data /path/to/Submerged3D --results rerun_results --html rerun_results/AquaRecon.html --csv rerun_results/benchmark.csv
python export_clouds.py --results rerun_results
python -m pytest -q tests
```

The data folder must contain `Cormoran/input`, `Isro/input`, `Kwaj/input` and `Tokai/input`. Download Submerged3D from [Zenodo](https://zenodo.org/records/15482420); the source photos are not duplicated in this repository. Completed runs with the same input fingerprint are reused, and incomplete or differently configured runs are refused rather than silently mixed with new data. On a 4-core CPU a sparse run takes 40–120 seconds and a dense run under a minute. Repeated sparse runs differ by under 1 % in point count, because multi-threaded bundle adjustment is not bit-reproducible (see the report); dense stereo is deterministic for a given model.

---

## How to read the results

- **Reprojection error** measures how well the reconstruction agrees with the image observations it was fitted on. It is not a measure of physical accuracy against ground truth.
- **Registration rate** measures how many camera poses were recovered, not how much of the surface is covered.
- **Dense depth agreement** renders the dense cloud into every view and compares it with the independent multi-view sparse points. It detects floating outliers and misplaced surfaces, but the sparse points are themselves estimates, so it is a consistency check, not ground truth.
- Each reconstruction has its **own arbitrary scale and orientation**, so scenes and variants are not directly superimposable.
- Dense clouds are **fused point sets**, not watertight meshes: unobserved or rejected areas remain holes.

---

## Limitations and next steps

**Current limitations**
- No metric scale: no calibration targets, ground-truth geometry, IMU or depth sensor are available in the dataset.
- Refraction at the housing/water interface is not explicitly modelled; the fitted OPENCV camera model is an approximation.
- Planar rectification cannot handle pairs where one camera is almost straight in front of the other (forward swimming); such pairs are skipped.
- Turbidity, untextured water, occlusions and lighting changes create holes and outliers. Thin structures in front of distant backgrounds are the hardest.

**Next steps**
- Underwater calibration with a **refraction-aware camera model**.
- **Metric scale** from known-length targets, a depth sensor or a reference scan, then evaluation of metric error and repeatability.
- **Fusion with inertial and pressure data (IMU, depth sensor)** for real-time pose estimation and drift reduction.
- Plane-sweep or PatchMatch stereo for forward-motion pairs, surface meshing and calibrated uncertainty estimation.

---

## My contribution

I designed and integrated the full experiment: input auditing, the raw vs CLAHE protocol, quality filtering, multi-view stereo densification, validation checks, metrics and the inspection viewer. SIFT/DSP-SIFT, COLMAP, SGBM, CLAHE and multi-view depth-map fusion are established methods used as building blocks; no new algorithm is claimed.

---

## Data and acknowledgements

- **Dataset:** Submerged3D, Zhuodong Jiang and Nantheera Anantrasirichai, University of Bristol (2025). DOI: [10.5281/zenodo.15482420](https://doi.org/10.5281/zenodo.15482420). Licensed under **CC BY 4.0**. Four deep-sea shipwreck scenes (SMS Cormoran, Tokai Maru, the Kwajalein F4U-1 Corsair and SS America), 20 RGB 720p images each.
- **Related research:** *RUSplatting: Robust 3D Gaussian Splatting for Sparse-View Underwater Scene Reconstruction*, BMVC 2025 ([project page](https://theflash987.github.io/RUSplatting.page/)). This project does not implement RUSplatting.
- **Software:** [COLMAP / PyCOLMAP](https://colmap.github.io/pycolmap/index.html), [OpenCV](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html), [Plotly](https://plotly.com/python/).

## License

The code is released under the **MIT License** (see [`LICENSE`](LICENSE)). The Submerged3D images and the results derived from them remain under **CC BY 4.0**, with credit to their creators.

---

<div align="center">

**Hazem NEFZI** · [Portfolio](https://precious-hummingbird-e040f8.netlify.app) · [LinkedIn](https://www.linkedin.com/in/hazem-nefzi-65462a257)

</div>
