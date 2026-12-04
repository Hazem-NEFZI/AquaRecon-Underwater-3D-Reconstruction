"""AquaRecon: reproducible CPU structure-from-motion for underwater image sets (raw vs CLAHE).

Each run fingerprints its inputs and configuration, extracts and matches features, runs
incremental mapping with bundle adjustment and saves the selected COLMAP model, a
quality-filtered sparse cloud and its metrics. Completed runs with the same fingerprint
are reused; any other existing output is refused rather than silently mixed with new data.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sqlite3
import time

import cv2
import numpy as np
import pycolmap as pc

from geometry import SUPPORTED_CAMERA_MODELS, triangulation_angles, write_ply

SCENES = ['Cormoran', 'Isro', 'Kwaj', 'Tokai']

# Tuned on Submerged3D (see EXPERIMENT_REPORT.md). Underwater images are low-contrast and
# blurred, so SIFT uses a lower peak threshold, more features, affine-shape estimation and
# domain-size pooling (DSP-SIFT). The camera model has separate horizontal and vertical focal
# lengths (OPENCV): all four scenes independently converge to fx/fy = 1.185, the signature of
# 3:2 photographs resized to 16:9, and a second radial term for the wide-angle housing.
DEFAULT_CONFIG = {
    'camera_model': 'OPENCV',
    'max_image_size': 1280,
    'sift': {'max_num_features': 16384, 'peak_threshold': 0.0045,
             'estimate_affine_shape': True, 'domain_size_pooling': True},
    'guided_matching': False,
    'mapper': {'init_min_tri_angle': 8.0, 'filter_max_reproj_error': 3.0},
    'ba_global_max_num_iterations': 50,
    'filter': {'max_error_px': 2.0, 'min_track_length': 3, 'min_triangulation_angle_deg': 2.0},
    'seed': 42,
}


def enhance(im):
    """CLAHE on the luminance channel only (clip limit 2, 8x8 tiles)."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def input_images(source):
    paths = sorted(p for p in Path(source).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if len(paths) < 3:
        raise ValueError(f'At least three images are required in {source}')
    return paths


def fingerprint(variant, paths, config):
    manifest = [{'name': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    cfg = {'variant': variant, 'inputs': manifest, 'pycolmap': pc.__version__, **config}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), cfg


def run(source, output, variant='raw', config=None, threads=4):
    config = json.loads(json.dumps(config or DEFAULT_CONFIG))  # deep copy
    if config['camera_model'] not in SUPPORTED_CAMERA_MODELS:
        raise ValueError(f"camera_model must be one of {SUPPORTED_CAMERA_MODELS}")
    source, output = Path(source), Path(output)
    paths = input_images(source)
    digest, cfg = fingerprint(variant, paths, config)
    if (output / 'metrics.json').exists():
        old = json.loads((output / 'metrics.json').read_text())
        if old.get('fingerprint') == digest:
            print(f'{output}: completed run with the same fingerprint, reused', flush=True)
            return old
        raise RuntimeError(f'{output} holds a run with a different configuration; choose a new output folder.')
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f'{output} holds an incomplete run; choose a new output folder.')
    output.mkdir(parents=True, exist_ok=True)

    images = source
    if variant == 'clahe':
        images = output / 'images'
        images.mkdir()
        for p in paths:
            cv2.imwrite(str(images / (p.stem + '.png')), enhance(cv2.imread(str(p))))
    elif variant != 'raw':
        raise ValueError("variant must be 'raw' or 'clahe'")

    start = time.perf_counter()
    db = output / 'database.db'
    pc.extract_features(db, images, camera_mode=pc.CameraMode.SINGLE,
                        reader_options={'camera_model': config['camera_model']},
                        extraction_options={'num_threads': threads, 'max_image_size': config['max_image_size'],
                                            'sift': config['sift']},
                        device=pc.Device.cpu)
    # Guided matching keeps a dense distance matrix per thread; limit threads to bound memory.
    match_threads = min(threads, 2) if config['guided_matching'] else threads
    pc.match_exhaustive(db, matching_options={'num_threads': match_threads,
                                              'guided_matching': config['guided_matching']},
                        device=pc.Device.cpu)
    options = pc.IncrementalPipelineOptions({
        'num_threads': threads, 'random_seed': config['seed'], 'min_model_size': 3, 'max_num_models': 5,
        'mapper': config['mapper'], 'ba_global_max_num_iterations': config['ba_global_max_num_iterations']})
    models = pc.incremental_mapping(db, images, output / 'models', options=options)
    metrics = {'scene': source.parent.name, 'variant': variant, 'input_images': len(paths), 'fingerprint': digest,
               'config': cfg, 'seconds': time.perf_counter() - start, 'models': len(models), 'scale': 'arbitrary',
               'status': 'failed' if not models else 'reconstructed'}
    if not models:
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        return metrics

    rec = max(models.values(), key=lambda r: (r.num_reg_images(), r.num_points3D()))
    (output / 'selected').mkdir()
    rec.write(output / 'selected')

    # Quality filtering is explicit and does not change the saved COLMAP model.
    ids = sorted(rec.points3D)
    points = [rec.points3D[i] for i in ids]
    xyz = np.array([p.xyz for p in points])
    colors = np.array([p.color for p in points], dtype=np.uint8)
    err = np.array([p.error for p in points])
    track = np.array([p.track.length() for p in points])
    angles = triangulation_angles(rec)
    angle = np.array([angles[i] for i in ids])
    f = config['filter']
    keep = (np.isfinite(xyz).all(axis=1) & (err <= f['max_error_px']) & (track >= f['min_track_length'])
            & (angle >= f['min_triangulation_angle_deg']))
    np.savez_compressed(output / 'cloud.npz', xyz=xyz[keep], rgb=colors[keep], error=err[keep],
                        track=track[keep], angle=angle[keep].astype(np.float32))
    write_ply(output / 'cloud.ply', xyz[keep], colors[keep])

    with sqlite3.connect(db) as con:
        verified = con.execute('SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15').fetchone()[0]
    registered = [im for im in rec.images.values() if im.has_pose]
    cameras = [{'name': im.name, 'center': np.asarray(im.projection_center()).tolist()}
               for im in sorted(registered, key=lambda im: im.name)]
    metrics.update(
        registered_images=rec.num_reg_images(), points_raw=len(points), points_filtered=int(keep.sum()),
        mean_reprojection_px=float(rec.compute_mean_reprojection_error()),
        median_point_error_px=float(np.median(err)), p95_point_error_px=float(np.percentile(err, 95)),
        median_track_length=float(np.median(track)), mean_track_length_filtered=float(track[keep].mean()),
        observations_filtered=int(track[keep].sum()),
        median_triangulation_angle_deg=float(np.median(angle[keep])), verified_pairs=verified,
        filter=f, cameras=cameras,
        estimated_intrinsics=[{'model': c.model_name, 'params': c.params.tolist()} for c in rec.cameras.values()])
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ['config', 'cameras']}, indent=2), flush=True)
    return metrics


def cleanup(output):
    """Remove intermediate files that are not needed to inspect or re-check a run."""
    output = Path(output)
    for name in ('database.db', 'database.db-shm', 'database.db-wal'):
        (output / name).unlink(missing_ok=True)
    for name in ('models', 'images'):
        shutil.rmtree(output / name, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True, help='folder containing <Scene>/input/*.jpg')
    ap.add_argument('--out', type=Path, default=Path('results'))
    ap.add_argument('--scenes', nargs='+', default=SCENES)
    ap.add_argument('--variants', nargs='+', choices=['raw', 'clahe'], default=['raw', 'clahe'])
    ap.add_argument('--camera-model', choices=SUPPORTED_CAMERA_MODELS, default=DEFAULT_CONFIG['camera_model'])
    ap.add_argument('--guided-matching', action='store_true', help='more matches, much slower on CPU')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--keep-intermediate', action='store_true', help='keep database.db, all models and CLAHE images')
    a = ap.parse_args()
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    config['camera_model'] = a.camera_model
    config['guided_matching'] = a.guided_matching
    for s in a.scenes:
        for v in a.variants:
            out = a.out / s / v
            reused = (out / 'metrics.json').exists()
            run(a.data / s / 'input', out, v, config, a.threads)
            if not a.keep_intermediate and not reused:
                cleanup(out)
