"""Geometry self-tests and integrity checks of saved runs, without ground-truth claims.

Usage:
    python validate.py                  # checks every <Scene>/<variant>/ run next to this file
    python validate.py --results DIR    # checks runs saved under DIR/<Scene>/<variant>/
"""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import pycolmap as pc

from geometry import opencv_calibration, pose_matrices, project_pinhole, world_to_camera


def check_rectification():
    """Signed horizontal/vertical rectification and the inverse pose transform used by densify.py."""
    K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])
    points = np.array([[.2, .1, 3], [-.3, .2, 5], [.4, -.3, 4.]])
    for t in [np.array([-.2, 0, 0]), np.array([0, -.2, 0]), np.array([.2, 0, 0]), np.array([0, .2, 0])]:
        R1, R2, P1, P2, Q, *_ = cv2.stereoRectify(K, np.zeros(5), K, np.zeros(5), (640, 480), np.eye(3), t.reshape(3, 1))
        a = points @ R1.T
        b = (points + t) @ R2.T
        pa = a @ P1[:, :3].T
        pa = pa[:, :2] / pa[:, 2:3]
        pb = b @ P2[:, :3].T
        pb = pb[:, :2] / pb[:, 2:3]
        axis = int(abs(P2[1, 3]) > abs(P2[0, 3]))
        d = pa[:, axis] - pb[:, axis]
        h = np.c_[pa, d, np.ones(len(d))] @ Q.T
        np.testing.assert_allclose(h[:, :3] / h[:, 3:4], a, atol=1e-9)
    R, _ = cv2.Rodrigues(np.array([.2, -.3, .1]))
    t = np.array([.4, .5, .2])
    r, _ = cv2.Rodrigues(np.array([.1, .2, 0.]))
    rect = (points @ R.T + t) @ r.T
    np.testing.assert_allclose((rect @ r - t) @ R, points, atol=1e-10)


def check_camera_conventions():
    """COLMAP camera models must project exactly like the OpenCV calibration derived from them."""
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-.8, .8, (200, 2)), np.ones(200)] * rng.uniform(1, 5, (200, 1))
    params = {
        'SIMPLE_PINHOLE': [600, 640, 360],
        'PINHOLE': [600, 610, 641, 359],
        'SIMPLE_RADIAL': [600, 640, 360, -0.05],
        'RADIAL': [600, 640, 360, -0.1, 0.03],
        'OPENCV': [600, 605, 642, 357, -0.1, 0.03, 0.001, -0.002],
    }
    for model, p in params.items():
        cam = pc.Camera(model=model, width=1280, height=720, params=p)
        K, D = opencv_calibration(model, cam.params)
        ours, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
        theirs = np.array([cam.img_from_cam(x) for x in pts])
        # COLMAP puts the centre of the top-left pixel at (0.5, 0.5); OpenCV at (0, 0).
        np.testing.assert_allclose(ours.reshape(-1, 2) + 0.5, theirs, atol=1e-6)


def filtered_sparse(rec, max_error=2.0, min_track=3):
    return {pid: p for pid, p in rec.points3D.items() if p.error <= max_error and p.track.length() >= min_track}


def dense_agreement(rec, xyz, downscale=4, max_error=2.0, min_track=3):
    """Agreement between a dense cloud and the independent multi-view sparse points.

    The dense cloud is rendered into every registered view as a front-most depth buffer at
    1/``downscale`` resolution. At every filtered sparse observation (>= ``min_track`` views,
    <= ``max_error`` px) the rendered depth is compared with the sparse depth. Dense points
    floating in front of the surface appear as negative relative errors.
    """
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    sparse = filtered_sparse(rec, max_error, min_track)
    rel = []
    observations = 0
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cam = rec.cameras[im.camera_id]
        K, _ = opencv_calibration(cam.model_name, cam.params)
        R, t = pose_matrices(im)
        h, w = int(np.ceil(cam.height / downscale)), int(np.ceil(cam.width / downscale))
        ids = [o.point3D_id for o in im.points2D if o.has_point3D() and o.point3D_id in sparse]
        if not ids:
            continue
        observations += len(ids)
        zbuf = np.full(h * w, np.inf)
        if len(xyz):
            uv, z = project_pinhole(world_to_camera(xyz, R, t), K)
            cx, cy, ok = _cells(uv, z, w, h, downscale)
            np.minimum.at(zbuf, cy[ok] * w + cx[ok], z[ok])
        s_xyz = np.array([sparse[i].xyz for i in ids])
        uv, z = project_pinhole(world_to_camera(s_xyz, R, t), K)
        cx, cy, ok = _cells(uv, z, w, h, downscale)
        zd = zbuf[cy[ok] * w + cx[ok]]
        found = np.isfinite(zd)
        rel.append((zd[found] - z[ok][found]) / z[ok][found])
    rel = np.concatenate(rel) if rel else np.empty(0)
    a = np.abs(rel)
    pct = lambda mask: round(100.0 * float(mask.mean()), 2) if len(rel) else 0.0
    return {
        'sparse_observations': int(observations),
        'covered_percent': round(100.0 * len(rel) / max(observations, 1), 2),
        'median_abs_relative_depth_error': float(np.median(a)) if len(a) else None,
        'within_1pct': pct(a <= 0.01),
        'within_2pct': pct(a <= 0.02),
        'beyond_10pct': pct(a > 0.10),
        'in_front_beyond_5pct': pct(rel < -0.05),
        'downscale': downscale,
    }


def _cells(uv, z, w, h, downscale):
    with np.errstate(invalid='ignore'):
        ok = (z > 0) & np.isfinite(uv).all(axis=1)
        cx = np.floor((np.where(ok, uv[:, 0], 0) + 0.5) / downscale).astype(np.int64)
        cy = np.floor((np.where(ok, uv[:, 1], 0) + 0.5) / downscale).astype(np.int64)
    ok &= (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
    return cx, cy, ok


def audit(root):
    checks = []
    for file in sorted(Path(root).glob('*/*/metrics.json')):
        m = json.loads(file.read_text())
        p = file.parent
        if m['status'] != 'reconstructed':
            checks.append({'run': m['scene'] + '/' + m['variant'], 'status': 'failed reconstruction'})
            continue
        rec = pc.Reconstruction(str(p / 'selected'))
        cloud = np.load(p / 'cloud.npz')
        assert rec.num_reg_images() == m['registered_images'], f'{p}: registered image count changed'
        assert len(cloud['xyz']) == m['points_filtered'], f'{p}: filtered cloud size mismatch'
        max_error = m.get('filter', {}).get('max_error_px', 2.0)
        min_track = m.get('filter', {}).get('min_track_length', 3)
        min_angle = m.get('filter', {}).get('min_triangulation_angle_deg', 0.0)
        assert np.isfinite(cloud['xyz']).all() and (cloud['error'] <= max_error).all() and (cloud['track'] >= min_track).all()
        if 'angle' in cloud:
            assert (cloud['angle'] >= min_angle).all()
        residuals = []
        negative = 0
        for im in rec.images.values():
            if not im.has_pose:
                continue
            cam = rec.cameras[im.camera_id]
            pose = im.cam_from_world()
            for obs in im.points2D:
                if not obs.has_point3D():
                    continue
                point = pose * rec.points3D[obs.point3D_id].xyz
                negative += point[2] <= 0
                predicted = cam.img_from_cam(point)
                residuals.append(float(np.linalg.norm(predicted - obs.xy)))
        assert negative == 0, f'{p}: observation behind a camera'
        assert np.isfinite(residuals).all()
        names = {im.name.rsplit('.', 1)[0] for im in rec.images.values() if im.has_pose}
        missing = [q['name'] for q in m['config']['inputs'] if q['name'].rsplit('.', 1)[0] not in names]
        entry = {'run': m['scene'] + '/' + m['variant'], 'observations_checked': len(residuals),
                 'observation_rmse_px': float(np.sqrt(np.mean(np.square(residuals)))),
                 'negative_depth_observations': int(negative), 'unregistered': missing, 'status': 'passed'}
        if (p / 'dense.npz').exists():
            dense = np.load(p / 'dense.npz')
            assert np.isfinite(dense['xyz']).all(), f'{p}: non-finite dense point'
            entry['dense_points'] = int(len(dense['xyz']))
            entry['dense_sparse_agreement'] = dense_agreement(rec, dense['xyz'])
        checks.append(entry)
    return checks


def main():
    parser = argparse.ArgumentParser(description='Run geometry self-tests and audit saved runs.')
    here = Path(__file__).resolve().parent
    parser.add_argument('--results', type=Path, default=here, help='folder holding <Scene>/<variant>/ runs')
    parser.add_argument('--out', type=Path, help='where to write validation.json (default: <results>/validation.json)')
    args = parser.parse_args()
    check_rectification()
    check_camera_conventions()
    runs = audit(args.results)
    if not runs:
        raise SystemExit(f'No runs found under {args.results} (expected <Scene>/<variant>/metrics.json)')
    result = {'synthetic_geometry_tests': 'passed: signed horizontal and vertical stereo, inverse pose transform, '
                                          'COLMAP/OpenCV camera model equivalence',
              'runs': runs}
    out = args.out or args.results / 'validation.json'
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
