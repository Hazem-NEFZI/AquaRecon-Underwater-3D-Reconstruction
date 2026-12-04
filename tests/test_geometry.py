"""Unit tests for the geometry used by densify.py and validate.py (run with: python -m pytest)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import densify  # noqa: E402
from geometry import (camera_to_world, opencv_calibration, pixel_rays, read_ply,  # noqa: E402
                      write_ply)
import validate  # noqa: E402


def test_rectification_and_inverse_pose():
    validate.check_rectification()


def test_colmap_models_match_opencv():
    validate.check_camera_conventions()


def test_unsupported_model_is_rejected():
    with pytest.raises(ValueError):
        opencv_calibration('FISHEYE', [1, 2, 3, 4])


def test_ply_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(50, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (50, 3)).astype(np.uint8)
    nrm = rng.normal(size=(50, 3)).astype(np.float32)
    write_ply(tmp_path / 'a.ply', xyz, rgb, nrm)
    data = read_ply(tmp_path / 'a.ply')
    np.testing.assert_array_equal(np.c_[data['x'], data['y'], data['z']], xyz)
    np.testing.assert_array_equal(np.c_[data['red'], data['green'], data['blue']], rgb)
    np.testing.assert_array_equal(np.c_[data['nx'], data['ny'], data['nz']], nrm)


def _synthetic_view(index, R, t, K, D, size):
    w, h = size
    image = np.zeros((h, w, 3), np.uint8)
    mx, my = cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)
    valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return densify.View(index, index + 1, f'{index}.jpg', K, D, R, t, w, h, image, image.copy(), valid,
                        pixel_rays(K, w, h))


@pytest.mark.parametrize('direction', ['right', 'left', 'down', 'up'])
def test_depth_maps_from_exact_disparity(direction):
    """Analytic disparities of a known surface must give back its depth in both views."""
    size = (320, 240)
    K = np.array([[260., 0, 159.5], [0, 260., 119.5], [0, 0, 1]])
    D = np.array([-0.04, 0.0, 0.0, 0.0, 0.0])
    Ra, _ = cv2.Rodrigues(np.array([0.05, -0.1, 0.02]))
    ta = np.array([0.1, -0.2, 0.3])
    baseline = {'right': [0.4, 0.03, 0.02], 'left': [-0.4, 0.02, 0.0],
                'down': [0.02, 0.4, 0.03], 'up': [0.0, -0.4, 0.02]}[direction]
    dR, _ = cv2.Rodrigues(np.array([0.03, 0.06, -0.02]))
    center_b = camera_to_world(np.array(baseline), Ra, ta)
    Rb = dR @ Ra
    tb = -Rb @ center_b
    va = _synthetic_view(0, Ra, ta, K, D, size)
    vb = _synthetic_view(1, Rb, tb, K, D, size)
    rect = densify.rectify(va, vb)
    assert rect is not None and rect['vertical'] == (direction in ('down', 'up'))
    assert abs(rect['zoom'] - 1.0) < 1e-12

    # Surface: a tilted plane in front of camera a, expressed in rectified frame 1.
    normal_c = np.array([0.1, -0.2, 1.0])
    normal_c /= np.linalg.norm(normal_c)
    offset = 4.0  # n . X = offset in camera-a coordinates

    def rectified_disparity(P_self, R_self, view, right):
        w, h = rect['size']
        v, u = np.indices((h, w), dtype=float)
        dirs_rect = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(P_self[:, :3]).T
        if right:
            # Rays of the rectified camera b, expressed in rectified frame 1 (same orientation,
            # optical centre shifted by the rectified baseline).
            centre = -np.linalg.solve(rect['P2'][:, :3], rect['P2'][:, 3])
        else:
            centre = np.zeros(3)
        n_rect = rect['R1'] @ normal_c
        lam = (offset - n_rect @ centre) / (dirs_rect @ n_rect)
        X = centre + lam[..., None] * dirs_rect
        hom = np.c_[X.reshape(-1, 3), np.ones(X[..., 0].size)]
        p1 = hom @ rect['P1'].T
        p2 = hom @ rect['P2'].T
        axis = 1 if rect['vertical'] else 0
        d = p1[:, axis] / p1[:, 2] - p2[:, axis] / p2[:, 2]
        d = d.reshape(h, w)
        return -d if right else d

    dl = rectified_disparity(rect['P1'], rect['R1'], va, right=False)
    dr = rectified_disparity(rect['P2'], rect['R2'], vb, right=True)
    depth_a = densify._depth_for_view(va, va, rect, dl, rect['P1'], rect['R1'], right=False)
    depth_b = densify._depth_for_view(vb, va, rect, dr, rect['P2'], rect['R2'], right=True)

    for view, depth in ((va, depth_a), (vb, depth_b)):
        rays = view.rays
        # Ground truth: intersect each pixel ray with the plane (expressed in this camera).
        R_rel = view.R @ va.R.T
        t_rel = view.t - R_rel @ va.t
        n_view = R_rel @ normal_c
        off_view = offset + n_view @ t_rel
        truth = off_view / (rays @ n_view)
        finite = np.isfinite(depth)
        assert finite.mean() > 0.5, f'too few valid pixels ({finite.mean():.2f})'
        # Nearest-pixel disparity sampling limits accuracy to a fraction of a percent.
        rel = np.abs(depth[finite] - truth[finite]) / truth[finite]
        assert np.median(rel) < 2e-3
        assert np.percentile(rel, 99) < 1e-2


def test_fusion_keeps_consistent_and_drops_inconsistent():
    size = (64, 48)
    K = np.array([[60., 0, 31.5], [0, 60., 23.5], [0, 0, 1]])
    D = np.zeros(5)
    views = []
    for i, x in enumerate([-0.3, 0.0, 0.3]):
        R = np.eye(3)
        t = -np.array([x, 0.0, 0.0])
        views.append(_synthetic_view(i, R, t, K, D, size))
    # Fronto-parallel plane at z = 5: exact depth maps in all views.
    depth = [np.full((size[1], size[0]), 5.0) for _ in views]
    depth[1][10:20, 10:20] = 7.0  # corrupt a patch of view 1
    covisible = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
    opts = {**densify.DEFAULTS, 'fusion_stride': 1, 'min_consistent': 2}
    xyz, _, _, support = densify.fuse(views, depth, covisible, opts)
    assert len(xyz) > 0
    np.testing.assert_allclose(xyz[:, 2], 5.0, atol=1e-9)
    assert (support >= 3).all()


def _synthetic_reconstruction():
    options = pc.SyntheticDatasetOptions()
    options.num_rigs = 1
    options.num_frames_per_rig = 6
    options.num_points3D = 60
    return pc.synthesize_dataset(options)


def test_dense_agreement_scores_a_perfect_cloud():
    rec = _synthetic_reconstruction()
    xyz = np.array([p.xyz for p in rec.points3D.values()])
    result = validate.dense_agreement(rec, xyz, downscale=1)
    assert result['sparse_observations'] == sum(p.track.length() for p in rec.points3D.values())
    assert result['covered_percent'] == 100.0
    assert result['median_abs_relative_depth_error'] < 1e-9
    assert result['in_front_beyond_5pct'] == 0.0


def test_dense_agreement_flags_floaters_and_holes():
    rec = _synthetic_reconstruction()
    xyz = np.array([p.xyz for p in rec.points3D.values()])
    # Put a floater halfway along every camera's ray to every surface point: each sparse
    # observation is then occluded in its own view by a point at half its depth.
    floaters = np.concatenate([np.asarray(im.projection_center()) + 0.5 * (xyz - im.projection_center())
                               for im in rec.images.values()])
    result = validate.dense_agreement(rec, np.r_[xyz, floaters], downscale=1)
    assert result['covered_percent'] == 100.0
    assert result['in_front_beyond_5pct'] > 99.0
    empty = validate.dense_agreement(rec, np.empty((0, 3)))
    assert empty['covered_percent'] == 0.0
