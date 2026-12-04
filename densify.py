"""Multi-view stereo densification on CPU, using the cameras estimated by structure-from-motion.

Pipeline
1. View selection: stereo pairs are chosen by covisibility (shared sparse points) and the
   triangulation angle of those points, instead of simply pairing consecutive images.
2. Pairwise stereo: each pair is rectified straight from the distorted photographs, matched with
   OpenCV SGBM in both directions inside a disparity range derived from the sparse points the two
   views share, and checked for left/right consistency, texture and valid remapping.
   Every pair yields depth hypotheses for *both* of its views.
3. Per-view depth maps: the hypotheses of each view are combined by a per-pixel median.
4. Multi-view fusion: a pixel survives only if its 3D point agrees, in depth and in reprojection,
   with the depth maps of at least ``min_consistent`` other views. Agreeing estimates are averaged,
   which also reduces noise. The fused points are merged on a voxel grid sized from the ground
   sampling distance, and isolated points are removed.

The result is a multi-view fused point cloud with normals, in the arbitrary SfM scale. It is still
not a certified measurement: no ground truth or refraction model is available.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

from geometry import (camera_to_world, opencv_calibration, pixel_rays, pose_matrices,
                      project_pinhole, world_to_camera, write_ply)
from validate import dense_agreement

DEFAULTS = dict(
    neighbors=3,          # stereo partners per reference view
    min_shared=40,        # minimum sparse points shared by a pair
    min_angle=2.0,        # degrees; below this depth is poorly conditioned
    good_angle=6.0,       # degrees; full score from here ...
    max_angle=35.0,       # ... up to here, then a soft penalty
    max_disparities=384,  # SGBM search budget (pixels)
    block_size=5,
    uniqueness=10,
    texture_var=12.0,     # minimum local intensity variance (grey levels^2)
    lr_tolerance=1.0,     # pixels
    depth_tolerance=0.01, # relative depth agreement for multi-view consistency
    reproj_tolerance=1.5, # pixels, forward-backward reprojection
    min_consistent=3,     # other views that must agree with a pixel (4-view support)
    fusion_stride=2,      # fuse every n-th pixel of every depth map
    voxel_pixels=3.0,     # voxel edge in units of median ground sampling distance
)


@dataclass
class View:
    index: int
    image_id: int
    name: str
    K: np.ndarray
    D: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int
    image: np.ndarray        # original (distorted) BGR photograph
    undistorted: np.ndarray  # BGR resampled to the pinhole camera K
    valid: np.ndarray        # pixels of the undistorted image that come from inside the photo
    rays: np.ndarray         # (h, w, 3) pinhole rays with z = 1

    @property
    def center(self):
        return -self.R.T @ self.t


def find_image(folder, name):
    folder = Path(folder)
    stem = Path(name).stem
    for candidate in [folder / name, *(folder / (stem + ext) for ext in ('.jpg', '.JPG', '.jpeg', '.png', '.PNG'))]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'No image for {name} in {folder}')


def load_views(rec, image_dir):
    views = []
    registered = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
    for index, im in enumerate(registered):
        cam = rec.cameras[im.camera_id]
        K, D = opencv_calibration(cam.model_name, cam.params)
        R, t = pose_matrices(im)
        image = cv2.imread(str(find_image(image_dir, im.name)), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (cam.height, cam.width):
            raise ValueError(f'{im.name}: image size does not match its camera ({cam.width}x{cam.height})')
        mx, my = cv2.initUndistortRectifyMap(K, D, None, K, (cam.width, cam.height), cv2.CV_32FC1)
        undistorted = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = (mx >= 0) & (mx <= cam.width - 1) & (my >= 0) & (my <= cam.height - 1)
        views.append(View(index, im.image_id, im.name, K, D, R, t, cam.width, cam.height, image, undistorted,
                          valid, pixel_rays(K, cam.width, cam.height)))
    return views


def pair_statistics(rec, views, max_error=2.0):
    """Shared sparse points (reprojection error <= max_error) and their median triangulation angle per view pair."""
    by_id = {v.image_id: v.index for v in views}
    centers = np.array([v.center for v in views])
    shared = {}
    for pid, point in rec.points3D.items():
        if point.track.length() < 2 or point.error > max_error:
            continue
        ids = sorted({by_id[e.image_id] for e in point.track.elements if e.image_id in by_id})
        xyz = np.asarray(point.xyz)
        rays = centers[ids] - xyz
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                angle = np.degrees(np.arccos(np.clip(rays[a] @ rays[b], -1.0, 1.0)))
                shared.setdefault((ids[a], ids[b]), []).append((pid, angle))
    stats = {}
    for pair, items in shared.items():
        stats[pair] = {'points': np.array([p for p, _ in items]), 'angle': float(np.median([a for _, a in items]))}
    return stats


def pair_score(n, angle, opts):
    if n < opts['min_shared'] or angle < opts['min_angle']:
        return 0.0
    weight = min(1.0, angle / opts['good_angle'])
    if angle > opts['max_angle']:
        weight *= float(np.exp(-0.5 * ((angle - opts['max_angle']) / 10.0) ** 2))
    return n * weight


def select_pairs(stats, views, opts):
    """Pick up to ``neighbors`` partners per view by score, skipping pairs that cannot be rectified.

    Planar rectification fails when one camera lies (nearly) in front of the other, e.g. a diver
    swimming forward; such pairs are replaced by the next best partner instead of being lost.
    """
    partners = {i: [] for i in range(len(views))}
    for (a, b), s in stats.items():
        score = pair_score(len(s['points']), s['angle'], opts)
        if score > 0:
            partners[a].append((score, b))
            partners[b].append((score, a))
    rectifiable = {}
    pairs = set()
    for i, items in partners.items():
        chosen = 0
        for _, j in sorted(items, reverse=True):
            if chosen == opts['neighbors']:
                break
            key = (min(i, j), max(i, j))
            if key not in rectifiable:
                rectifiable[key] = rectify(views[key[0]], views[key[1]]) is not None
            if rectifiable[key]:
                pairs.add(key)
                chosen += 1
    return sorted(pairs)


def _sgbm(min_disparity, num_disparities, opts):
    block = opts['block_size']
    return cv2.StereoSGBM_create(minDisparity=int(min_disparity), numDisparities=int(num_disparities), blockSize=block,
                                 P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=-1,
                                 uniquenessRatio=opts['uniqueness'], speckleWindowSize=100, speckleRange=2,
                                 preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def _padded_sgbm(left, right, min_disparity, num_disparities, opts):
    """SGBM disparity (float, pixels) for every column of ``left``.

    OpenCV only evaluates columns in [maxD, width + minD); padding both images makes the
    whole frame searchable. Matches that land in the padding are rejected later by the
    validity and left/right checks.
    """
    pad_left = max(min_disparity + num_disparities, 0)
    pad_right = max(-min_disparity, 0)
    border = (0, 0, pad_left, pad_right)
    l = cv2.copyMakeBorder(left, *border, cv2.BORDER_CONSTANT, value=0)
    r = cv2.copyMakeBorder(right, *border, cv2.BORDER_CONSTANT, value=0)
    disparity = _sgbm(min_disparity, num_disparities, opts).compute(l, r).astype(np.float32) / 16.0
    return disparity[:, pad_left:pad_left + left.shape[1]]


def _local_variance(gray):
    g = gray.astype(np.float32)
    return cv2.blur(g * g, (7, 7)) - cv2.blur(g, (7, 7)) ** 2


def _border_rays(view, samples=64):
    """Pinhole rays (z = 1) through the border of the undistorted image."""
    w, h = view.width - 1, view.height - 1
    s = np.linspace(0.0, 1.0, samples)
    u = np.r_[s * w, np.full(samples, w), s[::-1] * w, np.zeros(samples)]
    v = np.r_[np.zeros(samples), s * h, np.full(samples, h), s[::-1] * h]
    return np.stack([(u - view.K[0, 2]) / view.K[0, 0], (v - view.K[1, 2]) / view.K[1, 1], np.ones_like(u)], 1)


def rectify(va, vb, max_area_ratio=2.0, min_zoom=0.5):
    """Rectify view b against view a, keeping roughly the original resolution.

    OpenCV's Bouguet method supplies the rectifying rotations. The rectified cameras are then
    rebuilt with the original focal length on a canvas that holds both rotated images (``alpha=0``
    instead crops to the common valid area, which zooms in by up to tens of times when the views
    must be rotated). The canvas is shrunk if it would exceed ``max_area_ratio`` times the
    original image area. Returns None when the pair cannot be rectified at >= ``min_zoom``.
    """
    R = vb.R @ va.R.T
    t = vb.t - R @ va.t
    size = (va.width, va.height)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(va.K, va.D, vb.K, vb.D, size, R, t.reshape(3, 1),
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
    vertical = bool(abs(P2[1, 3]) > abs(P2[0, 3]))
    # Baseline in the rectified frame: P2 = Kr [I | T] with T along a single axis.
    baseline = P2[1, 3] / P2[1, 1] if vertical else P2[0, 3] / P2[0, 0]
    extents = []
    for view, Rr in ((va, R1), (vb, R2)):
        rays = _border_rays(view) @ Rr.T
        if (rays[:, 2] <= 1e-6).any():
            return None  # part of the image would project behind the rectified camera
        xy = rays[:, :2] / rays[:, 2:3]
        extents.append((xy.min(0), xy.max(0)))
    (lo_a, hi_a), (lo_b, hi_b) = extents
    stereo_axis, other_axis = (1, 0) if vertical else (0, 1)
    lo, hi = np.zeros(2), np.zeros(2)
    lo[stereo_axis] = min(lo_a[stereo_axis], lo_b[stereo_axis])  # union along the epipolar lines
    hi[stereo_axis] = max(hi_a[stereo_axis], hi_b[stereo_axis])
    lo[other_axis] = max(lo_a[other_axis], lo_b[other_axis])     # rows (or columns) seen by both
    hi[other_axis] = min(hi_a[other_axis], hi_b[other_axis])
    if (hi <= lo).any():
        return None
    focal = 0.5 * (va.K[0, 0] + va.K[1, 1])
    area = (hi - lo).prod() * focal ** 2
    zoom = min(1.0, np.sqrt(max_area_ratio * va.width * va.height / area))
    if zoom < min_zoom:
        return None
    focal *= zoom
    width, height = (int(np.ceil((hi - lo)[0] * focal)) + 1, int(np.ceil((hi - lo)[1] * focal)) + 1)
    cx, cy = -lo[0] * focal, -lo[1] * focal
    Kr = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])
    P1 = np.c_[Kr, np.zeros(3)]
    P2 = P1.copy()
    P2[1 if vertical else 0, 3] = focal * baseline
    # Q maps (x, y, d, 1) with d = x1 - x2 (or y1 - y2) to homogeneous rectified-frame-1 coordinates.
    Q = np.array([[1.0, 0.0, 0.0, -cx], [0.0, 1.0, 0.0, -cy], [0.0, 0.0, 0.0, focal], [0.0, 0.0, -1.0 / baseline, 0.0]])
    return dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, vertical=vertical, size=(width, height), zoom=float(zoom))


def sparse_disparities(rect, va, xyz):
    """Signed disparities of world points in the rectified pair (along the stereo axis)."""
    r = world_to_camera(xyz, va.R, va.t) @ rect['R1'].T
    h = np.c_[r, np.ones(len(r))]
    p1 = h @ rect['P1'].T
    p2 = h @ rect['P2'].T
    axis = 1 if rect['vertical'] else 0
    front = (p1[:, 2] > 0) & (p2[:, 2] > 0)
    return (p1[front, axis] / p1[front, 2]) - (p2[front, axis] / p2[front, 2])


def disparity_search(disparities, opts):
    """Choose an SGBM range covering the sparse disparities with a generous depth margin."""
    sign = 1.0 if np.median(disparities) >= 0 else -1.0
    mag = np.abs(disparities)
    low, high = np.percentile(mag, [2, 98])
    low, high = low / 1.5, high * 1.6 + 8  # depths from ~0.6x nearest to 1.5x farthest sparse point
    span = int(np.ceil((high - low) / 16.0) * 16)
    span = int(min(max(span, 64), opts['max_disparities']))
    if sign > 0:
        minimum = int(np.floor(low))
    else:
        minimum = int(np.floor(-low)) - span + 1
    return minimum, span, sign


def stereo_pair(va, vb, stats, rec_xyz, opts):
    rect = rectify(va, vb)
    if rect is None:
        return None, None, {'status': 'rectification degenerate (epipole too close to the image)'}
    size = rect['size']
    disp = sparse_disparities(rect, va, rec_xyz[stats['points']])
    if len(disp) < opts['min_shared']:
        return None, None, {'status': 'too few sparse points in front of both rectified cameras'}
    md, nd, _ = disparity_search(disp, opts)

    rectified, valid = [], []
    for view, Rr, Pr in ((va, rect['R1'], rect['P1']), (vb, rect['R2'], rect['P2'])):
        mx, my = cv2.initUndistortRectifyMap(view.K, view.D, Rr, Pr, size, cv2.CV_32FC1)
        rectified.append(cv2.remap(view.image, mx, my, cv2.INTER_LINEAR))
        valid.append((mx >= 1) & (mx <= view.width - 2) & (my >= 1) & (my <= view.height - 2))
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in rectified]
    if rect['vertical']:  # make the stereo axis horizontal for SGBM
        gray = [g.T.copy() for g in gray]
        valid = [m.T.copy() for m in valid]
    clahe = cv2.createCLAHE(2.0, (8, 8))
    g1, g2 = clahe.apply(gray[0]), clahe.apply(gray[1])

    dl = _padded_sgbm(g1, g2, md, nd, opts)
    mr = -(md + nd - 1)
    dr = _padded_sgbm(g2, g1, mr, nd, opts)
    height, width = dl.shape
    yy, xx = np.indices(dl.shape)
    ok_l = (dl > md) & (dl < md + nd - 1)
    ok_r = (dr > mr) & (dr < mr + nd - 1)
    # Left/right consistency in both directions.
    xr = np.rint(xx - dl).astype(int)
    inside = (xr >= 0) & (xr < width)
    xr = np.clip(xr, 0, width - 1)
    ok_l &= inside & ok_r[yy, xr] & (np.abs(dl + dr[yy, xr]) <= opts['lr_tolerance']) & valid[1][yy, xr]
    xl = np.rint(xx - dr).astype(int)
    inside = (xl >= 0) & (xl < width)
    xl = np.clip(xl, 0, width - 1)
    ok_r &= inside & ok_l[yy, xl] & (np.abs(dr + dl[yy, xl]) <= opts['lr_tolerance']) & valid[0][yy, xl]
    ok_l &= valid[0] & (_local_variance(gray[0]) > opts['texture_var'])
    ok_r &= valid[1] & (_local_variance(gray[1]) > opts['texture_var'])
    dl[~ok_l] = np.nan
    dr[~ok_r] = np.nan
    if rect['vertical']:
        dl, dr = dl.T, dr.T

    depth_a = _depth_for_view(va, va, rect, dl, rect['P1'], rect['R1'], right=False)
    depth_b = _depth_for_view(vb, va, rect, dr, rect['P2'], rect['R2'], right=True)
    report = {'status': 'ok', 'disparity_range': [md, md + nd - 1], 'vertical': rect['vertical'],
              'rectified_size': list(size), 'zoom': round(rect['zoom'], 3),
              'valid_a': int(np.isfinite(depth_a).sum()), 'valid_b': int(np.isfinite(depth_b).sum())}
    preview = (rectified, dl, rect['vertical'])
    return (depth_a, depth_b), preview, report


def _depth_for_view(view, ref, rect, disparity, P, Rr, right):
    """Sample a rectified disparity map on the undistorted pixel grid of ``view``.

    ``ref`` is the first (left) view of the pair whose rectified frame ``Q`` reconstructs into.
    The point is reconstructed exactly on the pixel's own ray, so depth is that ray's z.
    """
    rays = view.rays.reshape(-1, 3)
    pr = rays @ (P[:, :3] @ Rr).T
    with np.errstate(divide='ignore', invalid='ignore'):
        u = pr[:, 0] / pr[:, 2]
        v = pr[:, 1] / pr[:, 2]
    h, w = disparity.shape
    inside = (pr[:, 2] > 0) & np.isfinite(u) & np.isfinite(v)
    inside[inside] = (u[inside] > -0.5) & (u[inside] < w - 0.5) & (v[inside] > -0.5) & (v[inside] < h - 0.5)
    ui = np.zeros(len(u), np.int64)
    vi = np.zeros(len(v), np.int64)
    ui[inside] = np.rint(u[inside])
    vi[inside] = np.rint(v[inside])
    d = np.full(len(rays), np.nan)
    d[inside] = disparity[vi[inside], ui[inside]]
    if right:  # right-view disparity is the negated left-view disparity
        d = -d
        if rect['vertical']:
            v = v + d
        else:
            u = u + d
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        hom = np.stack([u, v, d, np.ones_like(d)], axis=1) @ rect['Q'].T
        rect_xyz = hom[:, :3] / hom[:, 3:4]
    world = camera_to_world(rect_xyz @ rect['R1'], ref.R, ref.t)
    depth = world_to_camera(world, view.R, view.t)[:, 2]
    with np.errstate(invalid='ignore'):
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    depth = depth.reshape(view.height, view.width)
    depth[~view.valid] = np.nan
    return depth


def combine_hypotheses(hypotheses, shape):
    """Per-pixel median of the depth estimates a view received from its stereo pairs."""
    if not hypotheses:
        return np.full(shape, np.nan)
    if len(hypotheses) == 1:
        return hypotheses[0]
    stack = np.stack(hypotheses)
    finite = np.isfinite(stack)
    out = np.full(shape, np.nan)
    any_valid = finite.any(axis=0)
    # nanmedian warns on all-NaN columns; evaluate it only where a value exists.
    out[any_valid] = np.nanmedian(stack[:, any_valid], axis=0)
    return out


def depth_normals(view, depth):
    """Camera-facing unit normals from a depth map (NaN where neighbours are missing)."""
    X = depth[..., None] * view.rays
    dx = np.full_like(X, np.nan)
    dy = np.full_like(X, np.nan)
    dx[:, 1:-1] = X[:, 2:] - X[:, :-2]
    dy[1:-1] = X[2:] - X[:-2]
    n = np.cross(dx, dy)
    with np.errstate(invalid='ignore', divide='ignore'):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        flip = np.sum(n * X, axis=-1) > 0
    n[flip] *= -1
    return n


def fuse(views, depth_maps, covisible, opts):
    """Multi-view geometric consistency check and averaging (all views share one scale)."""
    stride = opts['fusion_stride']
    normals = [depth_normals(v, d) for v, d in zip(views, depth_maps)]
    out_xyz, out_rgb, out_n, out_support = [], [], [], []
    for i, vi in enumerate(views):
        rows, cols = np.nonzero(np.isfinite(depth_maps[i]))
        keep = (rows % stride == 0) & (cols % stride == 0)
        rows, cols = rows[keep], cols[keep]
        if len(rows) == 0:
            continue
        pix = np.stack([cols, rows], axis=1).astype(np.float64)
        Xc = depth_maps[i][rows, cols, None] * vi.rays[rows, cols]
        Xw = camera_to_world(Xc, vi.R, vi.t)
        sum_x = Xw.copy()
        sum_c = vi.undistorted[rows, cols].astype(np.float64)
        count = np.zeros(len(rows), int)
        for k in covisible[i]:
            vk = views[k]
            uv, z = project_pinhole(world_to_camera(Xw, vk.R, vk.t), vk.K)
            with np.errstate(invalid='ignore'):
                inside = ((z > 0) & (uv[:, 0] > -0.5) & (uv[:, 0] < vk.width - 0.5)
                          & (uv[:, 1] > -0.5) & (uv[:, 1] < vk.height - 0.5))
            idx = np.nonzero(inside)[0]
            uu, vv = np.rint(uv[idx, 0]).astype(int), np.rint(uv[idx, 1]).astype(int)
            dk = depth_maps[k][vv, uu]
            ok = np.isfinite(dk) & (np.abs(dk - z[idx]) <= opts['depth_tolerance'] * z[idx])
            idx, uu, vv, dk = idx[ok], uu[ok], vv[ok], dk[ok]
            back = camera_to_world(dk[:, None] * vk.rays[vv, uu], vk.R, vk.t)
            uv_back, z_back = project_pinhole(world_to_camera(back, vi.R, vi.t), vi.K)
            ok = (z_back > 0) & (np.linalg.norm(uv_back - pix[idx], axis=1) <= opts['reproj_tolerance'])
            idx, uu, vv, back = idx[ok], uu[ok], vv[ok], back[ok]
            count[idx] += 1
            sum_x[idx] += back
            sum_c[idx] += vk.undistorted[vv, uu]
        keep = count >= opts['min_consistent']
        n = normals[i][rows[keep], cols[keep]]
        n_world = n @ vi.R  # camera-to-world rotation of directions
        out_xyz.append(sum_x[keep] / (count[keep, None] + 1))
        out_rgb.append(sum_c[keep] / (count[keep, None] + 1))
        out_n.append(n_world)
        out_support.append(count[keep] + 1)
    if not out_xyz:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)), np.empty(0, int)
    return (np.concatenate(out_xyz), np.concatenate(out_rgb)[:, ::-1], np.concatenate(out_n),
            np.concatenate(out_support))


def voxel_merge(xyz, rgb, normals, support, voxel):
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    weights = support.astype(np.float64)

    def average(values):
        out = np.zeros((len(counts), values.shape[1]))
        np.add.at(out, inverse, values * weights[:, None])
        return out

    wsum = np.zeros(len(counts))
    np.add.at(wsum, inverse, weights)
    m_xyz = average(xyz) / wsum[:, None]
    m_rgb = average(rgb) / wsum[:, None]
    finite_n = np.where(np.isfinite(normals), normals, 0.0)
    m_n = average(finite_n)
    with np.errstate(invalid='ignore', divide='ignore'):
        m_n /= np.linalg.norm(m_n, axis=1, keepdims=True)
    m_support = np.zeros(len(counts), int)
    np.add.at(m_support, inverse, support)
    return m_xyz, m_rgb, m_n, m_support


def remove_isolated(xyz, k=8, sigma=2.5):
    if len(xyz) <= k:
        return np.ones(len(xyz), bool)
    dist, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    mean = dist[:, 1:].mean(axis=1)
    return mean <= np.mean(mean) + sigma * np.std(mean)


def write_preview(preview, out_dir):
    """Save a rectified pair and its colour-coded disparity map (dark where rejected)."""
    rectified, disparity, vertical = preview
    pair_image = np.vstack(rectified) if vertical else np.hstack(rectified)
    cv2.imwrite(str(Path(out_dir) / 'rectified.jpg'), pair_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    finite = np.isfinite(disparity)
    vis = np.zeros(disparity.shape, np.uint8)
    if finite.any():
        lo, hi = np.percentile(np.abs(disparity[finite]), [1, 99])
        vis[finite] = np.clip((np.abs(disparity[finite]) - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    vis[~finite] = (31, 23, 15)
    cv2.imwrite(str(Path(out_dir) / 'disparity.jpg'), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


def dense(model_dir, originals, out_dir=None, **overrides):
    opts = {**DEFAULTS, **overrides}
    model_dir, originals = Path(model_dir), Path(originals)
    out_dir = Path(out_dir) if out_dir else model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rec = pc.Reconstruction(str(model_dir / 'selected'))
    views = load_views(rec, originals)
    if len(views) < 2:
        raise ValueError('Need at least two registered views')
    point_ids = np.array(sorted(rec.points3D))
    rec_xyz_all = np.array([rec.points3D[p].xyz for p in point_ids])
    lookup = {pid: i for i, pid in enumerate(point_ids)}
    stats = pair_statistics(rec, views)
    for s in stats.values():
        s['points'] = np.array([lookup[p] for p in s['points']])
    pairs = select_pairs(stats, views, opts)
    hypotheses = [[] for _ in views]
    reports = []
    best_preview, best_valid = None, -1
    for a, b in pairs:
        depths, preview, report = stereo_pair(views[a], views[b], stats[(a, b)], rec_xyz_all, opts)
        report.update(images=[views[a].name, views[b].name], shared_points=len(stats[(a, b)]['points']),
                      median_angle_deg=round(stats[(a, b)]['angle'], 2))
        reports.append(report)
        print('pair', views[a].name, views[b].name, report['status'], report.get('valid_a'), report.get('valid_b'), flush=True)
        if depths is None:
            continue
        hypotheses[a].append(depths[0])
        hypotheses[b].append(depths[1])
        if report['valid_a'] > best_valid:  # keep the most productive pair as the example figure
            best_preview, best_valid = preview, report['valid_a']
    if best_preview is not None:
        write_preview(best_preview, out_dir)
    depth_maps = [combine_hypotheses(h, (v.height, v.width)) for v, h in zip(views, hypotheses)]
    covisible = {i: sorted({b if a == i else a for (a, b), s in stats.items() if i in (a, b) and len(s['points']) >= 10})
                 for i in range(len(views))}
    xyz, rgb, normals, support = fuse(views, depth_maps, covisible, opts)
    fused_before_merge = len(xyz)
    gsd = np.median([np.nanmedian(d) / v.K[0, 0] for v, d in zip(views, depth_maps) if np.isfinite(d).any()])
    voxel = float(gsd * opts['voxel_pixels'])
    if len(xyz):
        xyz, rgb, normals, support = voxel_merge(xyz, rgb, normals, support, voxel)
        keep = remove_isolated(xyz)
        xyz, rgb, normals, support = xyz[keep], rgb[keep], normals[keep], support[keep]
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    normals = np.nan_to_num(normals).astype(np.float32)
    np.savez_compressed(out_dir / 'dense.npz', xyz=xyz.astype(np.float32), rgb=rgb, normal=normals.astype(np.float16),
                        support=np.minimum(support, np.iinfo(np.uint16).max).astype(np.uint16))
    write_ply(out_dir / 'dense.ply', xyz, rgb, normals)
    metrics = {
        'method': 'multi-view fused SGBM depth maps',
        'points': int(len(xyz)), 'fused_samples_before_voxel_merge': int(fused_before_merge),
        'voxel_size': voxel,
        # Depth-map pixels averaged into each fused point (summed over the samples merged in its voxel).
        'median_observations_per_point': float(np.median(support)) if len(support) else 0.0,
        'views': len(views), 'views_with_depth': int(sum(bool(h) for h in hypotheses)),
        'pairs': reports, 'options': opts, 'seconds': time.perf_counter() - start,
        'note': 'Arbitrary SfM scale. Points agree with at least '
                f"{opts['min_consistent']} other depth maps; not ground-truth validated.",
    }
    metrics['sparse_agreement'] = dense_agreement(rec, xyz)
    (out_dir / 'dense_metrics.json').write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', type=Path, required=True, help='run folder containing selected/')
    parser.add_argument('--images', type=Path, required=True, help='folder with the original photographs')
    parser.add_argument('--out', type=Path, help='output folder (default: the run folder)')
    parser.add_argument('--neighbors', type=int, default=DEFAULTS['neighbors'])
    parser.add_argument('--min-consistent', type=int, default=DEFAULTS['min_consistent'])
    parser.add_argument('--voxel-pixels', type=float, default=DEFAULTS['voxel_pixels'],
                        help='merge points on a voxel grid of this many ground-sampling distances')
    args = parser.parse_args()
    result = dense(args.model, args.images, args.out, neighbors=args.neighbors, min_consistent=args.min_consistent,
                   voxel_pixels=args.voxel_pixels)
    print(json.dumps({k: v for k, v in result.items() if k not in ('pairs', 'options')}, indent=2))
