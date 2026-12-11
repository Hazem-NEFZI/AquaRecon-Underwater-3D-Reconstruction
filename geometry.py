"""Shared camera, pose and point-cloud helpers for the AquaRecon scripts.

All poses follow the COLMAP convention ``x_cam = R @ x_world + t``.
Image coordinates follow COLMAP/OpenCV: the centre of the top-left pixel is (0.5, 0.5)
in COLMAP and (0, 0) in OpenCV. Helpers below work in OpenCV pixel indices and
convert explicitly where COLMAP coordinates are involved.
"""
from pathlib import Path

import numpy as np

# COLMAP camera model -> how its parameters map to an OpenCV (K, distortion) pair.
# COLMAP's RADIAL/OPENCV distortion polynomials are identical to OpenCV's; this is
# checked numerically in tests/test_geometry.py.
_OPENCV_LAYOUT = {
    'SIMPLE_PINHOLE': lambda p: ((p[0], p[0], p[1], p[2]), ()),
    'PINHOLE': lambda p: ((p[0], p[1], p[2], p[3]), ()),
    'SIMPLE_RADIAL': lambda p: ((p[0], p[0], p[1], p[2]), (p[3],)),
    'RADIAL': lambda p: ((p[0], p[0], p[1], p[2]), (p[3], p[4])),
    'OPENCV': lambda p: ((p[0], p[1], p[2], p[3]), (p[4], p[5], p[6], p[7])),
    'FULL_OPENCV': lambda p: ((p[0], p[1], p[2], p[3]), tuple(p[4:12])),
}

SUPPORTED_CAMERA_MODELS = tuple(_OPENCV_LAYOUT)


def opencv_calibration(model_name, params):
    """Return (K, D) for OpenCV from a COLMAP camera model name and parameter vector.

    COLMAP places the centre of the top-left pixel at (0.5, 0.5) while OpenCV places it at
    (0, 0), so the principal point is shifted by -0.5 px to address pixels by array index.
    """
    if model_name not in _OPENCV_LAYOUT:
        raise ValueError(f'Unsupported camera model {model_name}; supported: {", ".join(SUPPORTED_CAMERA_MODELS)}')
    (fx, fy, cx, cy), dist = _OPENCV_LAYOUT[model_name](list(map(float, params)))
    K = np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]])
    D = np.zeros(8 if len(dist) > 4 else 5)
    if model_name in ('SIMPLE_RADIAL', 'RADIAL'):
        D[:len(dist)] = dist  # k1[, k2]
    elif model_name == 'OPENCV':
        D[:4] = dist  # k1, k2, p1, p2
    elif model_name == 'FULL_OPENCV':
        D[:8] = dist  # k1, k2, p1, p2, k3, k4, k5, k6
    return K, D


def pose_matrices(image):
    """World-to-camera rotation and translation of a pycolmap image."""
    pose = image.cam_from_world()
    return np.asarray(pose.rotation.matrix(), float), np.asarray(pose.translation, float)


def world_to_camera(points, R, t):
    return points @ R.T + t


def camera_to_world(points, R, t):
    return (points - t) @ R


def project_pinhole(points_cam, K):
    """Project camera-frame points with a pinhole matrix; returns (pixels, depth)."""
    z = points_cam[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * points_cam[..., 0] / z + K[0, 2]
        v = K[1, 1] * points_cam[..., 1] / z + K[1, 2]
    return np.stack([u, v], axis=-1), z


def pixel_rays(K, width, height):
    """Camera-frame rays with z = 1 for every pixel index of an undistorted image."""
    v, u = np.indices((height, width), dtype=np.float64)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], axis=-1)


def triangulation_angles(rec):
    """Largest pairwise ray angle (degrees) of every 3D point track, keyed by point id."""
    centers = {i: np.asarray(im.projection_center()) for i, im in rec.images.items() if im.has_pose}
    angles = {}
    for pid, point in rec.points3D.items():
        c = np.array([centers[e.image_id] for e in point.track.elements])
        rays = c - np.asarray(point.xyz)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        angles[pid] = float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1.0, 1.0))))
    return angles


def write_ply(path, xyz, rgb, normals=None):
    """Write a binary little-endian PLY (much smaller and faster than ASCII)."""
    xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, np.uint8).reshape(-1, 3)
    fields = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
    if normals is not None:
        fields += [('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4')]
    fields += [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    data = np.empty(len(xyz), dtype=fields)
    data['x'], data['y'], data['z'] = xyz.T
    if normals is not None:
        normals = np.asarray(normals, np.float32).reshape(-1, 3)
        data['nx'], data['ny'], data['nz'] = normals.T
    data['red'], data['green'], data['blue'] = rgb.T
    names = {'<f4': 'float', 'u1': 'uchar'}
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(xyz)}']
    header += [f'property {names[kind]} {name}' for name, kind in fields]
    header.append('end_header')
    with Path(path).open('wb') as handle:
        handle.write(('\n'.join(header) + '\n').encode('ascii'))
        handle.write(data.tobytes())


def read_ply(path):
    """Read the binary PLY files written by :func:`write_ply` (and simple ASCII ones)."""
    raw = Path(path).read_bytes()
    end = raw.index(b'end_header') + len(b'end_header')
    end += 2 if raw[end:end + 2] == b'\r\n' else 1
    header = raw[:end].decode('ascii').splitlines()
    count = next(int(line.split()[2]) for line in header if line.startswith('element vertex'))
    props = [line.split()[1:] for line in header if line.startswith('property')]
    kinds = {'float': '<f4', 'double': '<f8', 'uchar': 'u1', 'int': '<i4'}
    dtype = [(name, kinds[kind]) for kind, name in props]
    if 'format ascii' in header[1]:
        rows = np.loadtxt(raw[end:].decode('ascii').splitlines(), ndmin=2)
        data = np.empty(count, dtype=dtype)
        for index, (name, _) in enumerate(dtype):
            data[name] = rows[:, index]
    else:
        data = np.frombuffer(raw[end:], dtype=dtype, count=count)
    return data


def umeyama(src, dst, with_scale=True):
    """Least-squares similarity transform with ``dst ~= s * R @ src + t`` (Umeyama, 1991).

    Returns (s, R, t). Used to bring a reconstruction with its own frame and scale (for
    example a learned model's output) into the COLMAP frame for comparison.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError('umeyama needs two (N, 3) arrays with N >= 3')
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    U, S, Vt = np.linalg.svd(cov)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1.0
    R = U @ E @ Vt
    var_s = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ E) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def rotation_angle_deg(R):
    """Rotation angle of a 3x3 rotation matrix (or a stack of them), in degrees."""
    R = np.asarray(R, np.float64)
    trace = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def relative_pose_errors(R_est, C_est, R_ref, C_ref):
    """Frame- and scale-free pose errors over all camera pairs.

    ``R_*`` are world-to-camera rotations (N, 3, 3) and ``C_*`` camera centres (N, 3) of the
    same N views in two reconstructions. For every pair (i, j) this returns the angle between
    the two relative rotations (RRE) and the angle between the two directions in which camera i
    sees camera j's centre (RTA), both in degrees; neither depends on the frame or the scale.
    """
    R_est, R_ref = np.asarray(R_est, np.float64), np.asarray(R_ref, np.float64)
    C_est, C_ref = np.asarray(C_est, np.float64), np.asarray(C_ref, np.float64)
    i, j = np.triu_indices(len(R_est), k=1)
    rel_est = R_est[i] @ np.transpose(R_est[j], (0, 2, 1))
    rel_ref = R_ref[i] @ np.transpose(R_ref[j], (0, 2, 1))
    rre = rotation_angle_deg(rel_est @ np.transpose(rel_ref, (0, 2, 1)))

    def directions(R, C):
        d = np.einsum('nab,nb->na', R[i], C[j] - C[i])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    cos = np.clip((directions(R_est, C_est) * directions(R_ref, C_ref)).sum(axis=1), -1.0, 1.0)
    return rre, np.degrees(np.arccos(cos))
