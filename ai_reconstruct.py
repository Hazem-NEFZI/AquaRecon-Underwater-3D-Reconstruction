"""Learned feed-forward 3D reconstruction with MapAnything (Apache-2.0 weights).

One forward pass of a 1.2-billion-parameter transformer estimates, for every photograph,
the camera pose, the camera intrinsics and a dense depth map. The depth maps are fused with
the same multi-view consistency test as densify.py, giving a point cloud of the whole scene.
The model was trained on in-air data, so every run is scored against the COLMAP
reconstruction of the same photographs.

Modes (what the network is given besides the photographs):
  images      nothing: poses, intrinsics and depth are all estimated by the network,
              independently of COLMAP.
  calibrated  the scene's COLMAP camera model: images are undistorted and the intrinsics
              are given, so the network estimates poses and depth.
  posed       the COLMAP intrinsics and camera poses: the network acts as a multi-view
              depth estimator (learned densification), like densify.py's SGBM stage.

Outputs (in --out, default <model>/ai_<mode>/):
  ai_cloud.npz      fused points in the COLMAP frame: xyz, rgb, normal, support
  ai_cloud.ply      the same as binary PLY (not committed to the repository)
  ai_cameras.json   estimated pose and intrinsics of every image, in the COLMAP frame
  ai_metrics.json   agreement with COLMAP: poses, intrinsics, depth maps and the fused cloud

Usage:
  python ai_reconstruct.py --images DATA/Kwaj/input --model Kwaj/raw --mode posed \
      --weights /path/to/map-anything-apache
Requires the packages in requirements-ai.txt; the weights are downloaded from Hugging Face
(facebook/map-anything-apache) unless --weights points to a local copy.
"""
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np
import pycolmap as pc

from densify import View, fuse, remove_isolated, voxel_merge
from geometry import (opencv_calibration, pixel_rays, pose_matrices, relative_pose_errors,
                      rotation_angle_deg, umeyama, write_ply)
from validate import dense_agreement, filtered_sparse

MAX_SIDE, PATCH = 518, 14  # network input: longest side <= 518 px, both sides multiples of 14
MODEL_ID = 'facebook/map-anything-apache'
FUSION = dict(depth_tolerance=0.02, reproj_tolerance=1.0, min_consistent=3, fusion_stride=1)
# 2% rather than densify.py's 1%: learned depth is smoother but less exact than SGBM. Measured on Kwaj
# (posed): 1% -> 203k points / 84% coverage, 2% -> 292k / 91%, with the same median error (1.43-1.45%).
VOXEL_PIXELS = 1.5  # network pixels, about 3.8 full-resolution pixels (densify.py uses 3)


def scale_intrinsics(K, sx, sy):
    """Intrinsics after resizing an image by (sx, sy), OpenCV pixel-centre convention."""
    out = np.array(K, np.float64)
    out[0, 0], out[1, 1] = K[0, 0] * sx, K[1, 1] * sy
    out[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return out


def network_size(width, height, pixel_aspect=1.0):
    """Network input size (multiples of 14, longest side <= 518) giving near-square pixels.

    ``pixel_aspect`` is fx / fy of the source image. The network assumes square pixels (it
    ignores fx != fy in given intrinsics), so a source with fx / fy = 1.185 is resampled
    anisotropically until fx and fy match: 1280x720 becomes 504x336 (fx / fy = 1.001).
    """
    candidates = []
    for w in range(PATCH, MAX_SIDE + 1, PATCH):
        h = PATCH * max(1, round(w * height * pixel_aspect / width / PATCH))
        if max(w, h) <= MAX_SIDE:
            mismatch = abs(np.log((w / width) / (h / height) * pixel_aspect))
            penalty = round(mismatch, 3) if mismatch > 0.01 else 0.0  # up to 1 % counts as square
            candidates.append((max(w, h) >= MAX_SIDE - 5 * PATCH, -penalty, w * h, w, h))
    return max(candidates)[3:]  # near-full resolution first, then square pixels, then the largest


def load_inputs(images_dir, rec, mode):
    """Read the photographs (undistorted unless mode is 'images') at network resolution."""
    paths = sorted(Path(images_dir).glob('*.jpg'))
    if len(paths) < 2:
        raise SystemExit(f'Need at least two .jpg images in {images_dir}')
    by_stem = {Path(im.name).stem: im for im in rec.images.values()}
    calib = None
    if mode != 'images':
        if len(rec.cameras) != 1:
            raise SystemExit(f'{mode} mode expects one shared camera, as reconstruct.py produces')
        cam = next(iter(rec.cameras.values()))
        calib = opencv_calibration(cam.model_name, cam.params)
    frames = []
    size = None
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        h, w = bgr.shape[:2]
        if size is None:
            size = network_size(w, h, 1.0 if calib is None else calib[0][0, 0] / calib[0][1, 1])
        elif (w, h) != frames[0]['size']:
            raise SystemExit(f'{path.name}: all photographs must have the same size')
        sx, sy = size[0] / w, size[1] / h
        frame = {'name': path.name, 'size': (w, h), 'net_size': size, 'scale': (sx, sy),
                 'colmap': by_stem.get(path.stem)}
        if calib is not None:
            K, D = calib
            bgr = cv2.undistort(bgr, K, D, None, K)  # pinhole image with the same K
            frame['K_input'] = scale_intrinsics(K, sx, sy)
        frame['rgb'] = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        im = frame['colmap']
        if mode == 'posed' and im is not None and im.has_pose:
            R, t = pose_matrices(im)
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = R.T, -R.T @ t
            frame['c2w_input'] = c2w
        frames.append(frame)
    if mode == 'posed' and 'c2w_input' not in frames[0]:
        # The network needs a pose on its first (reference) view whenever any pose is given.
        first = next(i for i, f in enumerate(frames) if 'c2w_input' in f)
        frames.insert(0, frames.pop(first))
    return frames, calib


def _use_cached_dinov2(torch):
    """Build the DINOv2 backbone from a cached torch.hub checkout when there is one.

    MapAnything creates its backbone through torch.hub (code only; the weights come from the
    checkpoint). With a cached checkout no GitHub access is needed at run time.
    """
    local = Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_main'
    if not local.is_dir():
        return
    hub_load = torch.hub.load

    def load(repo, model, *args, **kwargs):
        if repo == 'facebookresearch/dinov2':
            kwargs.pop('force_reload', None)
            return hub_load(str(local), model, *args, source='local', **kwargs)
        return hub_load(repo, model, *args, **kwargs)

    torch.hub.load = load


def run_network(frames, weights, threads):
    """One MapAnything forward pass over all views; numpy outputs at network resolution."""
    import torch
    import torchvision.transforms as tvf
    from PIL import Image
    from mapanything.models import MapAnything
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

    torch.set_num_threads(threads)
    _use_cached_dinov2(torch)
    norm = IMAGE_NORMALIZATION_DICT['dinov2']
    to_tensor = tvf.Compose([tvf.ToTensor(), tvf.Normalize(mean=norm.mean, std=norm.std)])
    views = []
    for i, f in enumerate(frames):
        view = {'img': to_tensor(Image.fromarray(f['rgb']))[None], 'true_shape': np.int32([f['net_size'][::-1]]),
                'idx': i, 'instance': str(i), 'data_norm_type': ['dinov2']}
        if 'K_input' in f:
            view['intrinsics'] = torch.from_numpy(f['K_input'].astype(np.float32))[None]
        if 'c2w_input' in f:
            view['camera_poses'] = torch.from_numpy(f['c2w_input'].astype(np.float32))[None]
            view['is_metric_scale'] = torch.tensor([False])  # SfM poses have an arbitrary scale
        views.append(view)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'  # infer() moves the inputs to the model
    model = MapAnything.from_pretrained(str(weights)).to(device).eval()
    start = time.perf_counter()
    preds = model.infer(views, memory_efficient_inference=True, minibatch_size=1, use_amp=False,
                        apply_mask=True, mask_edges=True, apply_confidence_mask=False)
    seconds = time.perf_counter() - start
    out = []
    for p in preds:
        p = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in p.items()}
        depth = p['depth_z'][0, ..., 0].double().numpy()
        valid = p['mask'][0, ..., 0].numpy().astype(bool) & np.isfinite(depth) & (depth > 0)
        out.append({'c2w': p['camera_poses'][0].double().numpy(), 'K': p['intrinsics'][0].double().numpy(),
                    'depth': np.where(valid, depth, np.nan), 'points': p['pts3d'][0].double().numpy(),
                    'conf': p['conf'][0].float().numpy(),
                    'metric_scale': float(p['metric_scaling_factor'].reshape(-1)[0])})
    return out, seconds


def correspondences(frames, outputs, rec, calib):
    """Sparse COLMAP points paired with the network's 3D point and depth at the same pixel.

    Returns (xyz_colmap, xyz_network, depth_colmap, depth_network, observations_total).
    """
    sparse = filtered_sparse(rec)
    rows, total = [], 0
    for f, o in zip(frames, outputs):
        im = f['colmap']
        if im is None or not im.has_pose:
            continue
        R, t = pose_matrices(im)
        sx, sy = f['scale']
        for obs in im.points2D:
            if not obs.has_point3D() or obs.point3D_id not in sparse:
                continue
            total += 1
            X = np.asarray(sparse[obs.point3D_id].xyz)
            cam = R @ X + t
            if calib is None:  # the network saw the original, distorted photograph
                u, v = obs.xy[0] - 0.5, obs.xy[1] - 0.5  # COLMAP -> OpenCV pixel convention
            else:  # the network saw the undistorted pinhole image
                K = calib[0]
                u, v = K[0, 0] * cam[0] / cam[2] + K[0, 2], K[1, 1] * cam[1] / cam[2] + K[1, 2]
            c, r = int(round((u + 0.5) * sx - 0.5)), int(round((v + 0.5) * sy - 0.5))
            if 0 <= r < o['depth'].shape[0] and 0 <= c < o['depth'].shape[1] and np.isfinite(o['depth'][r, c]):
                rows.append(np.r_[X, o['points'][r, c], cam[2], o['depth'][r, c]])
    rows = np.array(rows).reshape(-1, 8)
    return rows[:, :3], rows[:, 3:6], rows[:, 6], rows[:, 7], total


def robust_similarity(src, dst, rounds=5):
    """Umeyama similarity refitted on the best-agreeing correspondences (residual <= 2.5x median)."""
    keep = np.ones(len(src), bool)
    for _ in range(rounds):
        s, R, t = umeyama(src[keep], dst[keep])
        res = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        keep = res <= 2.5 * np.median(res)
    return s, R, t, float(keep.mean())


def depth_metrics(z_ref, z_net, total):
    """Per-view depth vs sparse depth after one global scale (independent of the poses)."""
    if len(z_ref) == 0:
        return {'sparse_observations': int(total), 'covered_percent': 0.0}
    scale = float(np.median(z_ref / z_net))
    rel = np.abs(scale * z_net - z_ref) / z_ref
    return {'sparse_observations': int(total), 'covered_percent': round(100.0 * len(z_ref) / total, 2),
            'global_scale': scale, 'median_abs_relative_depth_error': float(np.median(rel)),
            'within_2pct': round(100.0 * float((rel <= 0.02).mean()), 2),
            'within_5pct': round(100.0 * float((rel <= 0.05).mean()), 2),
            'beyond_10pct': round(100.0 * float((rel > 0.10).mean()), 2)}


def save_outputs(path, frames, outputs, seconds):
    np.savez_compressed(path, names=np.array([f['name'] for f in frames]), seconds=seconds,
                        **{key: np.stack([o[key] for o in outputs]).astype(np.float32)
                           for key in ('c2w', 'K', 'depth', 'points', 'conf')},
                        metric_scale=np.array([o['metric_scale'] for o in outputs]))


def load_outputs(path, frames):
    data = np.load(path)
    if list(data['names']) != [f['name'] for f in frames]:
        raise SystemExit(f'{path} was computed for other images; rerun without --reuse-network')
    outputs = [{key: data[key][i].astype(np.float64) for key in ('c2w', 'K', 'depth', 'points', 'conf')}
               for i in range(len(frames))]
    for i, o in enumerate(outputs):
        o['metric_scale'] = float(data['metric_scale'][i])
    return outputs, float(data['seconds'])


def reconstruct(images, model_dir, mode='posed', weights=MODEL_ID, out=None, threads=4, reuse_network=False):
    model_dir = Path(model_dir)
    out = Path(out) if out else model_dir / f'ai_{mode}'
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rec = pc.Reconstruction(str(model_dir / 'selected'))
    frames, calib = load_inputs(images, rec, mode)
    cache = out / 'network_outputs.npz'  # raw network outputs, so fusion can be rerun cheaply
    if reuse_network and cache.exists():
        outputs, net_seconds = load_outputs(cache, frames)
    else:
        outputs, net_seconds = run_network(frames, weights, threads)
        save_outputs(cache, frames, outputs, net_seconds)

    # Network frame -> COLMAP frame. With given poses the network keeps them, so the given camera
    # centres fix the transform; otherwise fit a robust similarity on sparse-point correspondences.
    X_ref, X_net, z_ref, z_net, total = correspondences(frames, outputs, rec, calib)
    if mode == 'posed':
        given = [i for i, f in enumerate(frames) if 'c2w_input' in f]
        s, Ra, ta = umeyama(np.array([outputs[i]['c2w'][:3, 3] for i in given]),
                            np.array([frames[i]['c2w_input'][:3, 3] for i in given]))
        inliers = None
        align_method = 'Umeyama similarity on the given (COLMAP) camera centres'
    else:
        s, Ra, ta, inliers = robust_similarity(X_net, X_ref)
        align_method = 'robust Umeyama similarity on sparse-point correspondences'

    # Cameras of every view in the COLMAP frame, as the network estimated them.
    views, cams = [], []
    for i, (f, o) in enumerate(zip(frames, outputs)):
        R_c2w = Ra @ o['c2w'][:3, :3]
        C = s * Ra @ o['c2w'][:3, 3] + ta
        R, t = R_c2w.T, -R_c2w.T @ C
        K = o['K']
        W, H = f['net_size']
        bgr = np.ascontiguousarray(f['rgb'][..., ::-1])
        if mode == 'posed' and 'c2w_input' in f:
            # Depth was predicted for the camera the network was given: fuse with that camera.
            Rg, tg = pose_matrices(f['colmap'])
            views.append(View(i, -1, f['name'], f['K_input'], np.zeros(5), Rg, tg, W, H, bgr, bgr,
                              np.ones((H, W), bool), pixel_rays(f['K_input'], W, H)))
        else:
            views.append(View(i, -1, f['name'], K, np.zeros(5), R, t, W, H, bgr, bgr,
                              np.ones((H, W), bool), pixel_rays(K, W, H)))
        sx, sy = f['scale']
        cams.append({'name': f['name'], 'colmap_registered': bool(f['colmap'] is not None and f['colmap'].has_pose),
                     'center': C.tolist(), 'rotation_c2w': R_c2w.tolist(),
                     'K_original_px': scale_intrinsics(K, 1 / sx, 1 / sy).tolist()})

    # Fuse the depth maps (scaled into COLMAP units) with densify.py's consistency test.
    # In posed mode the network's depth scale does not always match the scale of the camera
    # translations it returns (Tokai: 0.44 vs 0.56), so depth gets its own global scale from the
    # sparse depths, and only the views fused with their given COLMAP cameras are used.
    if mode == 'posed':
        depth_scale = float(np.median(z_ref / z_net))
        fused_views = [i for i, f in enumerate(frames) if 'c2w_input' in f]
    else:
        depth_scale = s
        fused_views = list(range(len(views)))
    depth_maps = [o['depth'] * depth_scale if i in fused_views else np.full_like(o['depth'], np.nan)
                  for i, o in enumerate(outputs)]
    covisible = {i: [j for j in fused_views if j != i] if i in fused_views else [] for i in range(len(views))}
    xyz, rgb, normals, support = fuse(views, depth_maps, covisible, FUSION)
    fused_samples = len(xyz)
    gsd = np.median([np.nanmedian(d) / v.K[0, 0] for v, d in zip(views, depth_maps) if np.isfinite(d).any()])
    voxel = float(gsd * VOXEL_PIXELS)
    if len(xyz):
        xyz, rgb, normals, support = voxel_merge(xyz, rgb, normals, support, voxel)
        keep = remove_isolated(xyz)
        xyz, rgb, normals, support = xyz[keep], rgb[keep], normals[keep], support[keep]
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    normals = np.nan_to_num(normals).astype(np.float32)

    # Pose agreement with COLMAP on the views COLMAP registered.
    reg = [i for i, c in enumerate(cams) if c['colmap_registered']]
    R_ref = np.array([pose_matrices(frames[i]['colmap'])[0] for i in reg])
    C_ref = np.array([np.asarray(frames[i]['colmap'].projection_center()) for i in reg])
    R_est = np.array([np.asarray(cams[i]['rotation_c2w']).T for i in reg])
    C_est = np.array([cams[i]['center'] for i in reg])
    rre, rta = relative_pose_errors(R_est, C_est, R_ref, C_ref)
    extent = float(np.max(np.linalg.norm(C_ref[:, None] - C_ref[None], axis=2)))
    centre_err = np.linalg.norm(C_est - C_ref, axis=1)
    rot_err = rotation_angle_deg(R_est @ np.transpose(R_ref, (0, 2, 1)))
    K_net = np.array([c['K_original_px'] for c in cams])
    cam0 = rec.cameras[frames[reg[0]]['colmap'].camera_id]
    K_ref, _ = opencv_calibration(cam0.model_name, cam0.params)

    metrics = {
        'method': f'MapAnything feed-forward reconstruction ({MODEL_ID}) + multi-view consistency fusion',
        'mode': mode, 'network_inputs': {'images': True, 'intrinsics': mode != 'images', 'poses': mode == 'posed'},
        'input_resolution': list(frames[0]['net_size']), 'views': len(frames), 'colmap_registered_views': len(reg),
        'network_seconds': round(net_seconds, 1), 'total_seconds': round(time.perf_counter() - start, 1),
        'threads': threads,
        'alignment': {'method': align_method,
                      'correspondences': int(len(X_ref)), 'inlier_fraction': inliers, 'scale': s,
                      'depth_scale': depth_scale, 'fused_views': len(fused_views),
                      'network_metric_scaling_factor': outputs[0]['metric_scale']},
        'pose': {
            'median_relative_rotation_error_deg': float(np.median(rre)),
            'median_relative_translation_angle_deg': float(np.median(rta)),
            'pairs_within_2deg_percent': round(100.0 * float(((rre < 2) & (rta < 2)).mean()), 1),
            'pairs_within_5deg_percent': round(100.0 * float(((rre < 5) & (rta < 5)).mean()), 1),
            'median_rotation_error_deg': float(np.median(rot_err)),
            'median_centre_error_percent_of_extent': 100.0 * float(np.median(centre_err)) / extent,
            'max_centre_error_percent_of_extent': 100.0 * float(np.max(centre_err)) / extent},
        'intrinsics': {'network_median_fx_fy_cx_cy_px': np.median(K_net[:, [0, 1, 0, 1], [0, 1, 2, 2]], axis=0).tolist(),
                       'colmap_fx_fy_cx_cy_px': [K_ref[0, 0], K_ref[1, 1], K_ref[0, 2], K_ref[1, 2]]},
        'depth_vs_sparse': depth_metrics(z_ref, z_net, total),
        'fusion': {**FUSION, 'fused_samples_before_voxel_merge': int(fused_samples), 'voxel_size': voxel,
                   'points': int(len(xyz)),
                   'median_observations_per_point': float(np.median(support)) if len(support) else 0.0},
        'cloud_vs_sparse': dense_agreement(rec, xyz),
        'note': 'Scored against COLMAP, which is itself an estimate; no ground truth exists for these scenes.',
    }
    np.savez_compressed(out / 'ai_cloud.npz', xyz=xyz.astype(np.float32), rgb=rgb,
                        normal=normals.astype(np.float16),
                        support=np.minimum(support, np.iinfo(np.uint16).max).astype(np.uint16))
    write_ply(out / 'ai_cloud.ply', xyz, rgb, normals)
    (out / 'ai_cameras.json').write_text(json.dumps(cams, indent=1))
    (out / 'ai_metrics.json').write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--images', type=Path, required=True, help='folder with the scene photographs (.jpg)')
    p.add_argument('--model', type=Path, required=True, help='run folder with selected/ (COLMAP model)')
    p.add_argument('--mode', choices=['images', 'calibrated', 'posed'], default='posed')
    p.add_argument('--weights', default=MODEL_ID, help='Hugging Face id, or a local folder with config.json and model.safetensors')
    p.add_argument('--out', type=Path, help='output folder (default: <model>/ai_<mode>)')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--reuse-network', action='store_true',
                   help='reuse network_outputs.npz from an earlier run in --out (fusion and scoring only)')
    a = p.parse_args()
    print(json.dumps(reconstruct(a.images, a.model, a.mode, a.weights, a.out, a.threads, a.reuse_network), indent=2))
