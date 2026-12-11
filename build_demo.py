"""Build the self-contained offline HTML viewer and benchmark.csv from measured runs.

Usage:
    python build_demo.py --data /path/to/Submerged3D            # runs in <repo>/<Scene>/<variant>/
    python build_demo.py --data DATA --results rerun_results     # runs elsewhere
"""
from pathlib import Path
import argparse
import base64
import csv
import json

import cv2
import numpy as np
import pycolmap as pc
from plotly.offline import get_plotlyjs

from reconstruct import enhance

BENCHMARK_FIELDS = ['scene', 'variant', 'input_images', 'fingerprint', 'seconds', 'models', 'scale', 'status',
                    'camera_model', 'registered_images', 'points_raw', 'points_filtered', 'mean_reprojection_px',
                    'median_point_error_px', 'p95_point_error_px', 'median_track_length',
                    'mean_track_length_filtered', 'observations_filtered', 'median_triangulation_angle_deg',
                    'verified_pairs', 'dense_points', 'dense_coverage_percent', 'dense_median_rel_depth_error',
                    'dense_within_2pct', 'dense_beyond_10pct', 'ai_posed_points', 'ai_posed_coverage_percent',
                    'ai_posed_median_rel_depth_error', 'ai_posed_beyond_10pct', 'ai_images_median_rotation_error_deg',
                    'ai_images_median_rel_depth_error']
MAX_SPARSE, MAX_DENSE, MAX_AI = 45000, 60000, 40000


def load_ai(folder, mode):
    path = folder / f'ai_{mode}' / 'ai_metrics.json'
    return json.loads(path.read_text()) if path.exists() else None


def benchmark_row(m, dense_metrics, ai=None):
    ai = ai or {}
    row = {k: m.get(k) for k in BENCHMARK_FIELDS}
    if ai.get('posed'):
        a = ai['posed']['cloud_vs_sparse']
        row.update(ai_posed_points=ai['posed']['fusion']['points'], ai_posed_coverage_percent=a['covered_percent'],
                   ai_posed_median_rel_depth_error=a['median_abs_relative_depth_error'],
                   ai_posed_beyond_10pct=a['beyond_10pct'])
    if ai.get('images'):
        row.update(ai_images_median_rotation_error_deg=ai['images']['pose']['median_relative_rotation_error_deg'],
                   ai_images_median_rel_depth_error=ai['images']['cloud_vs_sparse']['median_abs_relative_depth_error'])
    row['camera_model'] = (m.get('estimated_intrinsics') or [{}])[0].get('model')
    if dense_metrics:
        agreement = dense_metrics.get('sparse_agreement', {})
        row.update(dense_points=dense_metrics['points'], dense_coverage_percent=agreement.get('covered_percent'),
                   dense_median_rel_depth_error=agreement.get('median_abs_relative_depth_error'),
                   dense_within_2pct=agreement.get('within_2pct'), dense_beyond_10pct=agreement.get('beyond_10pct'))
    return row


def build(results, data, template, out_html, out_csv):
    results, data = Path(results), Path(data)
    assets, rows = {}, []
    for metric in sorted(results.glob('*/*/metrics.json')):
        m = json.loads(metric.read_text())
        folder = metric.parent
        dense_metrics = json.loads((folder / 'dense_metrics.json').read_text()) if (folder / 'dense_metrics.json').exists() else None
        ai = {mode: load_ai(folder, mode) for mode in ('posed', 'images')}
        rows.append(benchmark_row(m, dense_metrics, ai))
        if m['status'] != 'reconstructed':
            continue
        cloud = np.load(folder / 'cloud.npz')
        xyz = cloud['xyz']
        center = np.median(xyz, axis=0)
        scale = float(np.percentile(np.linalg.norm(xyz - center, axis=1), 90))
        rec = pc.Reconstruction(str(folder / 'selected'))
        views = sorted([im for im in rec.images.values() if im.has_pose], key=lambda im: im.name)
        # Display frame: look along the middle camera, with image "up" pointing up on screen.
        rotation = np.asarray(views[len(views) // 2].cam_from_world().rotation.matrix())
        basis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]]) @ rotation
        key = m['scene'] + '/' + m['variant']
        rng = np.random.default_rng(42)

        def pack(x, c, limit, **extra):
            ind = np.arange(len(x))
            if len(x) > limit:
                ind = np.sort(rng.choice(len(x), limit, replace=False))
            out = {'xyz': np.round(((x[ind] - center) @ basis.T) / scale, 4).tolist(), 'rgb': c[ind].tolist()}
            for name, (values, digits) in extra.items():
                out[name] = np.round(values[ind].astype(float), digits).tolist()
            return out

        sparse_extra = {'error': (cloud['error'], 3), 'track': (cloud['track'], 0)}
        if 'angle' in cloud:
            sparse_extra['angle'] = (cloud['angle'], 1)
        centers = np.array([c['center'] for c in sorted(m['cameras'], key=lambda c: c['name'])])
        axes = np.array([np.asarray(im.cam_from_world().rotation.matrix())[2] for im in views])
        payload = {'metrics': {k: v for k, v in m.items() if k not in ('config', 'cameras')},
                   'sparse': pack(xyz, cloud['rgb'], MAX_SPARSE, **sparse_extra), 'center': center.tolist(),
                   'scale': scale,
                   'cameras': np.round(((centers - center) @ basis.T) / scale, 4).tolist(),
                   'camera_axes': np.round(axes @ basis.T, 4).tolist()}
        if (folder / 'dense.npz').exists():
            dense = np.load(folder / 'dense.npz')
            payload['dense'] = pack(dense['xyz'].astype(float), dense['rgb'], MAX_DENSE)
            payload['dense_count'] = int(len(dense['xyz']))
            if dense_metrics:
                payload['dense_metrics'] = {k: dense_metrics.get(k) for k in ('method', 'points', 'median_observations_per_point', 'views_with_depth', 'views')}
                payload['dense_metrics']['agreement'] = dense_metrics.get('sparse_agreement')
        for mode, cloud_metrics in ai.items():
            if cloud_metrics is None or not (folder / f'ai_{mode}' / 'ai_cloud.npz').exists():
                continue
            ai_cloud = np.load(folder / f'ai_{mode}' / 'ai_cloud.npz')
            ai_cams = json.loads((folder / f'ai_{mode}' / 'ai_cameras.json').read_text())
            entry = pack(ai_cloud['xyz'].astype(float), ai_cloud['rgb'], MAX_AI)
            entry['count'] = int(len(ai_cloud['xyz']))
            entry['metrics'] = {k: cloud_metrics[k] for k in ('mode', 'pose', 'cloud_vs_sparse', 'depth_vs_sparse')}
            ai_centers = np.array([c['center'] for c in ai_cams])
            ai_axes = np.array([np.asarray(c['rotation_c2w'])[:, 2] for c in ai_cams])
            entry['cameras'] = np.round(((ai_centers - center) @ basis.T) / scale, 4).tolist()
            entry['camera_axes'] = np.round(ai_axes @ basis.T, 4).tolist()
            payload['ai_' + mode] = entry
        photos = sorted((data / m['scene'] / 'input').glob('*.jpg'))
        im = cv2.resize(cv2.imread(str(photos[min(8, len(photos) - 1)])), (640, 360), interpolation=cv2.INTER_AREA)

        def uri(a):
            return 'data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()

        payload['original'] = uri(im)
        payload['enhanced'] = uri(enhance(im))
        assets[key] = payload
    if not rows:
        raise SystemExit(f'No runs found under {results}')
    with Path(out_csv).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=BENCHMARK_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    html = Path(template).read_text()
    for marker in ('/*PLOTLY*/', '/*DATA*/'):
        if html.count(marker) != 1:
            raise ValueError(f'template must contain {marker} exactly once')
    # Escape "</" so data can never close the <script> element early.
    payload_json = json.dumps(assets, separators=(',', ':')).replace('</', '<\\/')
    html = html.replace('/*PLOTLY*/', get_plotlyjs()).replace('/*DATA*/', payload_json)
    Path(out_html).write_text(html)
    return assets, rows


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', type=Path, required=True, help='Submerged3D folder (for the photo previews)')
    p.add_argument('--results', type=Path, default=here, help='folder holding <Scene>/<variant>/ runs')
    p.add_argument('--template', type=Path, default=here / 'viewer_template.html')
    p.add_argument('--html', type=Path, default=here / 'AquaRecon.html')
    p.add_argument('--csv', type=Path, default=here / 'benchmark.csv')
    a = p.parse_args()
    build(a.results, a.data, a.template, a.html, a.csv)
    print(f'wrote {a.html} and {a.csv}')
