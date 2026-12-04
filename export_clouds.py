"""Export the bundled compressed dense clouds to binary PLY (with normals) for CloudCompare or MeshLab.

Usage:
    python export_clouds.py                 # every <Scene>/<variant>/dense.npz next to this file
    python export_clouds.py --results DIR   # runs saved under DIR/<Scene>/<variant>/
"""
from pathlib import Path
import argparse

import numpy as np

from geometry import write_ply

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    sources = sorted(args.results.glob('*/*/dense.npz'))
    if not sources:
        raise SystemExit(f'No dense.npz found under {args.results}')
    for source in sources:
        data = np.load(source)
        target = source.with_suffix('.ply')
        normals = data['normal'].astype(np.float32) if 'normal' in data else None
        write_ply(target, data['xyz'], data['rgb'], normals)
        print(target, len(data['xyz']), 'points')
