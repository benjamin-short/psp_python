#!/usr/bin/env python3
"""Identify quiescent regions for a set of encounters and write them to a folder.

Usage:
    python run_quiescent_id.py <reference> <output_dir> [enc,enc,...]

    reference   'radial' or 'parker'
    output_dir  folder that receives Enc_N_quiescent_flags.cdf and region_data/enc_N_regions_raw.csv
                (created if it does not exist)
    enc list    default 1..28 (1-24 use a 65 Rs window, 25 and later use 55 Rs)

Settings match the published runs: 300 random runs, 999 bins, z_edge 0.05, 3 workers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from psp_regions.quiescent_id import run_quiescent_id_parallel

if __name__ == '__main__':
    reference, out = sys.argv[1], str(Path(sys.argv[2]).expanduser()) + '/'
    encs = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else list(range(1, 29))
    Path(out, 'region_data').mkdir(parents=True, exist_ok=True)
    common = dict(max_workers=3, analysis='all', runs=300, bincount=999, full_run=True,
                  reference=reference, z_edge=0.05, output_dir=out)
    early = [e for e in encs if e < 25]
    late = [e for e in encs if e >= 25]
    if early:
        print(run_quiescent_id_parallel(enc=early, enc_radius=65, **common))
    if late:
        print(run_quiescent_id_parallel(enc=late, enc_radius=55, **common))
