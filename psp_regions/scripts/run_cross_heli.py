#!/usr/bin/env python3
"""Cross helicity for one set of quiescent regions, written to its own folder.

Usage:
    python run_cross_heli.py <region_data_dir> <output_dir> <enc,enc,...>

    region_data_dir  folder containing enc_N_regions_raw.csv (e.g. .../psp_regions_radial/region_data)
    output_dir       receives cross_heli_enc_N.h5 (kept separate so region sets do not overwrite each other)

Encounters run one after another inside this process. Start several copies with
disjoint encounter lists to use more cores. 1-24 use a 65 Rs window, 25+ use 55 Rs.
"""
import os
import sys
import functools
import traceback
from pathlib import Path

region_dir = str(Path(sys.argv[1]).expanduser()) + '/'
os.environ['PSP_REGION_DATA_DIR'] = region_dir  # must be set before the package is imported

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import psp_regions.quiescent_turbulence2 as qt
from psp_regions.turbulence_utils import save_cross_heli_results_h5

OUT = Path(sys.argv[2]).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
qt.save_cross_heli_results_h5 = functools.partial(save_cross_heli_results_h5, save_dir=str(OUT))

for enc in [int(x) for x in sys.argv[3].split(',')]:
    rlim = 55 if enc >= 25 else 65
    try:
        qt.norm_cross_heli2(enc=enc, trange=None, save=True, quiescent=True, tau=30, rlim=rlim, diagnostics=False)
        print(f'  OK enc {enc} (rlim {rlim})', flush=True)
    except Exception as e:
        print(f'  FAILED enc {enc}: {type(e).__name__}: {e}', flush=True)
        traceback.print_exc()
