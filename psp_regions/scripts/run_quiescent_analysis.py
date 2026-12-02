#!/usr/bin/env python3
"""Run quiescent_analysis plotting tools for one region set, saving every figure.

Usage: python run_quiescent_analysis.py <bin> <func> <enc spec>
  bin:  radial | parker_fixed   (selects the region CSV folder)
  func: t_r_plot | brazil | quiescent_histograms | dura_r_plot | quiescent_volume | quiescent_list
  enc:  comma-separated encounter list, e.g. 1,2,3

Figures go to ~/Desktop/Quiescent_Analysis_<bin>/<func>/ and are never written
into the existing Plots/ tree. plt.show() is replaced by saving all open figures.
"""
import os
import sys
import traceback
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONBREAKPOINT'] = '0'  # analysis functions have leftover breakpoint() calls
BIN_DIRS = {
    'radial': 'psp_regions_radial',
    'parker_fixed': 'psp_regions_parker_fixed',
}
bin_name, func_name, enc_arg = sys.argv[1], sys.argv[2], sys.argv[3]
REGION_ROOT = Path.home() / 'Desktop' / 'Quiescent Region Connectivity' / BIN_DIRS[bin_name] / 'region_data'
os.environ['PSP_REGION_DATA_DIR'] = str(REGION_ROOT) + '/'
# Saved Brazil data is per region set; never read or write ~/Documents/BrazilPlots from here.
BRAZIL_DIR = Path.home() / 'Desktop' / f'Quiescent_Analysis_{bin_name}' / 'brazil_data'
BRAZIL_DIR.mkdir(parents=True, exist_ok=True)
os.environ['PSP_BRAZIL_DATA_DIR'] = str(BRAZIL_DIR) + '/'

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_tag = '_'.join(a.replace('=','-') for a in sys.argv[4:])
OUT = Path.home() / 'Desktop' / f'Quiescent_Analysis_{bin_name}' / (func_name + ('_' + _tag if _tag else ''))
OUT.mkdir(parents=True, exist_ok=True)
_counter = {'n': 0}
_PLOTS_TREE = str(Path.home() / 'Desktop' / 'Quiescent Region Connectivity' / 'Plots')


def _save_open_figures():
    for num in plt.get_fignums():
        fig = plt.figure(num)
        _counter['n'] += 1
        label = (fig.get_suptitle() or (fig.axes[0].get_title() if fig.axes else '') or f'fig{num}')
        safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in label)[:80]
        fig.savefig(OUT / f'{_counter["n"]:03d}_{safe}.png', dpi=120, bbox_inches='tight')
        plt.close(fig)


plt.show = _save_open_figures
_real_savefig = plt.savefig


def _redirected_savefig(fname, *args, **kwargs):
    fname = str(fname)
    if fname.startswith(_PLOTS_TREE):
        _counter['n'] += 1
        fname = str(OUT / f'{_counter["n"]:03d}_{Path(fname).name}')
        print('  redirected savefig ->', fname, flush=True)
    return _real_savefig(fname, *args, **kwargs)


plt.savefig = _redirected_savefig

import pyspedas
import importlib
_wr = importlib.import_module('pyspedas.tplot_tools.wildcard_routines')
_tn = importlib.import_module('pyspedas.tplot_tools.tplot_names')

_real_tplot_names = _tn.tplot_names


def _tplot_names_tolerant(*args, **kwargs):
    # Variables restored from our saved .cdf files lack plot_options['overplots_mpl'];
    # pyspedas 2.x expects it. Fill the default so loads don't crash on the lookup.
    for dq in pyspedas.tplot_tools.data_quants.values():
        if isinstance(dq, dict) or not hasattr(dq, 'attrs'):
            continue
        opts = dq.attrs.setdefault('plot_options', {})
        opts.setdefault('overplots_mpl', [])
    return _real_tplot_names(*args, **kwargs)


_wr.tplot_names = _tplot_names_tolerant
# some pyspedas modules hold their own reference to tplot_names; repoint all of them
import sys as _sys
for _m in list(_sys.modules.values()):
    if _m is not None and getattr(_m, 'tplot_names', None) is _real_tplot_names:
        _m.tplot_names = _tplot_names_tolerant

import psp_regions.quiescent_analysis as qa

enc = [int(x) for x in enc_arg.split(',')]
extra = {}
for kv in sys.argv[4:]:
    k, v = kv.split('=', 1)
    extra[k] = int(v) if v.lstrip('-').isdigit() else (v == 'True' if v in ('True', 'False') else v)
func = getattr(qa, func_name)
print(f'== {bin_name} / {func_name} / enc {enc} {extra} ==', flush=True)
print('   region CSVs from', os.environ['PSP_REGION_DATA_DIR'], flush=True)
try:
    import inspect
    if 'enc' in inspect.signature(func).parameters:
        func(enc=enc, **extra)
    else:
        func(**extra)
    _save_open_figures()
    print(f'DONE {func_name} ({bin_name}): {_counter["n"]} figures in {OUT}', flush=True)
except Exception as e:
    print(f'FAILED {func_name} ({bin_name}): {type(e).__name__}: {e}', flush=True)
    traceback.print_exc()
