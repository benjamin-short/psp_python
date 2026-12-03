# -*- coding: utf-8 -*-
"""Reader for the per-encounter PSP footpoint pickles written by psp_regions.

The psp_regions tplot/CDF restore is unreliable on current pyspedas, but the
files are pickled lists of xarray DataArrays; this reads them directly. The
observation time axis comes from solar_lon's own time coordinate (not from
corrected_time, which is the plasma launch time).
"""
import glob
import os
import pickle
import re

import numpy as np

from . import config, encounters

_NAMES = ('solar_lon', 'solar_lat', 'PSP_lon', 'PSP_lat', 'PSP_Rs', 'rss',
          'corrected_time', 'Vsw_Rs', 'Temp_p', 'polarity', 'expansion_factor')
_SPAN = {}
_CACHE = {}


def _load(path):
    import xarray as xr
    with open(path, 'rb') as f:
        temp = pickle.load(f)
    return [temp[i] for i in range(1, temp[0] + 1) if isinstance(temp[i], xr.DataArray)]


def _time_span(path):
    """(min, max) unix time of a footpoint pickle, or (None, None)."""
    if path in _SPAN:
        return _SPAN[path]
    span = (None, None)
    try:
        from astropy.time import Time
        for v in _load(path):
            if v.name == 'solar_lon' and 'time' in v.coords:
                t = np.array(Time(v.coords['time'].values).unix, dtype=float)
                if len(t):
                    span = (t[0], t[-1])
                break
    except Exception:                           # noqa: BLE001
        pass
    _SPAN[path] = span
    return span


def footpoint_path(enc):
    """Best pickle for an encounter: most overlap with the encounter window,
    then HMI over other sources, then the rss = 3.1 variant."""
    cands = [c for c in glob.glob(os.path.join(config.footpoint_dir(), 'Enc_%d_footpoint_coords*.cdf' % enc))
             if 'old' not in c]
    if not cands:
        return None
    a, b = encounters.enc_window(enc)

    def rank(c):
        s, e = _time_span(c)
        ov = -1.0 if s is None else max(0.0, min(e, b) - max(s, a))
        m = re.search(r'_rss_(\d+)_(\d+)', c)
        rss = float(m.group(1) + '.' + m.group(2)) if m else 99.0
        return (-ov, 0 if '_hmi_' in c else 1, 0 if rss == 3.1 else 1, rss)
    return sorted(cands, key=rank)[0]


def read_footpoints(enc):
    """Dict of arrays (solar_lon/lat, PSP_lon/lat/Rs, Vsw_Rs, polarity, ...,
    'times' = observation unix times) or None when missing/unreadable."""
    if enc in _CACHE:
        return _CACHE[enc]
    path = footpoint_path(enc)
    out = None
    if path is not None:
        try:
            from astropy.time import Time
            arrays, times = {}, None
            for v in _load(path):
                if v.name in _NAMES:
                    arrays[v.name] = v.values
                if v.name == 'solar_lon' and 'time' in v.coords:
                    times = np.array(Time(v.coords['time'].values).unix, dtype=float)
            if ('solar_lon' in arrays and 'solar_lat' in arrays and times is not None
                    and len(times) == len(arrays['solar_lon'])):
                arrays['times'] = times
                arrays['path'] = path
                out = arrays
        except Exception as e:                  # noqa: BLE001
            print('  (footpoint read failed for enc %d: %s)' % (enc, config.redact(e)))
    _CACHE[enc] = out
    return out
