# -*- coding: utf-8 -*-
"""Magnetic-connectivity mapping of spacecraft to the solar surface.

Method (follows psp_regions.quiescent_map):
  1. spacecraft Carrington position (r, lon, lat) from JPL Horizons;
  2. ballistic (Parker-spiral) projection of the position to the source
     surface at constant solar-wind speed V:
         lon_ss = lon_sc - (Omega * sin(theta) / V) * (r_ss - r_sc)
     with Omega = 360 deg / 25.38 d, theta the colatitude and the latitude held
     fixed; the plasma left the Sun at  t - (r_sc - r_ss) / V ;
  3. the HMI synoptic magnetogram closest to that launch time is solved with
     PFSS (default source surface 2.5 R_sun) and a field line is traced from
     the source-surface point down to the photosphere -> footpoint, polarity
     (sign of Br on the solar surface) and expansion factor.

There is no in-situ speed for a prediction, so by default three speed
scenarios are run (300 / 400 / 500 km/s, nominal 400); their footpoint spread
is the first-order uncertainty. A measured speed series can be passed
instead. Magnetograms newer than the latest available map reuse the newest
one ("persistence"; PFSS is static in the Carrington frame) and are flagged.
"""
import os
import time

import numpy as np
import pandas as pd
import pyspedas as pys

from . import config, encounters, ephemeris, magnetogram

DEFAULT_VSW = (300.0, 400.0, 500.0)
NOMINAL_VSW = 400.0
ALL_SPACECRAFT = ('PSP', 'SOLO', 'SWFO', 'IMAP')


# ---------------------------------------------------------------------------
# Ballistic projection
# ---------------------------------------------------------------------------

def ballistic_source(lon_sc, lat_sc, r_sc_rs, vsw_kms, rss):
    """(source_lon_deg, launch_delay_s): psp_regions' Parker-spiral projection.

    `r_sc_rs` in R_sun, `vsw_kms` in km/s. Longitudes in degrees (Carrington).
    """
    v_rs = np.asarray(vsw_kms, dtype=float) / config.RS_KM            # R_sun / s
    sin_theta = np.sin(np.radians(90.0 - np.asarray(lat_sc, dtype=float)))
    dr = np.asarray(r_sc_rs, dtype=float) - rss                        # > 0 outside the source surface
    src = (np.asarray(lon_sc, dtype=float) + config.OMEGA_DEG_PER_S * sin_theta * dr / v_rs) % 360.0
    return src, dr / v_rs


def _scenarios(vsw, key, times):
    """-> list of (array_kms, is_nominal) speed scenarios for one spacecraft."""
    if isinstance(vsw, dict):
        vsw = vsw.get(key, vsw.get('default'))
    if vsw is None:
        vsw = DEFAULT_VSW
    if callable(vsw):
        return [(np.asarray(vsw(times), dtype=float), True)]
    arr = np.asarray(vsw, dtype=float)
    if arr.ndim == 0:
        return [(np.full(len(times), float(arr)), True)]
    if arr.ndim == 1 and arr.shape[0] == len(times) and len(times) > 3:
        return [(arr, True)]                                           # time-varying series
    vals = sorted(float(v) for v in arr.ravel())
    nominal = NOMINAL_VSW if NOMINAL_VSW in vals else vals[len(vals) // 2]
    return [(np.full(len(times), v), v == nominal) for v in vals]


def _to_unix(t):
    return float(pys.time_float(t)) if not isinstance(t, (int, float, np.floating)) else float(t)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

class MappingResult:
    """Footpoint predictions (long-format table) plus the settings that made them."""

    def __init__(self, table, meta):
        self.table = table
        self.meta = meta

    def __repr__(self):
        ok = int((self.table['status'] == 'ok').sum())
        return 'MappingResult(%d rows, %d mapped, %s .. %s)' % (
            len(self.table), ok, self.meta['t0_utc'][:16], self.meta['t1_utc'][:16])

    def nominal(self, spacecraft=None):
        d = self.table[self.table['nominal'] & (self.table['status'] == 'ok')]
        if spacecraft is not None:
            d = d[d['spacecraft'] == ephemeris.resolve(spacecraft)]
        return d

    def to_csv(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.table.to_csv(path, index=False, float_format='%.4f')
        return path

    def summary(self):
        """Per spacecraft / speed scenario overview as a DataFrame."""
        rows = []
        for (sc, v), g in self.table.groupby(['spacecraft', 'vsw_kms'], sort=False):
            ok = g[g['status'] == 'ok']
            rows.append({
                'spacecraft': sc, 'vsw_kms': v, 'nominal': bool(g['nominal'].iloc[0]),
                'samples': len(g), 'mapped': len(ok),
                'foot_lon_range': ('%.0f-%.0f' % (ok['foot_lon'].min(), ok['foot_lon'].max())) if len(ok) else '',
                'foot_lat_range': ('%.0f..%.0f' % (ok['foot_lat'].min(), ok['foot_lat'].max())) if len(ok) else '',
                'frac_outward': float((ok['polarity'] > 0).mean()) if len(ok) else np.nan,
                'sources': ','.join(sorted(set(g['sc_source']))),
                'persistence_frac': float((g['map_mode'] == 'persistence').mean()),
            })
        return pd.DataFrame(rows)

    # plotting helpers live in plots.py (imported lazily: heavy dependencies)
    def plot_maps(self, **kw):
        from . import plots
        return plots.plot_maps(self, **kw)

    def plot_globe(self, **kw):
        from . import plots
        return plots.plot_globe(self, **kw)


# ---------------------------------------------------------------------------
# Core prediction
# ---------------------------------------------------------------------------

def predict(spacecraft, t0, t1, cadence_hours=6.0, vsw=None, rss=None, map_cadence_days=None,
            tolerance_days=1.0, download=True, l1_proxy=False, verbose=True):
    """Predict where spacecraft are magnetically connected to the Sun.

    Parameters
    ----------
    spacecraft : str or sequence
        'PSP', 'SolO', 'SWFO-L1' (a.k.a. 'Solar-1') and/or 'IMAP' (aliases accepted).
    t0, t1 : str or unix time (UTC)
    cadence_hours : sampling of the spacecraft track.
    vsw : None (300/400/500 km/s scenarios), a number, a sequence of scenarios,
        a callable f(unix_times) -> km/s, an array with one speed per sample,
        or a dict of those keyed by spacecraft.
    rss : PFSS source-surface radius in R_sun (default config.PFSS_RSS = 2.5).
    map_cadence_days : reuse one magnetogram for launch times within this many
        days (default 1 for spans <= 30 d, else 3) -- trades accuracy for speed.
    tolerance_days : maximum |map - launch time| before a map counts as stale.
    download : fetch missing HMI frames from JSOC (needs JSOC_EMAIL).
    l1_proxy : use Earth-minus-L1-offset for IMAP / SWFO-L1 where Horizons has
        no ephemeris (pre-launch or beyond its coverage).
    """
    rss = config.PFSS_RSS if rss is None else float(rss)
    keys = [ephemeris.resolve(s) for s in ([spacecraft] if isinstance(spacecraft, str) else spacecraft)]
    ta, tb = _to_unix(t0), _to_unix(t1)
    if tb <= ta:
        raise ValueError('t1 must be after t0')
    step = max(int(round(cadence_hours * 60)), 1)
    if map_cadence_days is None:
        map_cadence_days = 1.0 if (tb - ta) <= 30 * 86400 else 3.0

    # ---- 1. positions and speed scenarios -> one row per (spacecraft, scenario, time)
    frames = []
    for key in keys:
        trk = ephemeris.get_track(key, ta, tb, step_minutes=step, l1_proxy=l1_proxy)
        if verbose:
            n_ok = int(np.isfinite(trk['r']).sum())
            print('  %-8s %d/%d samples with an ephemeris (%s)' % (
                key, n_ok, len(trk['t']), ', '.join(sorted(set(map(str, trk['source']))))))
        for v_arr, is_nom in _scenarios(vsw, key, trk['t']):
            d = pd.DataFrame({
                'spacecraft': key, 'time_unix': trk['t'], 'sc_source': trk['source'],
                'r_rsun': trk['r'], 'sc_lon': trk['lon'], 'sc_lat': trk['lat'],
                'vsw_kms': v_arr, 'nominal': is_nom})
            frames.append(d)
    tab = pd.concat(frames, ignore_index=True)
    tab['time_utc'] = [pys.time_string(t)[:19] for t in tab['time_unix']]

    good = np.isfinite(tab['r_rsun']) & np.isfinite(tab['vsw_kms']) & (tab['vsw_kms'] > 0)
    src, delay = ballistic_source(tab['sc_lon'].values, tab['sc_lat'].values,
                                  tab['r_rsun'].values, np.where(good, tab['vsw_kms'], 1.0), rss)
    tab['src_lon'] = np.where(good, src, np.nan)
    tab['src_lat'] = np.where(good, tab['sc_lat'], np.nan)
    tab['launch_unix'] = np.where(good, tab['time_unix'] - delay, np.nan)
    for c in ('foot_lon', 'foot_lat', 'expansion', 'map_age_days'):
        tab[c] = np.nan
    tab['polarity'] = 0
    tab['map_file'] = ''
    tab['map_time_utc'] = ''
    tab['map_mode'] = ''
    tab['status'] = np.where(good, 'pending', 'no_ephemeris')

    # ---- 2. magnetogram per launch-time group (shared by all spacecraft)
    idx = np.where(good)[0]
    if idx.size:
        launch = tab['launch_unix'].values[idx]
        group = np.floor((launch - launch.min()) / (map_cadence_days * 86400.0)).astype(int)
        assign = {}
        for g in np.unique(group):
            members = idx[group == g]
            ref = float(np.median(tab['launch_unix'].values[members]))
            assign[g] = magnetogram.find_frame(ref, tolerance_days=tolerance_days, download=download)
        by_frame = {}
        for g, members in ((g, idx[group == g]) for g in np.unique(group)):
            fr = assign[g]
            if fr is None:
                tab.loc[members, 'status'] = 'no_map'
                continue
            by_frame.setdefault(fr[0], []).append((members, fr))

        # ---- 3. PFSS solve + trace, one solve per frame
        t_start = time.time()
        for n, (path, parts) in enumerate(by_frame.items(), 1):
            members = np.concatenate([p[0] for p in parts])
            _, map_t, _, mode = parts[0][1]
            try:
                pfss_out = magnetogram.solve_pfss(path, rss=rss)
                res = magnetogram.trace_down(pfss_out, tab['src_lon'].values[members],
                                             tab['src_lat'].values[members], rss)
            except Exception as e:                  # noqa: BLE001
                print('  (PFSS failed for %s: %s)' % (os.path.basename(path), config.redact(e)[:120]))
                tab.loc[members, 'status'] = 'no_map'
                continue
            tab.loc[members, 'foot_lon'] = res['foot_lon']
            tab.loc[members, 'foot_lat'] = res['foot_lat']
            tab.loc[members, 'polarity'] = res['polarity']
            tab.loc[members, 'expansion'] = res['expansion']
            tab.loc[members, 'status'] = np.where(res['ok'], 'ok', 'unresolved')
            tab.loc[members, 'map_file'] = os.path.basename(path)
            tab.loc[members, 'map_time_utc'] = pys.time_string(map_t)[:19]
            tab.loc[members, 'map_mode'] = mode
            tab.loc[members, 'map_age_days'] = (tab['launch_unix'].values[members] - map_t) / 86400.0
            if verbose and (n == 1 or n % 10 == 0 or n == len(by_frame)):
                print('  PFSS %d/%d (%s, %.0fs elapsed)' % (n, len(by_frame), os.path.basename(path)[-30:-20],
                                                           time.time() - t_start))

    tab = tab.sort_values(['spacecraft', 'vsw_kms', 'time_unix']).reset_index(drop=True)
    meta = {'spacecraft': keys, 'rss': rss, 'cadence_hours': cadence_hours,
            't0_utc': pys.time_string(ta), 't1_utc': pys.time_string(tb),
            'map_cadence_days': map_cadence_days, 'tolerance_days': tolerance_days,
            'method': 'ballistic Parker spiral to the source surface + PFSS trace to the photosphere'}
    res = MappingResult(tab, meta)
    if verbose:
        st = tab['status'].value_counts().to_dict()
        print('  status:', st)
    return res


# ---------------------------------------------------------------------------
# Convenience wrappers: encounter / rotation
# ---------------------------------------------------------------------------

def predict_encounter(enc, spacecraft=ALL_SPACECRAFT, rlim=55.0, **kw):
    """Predictions for a PSP encounter.

    The window is the time PSP spends inside `rlim` R_sun around perihelion
    (psp_regions' convention; default 55). rlim=None uses the whole orbit window.
    """
    t0, t1, t_peri = encounters.psp_encounter_span(enc, rlim=rlim)
    res = predict(spacecraft, t0, t1, **kw)
    res.meta.update(kind='encounter', encounter=enc, rlim=rlim, t_perihelion=t_peri)
    return res


def predict_rotation(cr, spacecraft=ALL_SPACECRAFT, **kw):
    """Predictions for one Carrington rotation."""
    t0, t1 = encounters.rotation_window(cr)
    res = predict(spacecraft, t0, t1, **kw)
    res.meta.update(kind='rotation', rotation=cr)
    return res
