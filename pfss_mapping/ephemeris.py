# -*- coding: utf-8 -*-
"""Spacecraft positions in the Carrington frame from JPL Horizons.

Horizons gives geometric heliocentric vectors (ICRF axes) for observed *and*
predicted trajectories. They are converted with sunpy to heliographic
Carrington longitude / latitude / radius (observer='self', no light-time).
Checked against the SPDF PSP ephemeris that psp_regions uses (2022-02-25):
longitude within ~0.07 deg, latitude within 0.003 deg, radius within 0.04%.

Coverage differs per spacecraft (probed 2026-12-03), so gaps are handled
explicitly per sample and reported in the 'source' column:
  PSP       2018-08-12 .. 2030-01-01
  SolO      2020-02-10 .. 2030-11-20
  SWFO-L1   2025-09-24 .. 2028-05-19   (Solar-1)
  IMAP      2025-09-24 .. 2026-12-14   (Horizons stops there for now)
Outside these, IMAP falls back to SWFO-L1 (both orbit Sun-Earth L1); with
l1_proxy=True the remaining gaps (and pre-launch times) use Earth minus the
L1 offset. Without it they are NaN.
"""
import json
import os
import re
import urllib.parse
import urllib.request

import numpy as np

from . import config

SPACECRAFT = {
    'PSP':  dict(name='Parker Solar Probe', command='-96', color='#ffd23f',
                 aliases=('PSP', 'PARKER', 'PARKER SOLAR PROBE', 'SPP')),
    'SOLO': dict(name='Solar Orbiter', command='-144', color='#ff4fd8',
                 aliases=('SOLO', 'SOLAR ORBITER', 'SO', 'SOLAR-ORBITER')),
    'SWFO': dict(name='SWFO-L1 (Solar-1)', command='SWFO-L1', color='#8aff80',
                 aliases=('SWFO', 'SWFO-L1', 'SWFOL1', 'SOLAR-1', 'SOLAR1', 'SOLAR 1')),
    'IMAP': dict(name='IMAP', command='-43', color='#4dd2ff', aliases=('IMAP',)),
}
_FALLBACK_CHAIN = {'IMAP': ['SWFO']}          # same orbit (Sun-Earth L1)
_API = 'https://ssd.jpl.nasa.gov/api/horizons.api?'
_MAX_ROWS = 4000


def resolve(name):
    """Canonical key ('PSP', 'SOLO', 'SWFO', 'IMAP') for a spacecraft name."""
    q = re.sub(r'\s+', ' ', str(name).strip().upper())
    for key, d in SPACECRAFT.items():
        if q == key or q in d['aliases']:
            return key
    raise ValueError('Unknown spacecraft %r. Known: %s' % (
        name, ', '.join('%s (%s)' % (k, d['name']) for k, d in SPACECRAFT.items())))


def label(key):
    return SPACECRAFT[resolve(key)]['name']


def color(key):
    return SPACECRAFT[resolve(key)]['color']


# ---------------------------------------------------------------------------
# Horizons
# ---------------------------------------------------------------------------

def _fmt(t_unix):
    import pyspedas as pys
    return pys.time_string(float(t_unix))[:16].replace('T', ' ')


def _request(command, t0, t1, step_minutes):
    q = {'format': 'json', 'COMMAND': "'%s'" % command, 'OBJ_DATA': "'NO'", 'MAKE_EPHEM': "'YES'",
         'EPHEM_TYPE': "'VECTORS'", 'CENTER': "'500@10'", 'REF_SYSTEM': "'ICRF'",
         'REF_PLANE': "'FRAME'",              # equatorial ICRF axes (default would be the ecliptic)
         'VEC_TABLE': "'1'", 'OUT_UNITS': "'KM-S'", 'CSV_FORMAT': "'YES'",
         'START_TIME': "'%s'" % _fmt(t0), 'STOP_TIME': "'%s'" % _fmt(t1),
         'STEP_SIZE': "'%dm'" % int(round(step_minutes))}
    with urllib.request.urlopen(_API + urllib.parse.urlencode(q), timeout=90) as r:
        return json.loads(r.read())['result']


def _coverage_bound(text):
    """('prior to'|'after', unix_time) parsed from a Horizons coverage error, or None."""
    import datetime as dt
    m = re.search(r'(prior to|after) A\.D\. (\d{4}-[A-Z]{3}-\d{2} \d{2}:\d{2}:\d{2})', text)
    if not m:
        return None
    when = dt.datetime.strptime(m.group(2).title(), '%Y-%b-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc)
    return m.group(1), when.timestamp()


_COVER = {}                                   # key -> [first_time, last_time] learned from Horizons


def _fetch_horizons(key, t0, t1, step_minutes):
    """(jd_tdb, xyz_km) for [t0, t1] (cached on disk); raises LookupError outside coverage."""
    cmd = SPACECRAFT[key]['command']
    os.makedirs(config.data_dir('horizons'), exist_ok=True)
    jds, xyz = [], []
    span = _MAX_ROWS * step_minutes * 60.0
    a = t0
    while a <= t1:
        b = min(a + span, t1)
        cache = config.data_dir('horizons', '%s_%d_%d_%d.npz' % (key, int(a // 60), int(b // 60), step_minutes))
        if os.path.isfile(cache):
            z = np.load(cache)
            jd, xx = z['jd'], z['xyz']
        else:
            text = _request(cmd, a, b, step_minutes)
            if '$$SOE' not in text:
                raise LookupError(text)
            rows = text.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()
            vals = [r.split(',') for r in rows if r.strip()]
            jd = np.array([float(v[0]) for v in vals])
            xx = np.array([[float(v[2]), float(v[3]), float(v[4])] for v in vals])
            np.savez_compressed(cache, jd=jd, xyz=xx)
        jds.append(jd)
        xyz.append(xx)
        if b >= t1:
            break
        a = b + step_minutes * 60.0
    return np.concatenate(jds), np.vstack(xyz)


def _to_carrington(jd_tdb, xyz_km):
    """Horizons vectors -> (unix_utc, r_Rs, lon_deg, lat_deg) in the Carrington frame."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord, CartesianRepresentation
    from astropy.time import Time
    from sunpy.coordinates import frames
    t = Time(jd_tdb, format='jd', scale='tdb').utc
    sc = SkyCoord(CartesianRepresentation(xyz_km.T * u.km), frame='hcrs', obstime=t)
    g = sc.transform_to(frames.HeliographicCarrington(obstime=t, observer='self'))
    return (np.asarray(t.unix, dtype=float), g.radius.to_value('km') / config.RS_KM,
            g.lon.to_value('deg') % 360.0, g.lat.to_value('deg'))


def _earth_l1(t_unix):
    """Earth minus the L1 offset, as a proxy for L1 spacecraft."""
    from astropy.time import Time
    from sunpy.coordinates import frames, get_earth
    t = Time(np.asarray(t_unix), format='unix', scale='utc')
    g = get_earth(t).transform_to(frames.HeliographicCarrington(obstime=t, observer='self'))
    r = g.radius.to_value('km') - config.L1_OFFSET_KM
    return r / config.RS_KM, g.lon.to_value('deg') % 360.0, g.lat.to_value('deg')


def _empty(n=0):
    return dict(t=np.full(n, np.nan), r=np.full(n, np.nan), lon=np.full(n, np.nan),
                lat=np.full(n, np.nan), source=np.array(['unavailable'] * n, dtype=object))


def get_track(spacecraft, t0, t1, step_minutes=360, l1_proxy=False):
    """Spacecraft Carrington position on a uniform grid between t0 and t1 (unix).

    Returns dict(t, r [R_sun], lon [deg], lat [deg], source) with one entry per
    sample. `source` is 'horizons', 'horizons:<other spacecraft>',
    'earth_l1_proxy' or 'unavailable' (NaN position).
    """
    key = resolve(spacecraft)
    step_minutes = max(int(round(step_minutes)), 1)
    grid = np.arange(t0, t1 + 1e-6, step_minutes * 60.0)
    out = _empty(len(grid))
    out['t'] = grid.astype(float)
    todo = np.ones(len(grid), dtype=bool)

    for k in [key] + _FALLBACK_CHAIN.get(key, []):
        if not todo.any():
            break
        lo, hi = grid[todo].min(), grid[todo].max()
        try:
            jd, xyz = _fetch_clamped(k, lo, hi, step_minutes)
        except LookupError:
            continue
        t, r, lon, lat = _to_carrington(jd, xyz)
        idx = np.where(todo)[0]
        # Samples exist at ~uniform times (TDB->UTC shifts them by ~69 s);
        # match each requested grid time to the nearest returned sample.
        j = np.clip(np.searchsorted(t, grid[idx]), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - grid[idx]) <= np.abs(t[j] - grid[idx]), j - 1, j)
        ok = np.abs(t[j] - grid[idx]) <= step_minutes * 60.0
        sel = idx[ok]
        out['r'][sel], out['lon'][sel], out['lat'][sel] = r[j[ok]], lon[j[ok]], lat[j[ok]]
        out['t'][sel] = t[j[ok]]
        out['source'][sel] = 'horizons' if k == key else 'horizons:' + k
        todo[sel] = False

    if todo.any() and l1_proxy and key in ('SWFO', 'IMAP'):
        idx = np.where(todo)[0]
        r, lon, lat = _earth_l1(grid[idx])
        out['r'][idx], out['lon'][idx], out['lat'][idx] = r, lon, lat
        out['source'][idx] = 'earth_l1_proxy'
    return out


def _fetch_clamped(key, lo, hi, step_minutes):
    """Fetch the part of [lo, hi] that Horizons covers; LookupError if none.

    Coverage limits are read from Horizons' own error text (and remembered).
    """
    cov = _COVER.setdefault(key, [-np.inf, np.inf])
    for _ in range(3):
        a, b = max(lo, cov[0]), min(hi, cov[1])
        if b - a < step_minutes * 60.0 * 0.5:
            raise LookupError('no Horizons coverage for %s in the requested range' % key)
        try:
            return _fetch_horizons(key, a, b, step_minutes)
        except LookupError as e:
            bound = _coverage_bound(str(e))
            if bound is None:
                raise
            if bound[0] == 'prior to':
                cov[0] = bound[1] + step_minutes * 60.0
            else:
                cov[1] = bound[1] - step_minutes * 60.0
    raise LookupError('no Horizons coverage for %s in the requested range' % key)
