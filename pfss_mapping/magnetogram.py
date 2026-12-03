# -*- coding: utf-8 -*-
"""HMI synoptic magnetograms, PFSS solves and field-line tracing.

* find_frame(): nearest local HMI daily synoptic frame, else a JSOC download,
  else "persistence" (the newest earlier frame; in the Carrington frame the
  PFSS field is static, so persistence is the natural forecast).
* solve_pfss(): cached PFSS solve (sunkit_magex) at a chosen source surface.
* trace_down(): trace from the source surface to the photosphere.

HMI header fixes follow psp_regions.utils.fix_hmi_meta (including its +120 deg
CRVAL1 convention); a local copy is used if psp_regions cannot be imported.
"""
import glob
import os
import re

import numpy as np

from . import config

_FILES = {'stamp': None, 'list': []}
_PFSS = {}
_PFSS_MAX = 3
_JSOC_FAILED = set()


# ---------------------------------------------------------------------------
# Frame lookup / download
# ---------------------------------------------------------------------------

def _hmi_root():
    return config.data_dir('sunpy', 'hmi')


def local_frames(refresh=False):
    """Sorted [(unix_time, path)] of local HMI daily synoptic frames."""
    from astropy.time import Time
    root = _hmi_root()
    stamp = (os.path.getmtime(root) if os.path.isdir(root) else None)
    if not refresh and _FILES['stamp'] == stamp and _FILES['list']:
        return _FILES['list']
    out = []
    for f in glob.glob(os.path.join(root, 'hmi.mrdailysynframe*.fits')):
        m = re.search(r'(\d{8})_(\d{6})', os.path.basename(f))
        if not m:
            continue
        d, t = m.groups()
        iso = '%s-%s-%sT%s:%s:%s' % (d[:4], d[4:6], d[6:], t[:2], t[2:4], t[4:])
        out.append((float(Time(iso, scale='utc').unix), f))
    out.sort()
    _FILES.update(stamp=stamp, list=out)
    return out


def download_frame(t_unix):
    """Try to fetch the HMI daily synoptic frame(s) around t from JSOC. -> bool"""
    day = int(t_unix // 86400)
    if day in _JSOC_FAILED:
        return False
    config.load_env()
    email = os.environ.get('JSOC_EMAIL')
    if not email:
        _JSOC_FAILED.add(day)
        return False
    try:
        import pyspedas as pys
        from sunpy.net import Fido, attrs as a
        t0 = pys.time_string(t_unix - 86400.0)[:19]
        t1 = pys.time_string(t_unix + 86400.0)[:19]
        res = Fido.search(a.jsoc.Notify(email), a.jsoc.Time(t0, t1),
                          a.jsoc.Series('hmi.mrdailysynframe_small_720s'))
        os.makedirs(_hmi_root(), exist_ok=True)
        Fido.fetch(res, path=_hmi_root())
        local_frames(refresh=True)
        return True
    except Exception as e:                      # noqa: BLE001
        print('  (HMI download failed: %s)' % config.redact(e)[:160])
        _JSOC_FAILED.add(day)
        return False


def find_frame(t_unix, tolerance_days=1.0, download=True):
    """Pick the magnetogram for time t.

    Returns (path, map_time, age_days, mode) with mode in
    {'nearest', 'downloaded', 'persistence'}; age_days = t - map_time
    (positive: the map is older than t). None when no frame exists at all.
    """
    for attempt in (0, 1):
        frames = local_frames()
        if not frames:
            return None
        times = np.array([f[0] for f in frames])
        i = int(np.argmin(np.abs(times - t_unix)))
        if abs(times[i] - t_unix) <= tolerance_days * 86400.0:
            return frames[i][1], times[i], (t_unix - times[i]) / 86400.0, ('downloaded' if attempt else 'nearest')
        if attempt == 0 and download and t_unix < _now() and not download_frame(t_unix):
            break
        if attempt == 0 and not download:
            break
    frames = local_frames()
    times = np.array([f[0] for f in frames])
    earlier = np.where(times <= t_unix)[0]
    j = int(earlier[-1]) if earlier.size else 0      # newest earlier frame (else earliest)
    return frames[j][1], times[j], (t_unix - times[j]) / 86400.0, 'persistence'


def _now():
    import time
    return time.time()


# ---------------------------------------------------------------------------
# PFSS
# ---------------------------------------------------------------------------

def _fix_hmi_meta(header):
    """psp_regions.utils.fix_hmi_meta when available, else a local copy."""
    utils = config.psp_regions_module('utils')
    if utils is not None:
        return utils.fix_hmi_meta(header)
    import datetime as dt
    import sunpy
    import sunpy.coordinates
    import astropy.units as u
    if header['cunit1'] == 'Degree':
        header['cunit1'] = 'deg'
    if header['cunit2'] in ('Sine Latitude', 'sin(deg)'):
        header['cunit2'] = 'deg'
        header['cdelt2'] = 180 / np.pi * header['cdelt2']
        header['cdelt1'] = np.abs(header['cdelt1'])
    if header['bunit'] == 'Mx/cm^2':
        header['bunit'] = 'G'
    if 'DATE-OBS' not in header:
        d = dt.datetime.strptime(header['T_OBS'], '%Y.%m.%d_%H:%M:%S.%f_TAI')
        header['DATE-OBS'] = d.strftime('%Y-%m-%dT%H:%M:%S.%f')
    if 'HGLT_OBS' not in header:
        earth = sunpy.coordinates.get_earth(header['DATE-OBS'])
        earth = earth.transform_to(sunpy.coordinates.HeliographicStonyhurst(obstime=earth.obstime))
        header['HGLT_OBS'] = earth.lat.to_value(u.deg)
        header['HGLN_OBS'] = earth.lon.to_value(u.deg)
        header['DSUN_OBS'] = earth.radius.to_value(u.km) * 1e3
    header['CRVAL1'] = 120 + sunpy.coordinates.sun.L0(time=header['DATE-OBS']).value
    header['CUNIT1'] = 'deg'
    return header


def solve_pfss(path, rss=None):
    """PFSS solution for an HMI frame (cached per (file, rss)). Returns pfss_out."""
    import sunpy
    import sunpy.map as smap
    from astropy.io import fits
    from sunkit_magex import pfss
    rss = config.PFSS_RSS if rss is None else float(rss)
    key = (path, rss)
    if key in _PFSS:
        return _PFSS[key]
    data, header = fits.getdata(path, header=True)
    data = np.array(data, dtype=float)
    data[np.isnan(data)] = np.nanmean(data)
    pmap = smap.Map(data, _fix_hmi_meta(header))
    pmap.meta['rsun'] = sunpy.sun.constants.radius.value
    out = pfss.pfss(pfss.Input(pmap, config.PFSS_N_RHO, rss))
    while len(_PFSS) >= _PFSS_MAX:
        _PFSS.pop(next(iter(_PFSS)))
    _PFSS[key] = out
    return out


def _tracer():
    from sunkit_magex import pfss
    return pfss.tracing.PerformanceTracer()   # FortranTracer is not usable here


def _trace(pfss_out, lon_deg, lat_deg, radius_rs):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.constants import R_sun
    lon = np.asarray(lon_deg, dtype=float).ravel()
    lat = np.asarray(lat_deg, dtype=float).ravel()
    if lon.size == 0:
        return []
    try:
        seeds = SkyCoord(lon * u.deg, lat * u.deg, radius_rs * R_sun, frame=pfss_out.coordinate_frame)
        return list(_tracer().trace(seeds, pfss_out))
    except BaseException as e:                  # noqa: BLE001  (pyo3 panics are BaseExceptions)
        if isinstance(e, KeyboardInterrupt):
            raise
        print('  (field-line tracing failed: %s)' % config.redact(e)[:160])
        return []


def trace_from_surface(pfss_out, lon_deg, lat_deg):
    """Trace from photospheric footpoints (r = 1 R_sun). Returns a list of FieldLine."""
    return _trace(pfss_out, lon_deg, lat_deg, 1.0)


def line_ends(fl):
    """(r_first, r_last) of a FieldLine in R_sun."""
    r = fl.coords.radius.to_value('m') / config.RS_M
    return float(r[0]), float(r[-1])


def trace_down(pfss_out, lon_deg, lat_deg, rss, tol=0.06):
    """Trace from source-surface points down to the photosphere.

    Returns dict of arrays (one entry per seed): foot_lon, foot_lat (deg,
    Carrington), polarity (+1/-1, sign of Br on the solar surface), expansion
    (expansion factor), ok (the line really connects the source surface and
    the photosphere). Failed seeds are NaN / ok=False.
    """
    n = np.asarray(lon_deg).size
    res = {'foot_lon': np.full(n, np.nan), 'foot_lat': np.full(n, np.nan),
           'polarity': np.zeros(n, dtype=int), 'expansion': np.full(n, np.nan),
           'ok': np.zeros(n, dtype=bool)}
    lines = _trace(pfss_out, lon_deg, lat_deg, rss)
    if len(lines) != n:
        return res
    for i, fl in enumerate(lines):
        try:
            c = fl.coords
            if len(c) < 2:
                continue
            r = c.radius.to_value('m') / config.RS_M
            inner = 0 if r[0] < r[-1] else len(r) - 1
            if not (r[inner] - 1.0 < tol and max(r[0], r[-1]) > rss - tol):
                continue                          # truncated / not a source-surface-to-photosphere line
            res['foot_lon'][i] = c.lon[inner].to_value('deg') % 360.0
            res['foot_lat'][i] = c.lat[inner].to_value('deg')
            pol = int(np.sign(fl.polarity))
            res['polarity'][i] = pol
            try:
                res['expansion'][i] = float(fl.expansion_factor)
            except Exception:                     # noqa: BLE001
                pass
            res['ok'][i] = pol != 0
        except Exception:                         # noqa: BLE001
            continue
    return res
