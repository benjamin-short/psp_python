#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modernized auto_plot for psp_waves.

Complete rewrite of the legacy auto_plot() for the v42 full-mission ephemeris
and the current pyspedas/tplot stack. Each 20-minute window produces a stacked
figure with: magnetic field (Br/Bt/Bn), AC/DC spectra, a hammerhead-style
hammogram (energy-flux spectrogram from SPAN-i), an AIA 193 A panel with PFSS
footpoints and traced field lines, the Parker-spiral position, and SPAN panels
(alpha density, solar-wind velocity, plasma beta). Windows are sorted so those
falling inside a radial quiescent region are plotted first.
"""
import os
import re
import glob
from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import AutoMinorLocator
import matplotlib.ticker as mticker
import pyspedas.projects.psp as psp
import pyspedas as pys
import cdflib

from .config import output_path, get_spedas_data_dir, get_local_data_dir, enc_flt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RS_KM = 6.957e5           # solar radius in km
MP_SI = 1.67262e-27       # proton mass in kg (SI)
MU0 = 4 * np.pi * 1e-7    # mu_0 in T^2 m / J
EV_TO_J = 1.60218e-19     # eV -> J

AIA_WAVEN = 193            # SDO AIA wavelength (Angstrom)
PFSS_RSS = 2.5             # source-surface radius in Rs (footpoint pickles were built at 3.1)
PFSS_N_RHO = 35
PY_ENV_KEYS = ['PSP_FIELDS_ID', 'PSP_FIELDS_PW', 'PSP_SWEAP_ID_BERK',
               'PSP_SWEAP_PW_BERK', 'JSOC_EMAIL']
PY_DATA_DIR_KEYS = ['SPEDAS_DATA_DIR', 'PSP_DATA_DIR']

# Directory holding the per-encounter PFSS footpoint pickles (written by
# psp_regions). Override with PSP_FOOTPOINT_DIR.
FOOTPOINT_DIR = os.environ.get(
    'PSP_FOOTPOINT_DIR',
    '~/Desktop/Quiescent Region Connectivity/pfss_outs/footpoints/')

# ---------------------------------------------------------------------------
# Credentials / environment
# ---------------------------------------------------------------------------

def _load_zshrc_env():
    """Load PSP/JSOC credentials from ~/.zshrc into os.environ if not set.

    psp_regions reads credentials at import time, so they must exist in
    os.environ before importing it. Values are never printed or logged.

    Also re-syncs pyspedas' local-data-dir config afterwards: pyspedas
    snapshots CONFIG at import time, so the env vars loaded here would
    otherwise leave psp.fields/psp.spi pointing at the default 'psp_data/'.
    """
    zsh = os.path.expanduser('~/.zshrc')
    try:
        with open(zsh) as f:
            zsh_text = f.read()
    except OSError:
        zsh_text = ''
    for key in PY_ENV_KEYS + PY_DATA_DIR_KEYS:
        if os.environ.get(key):
            continue
        m = re.search(
            r"^\s*export\s+" + key + r"=(?:'([^']*)'|\"([^\"]*)\"|([^\s#]+))",
            zsh_text, re.M)
        if m:
            val = m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else m.group(3))
            if val is not None:
                os.environ[key] = val
    # pyspedas snapshots its local_data_dir at import time; re-sync it.
    try:
        import pyspedas.projects.psp.config as _psp_cfg
        _psp_cfg.CONFIG['local_data_dir'] = get_local_data_dir()
    except Exception:
        pass


def _credentials():
    _load_zshrc_env()
    return {
        'fields_id': os.environ.get('PSP_FIELDS_ID'),
        'fields_pass': os.environ.get('PSP_FIELDS_PW'),
        'sweap_id': os.environ.get('PSP_SWEAP_ID_BERK') or os.environ.get('PSP_SWEAP_ID'),
        'sweap_pass': os.environ.get('PSP_SWEAP_PW_BERK') or os.environ.get('PSP_SWEAP_PW'),
    }


def _redact(msg):
    """Strip credential-looking values from an exception message."""
    if not isinstance(msg, str):
        msg = str(msg)
    for key in ('PSP_FIELDS_PW', 'PSP_SWEAP_PW_BERK', 'PSP_SWEAP_PW', 'PSP_FIELDS_ID',
                'PSP_SWEAP_ID_BERK', 'PSP_SWEAP_ID', 'JSOC_EMAIL',
                'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'OMLX_API_KEY'):
        val = os.environ.get(key)
        if val and len(val) > 4 and val in msg:
            msg = msg.replace(val, '<redacted>')
    return msg


def _import_psp_regions():
    """Import psp_regions.utils with the credentials in os.environ.

    Falls back to local lightweight implementations of encounter_check and
    fix_hmi_meta if the heavy psp_regions import chain fails (e.g. a missing
    optional dependency), so the auto-plot can still run.
    """
    _load_zshrc_env()
    try:
        import psp_regions.utils as pr_utils
        return _RegionsAPI(pr_utils)
    except Exception as e:
        print('  (psp_regions import failed: %s; using local fallbacks)' % _redact(e))
        return _RegionsAPI(None)


class _RegionsAPI:
    """Lightweight facade over psp_regions.utils (or local fallbacks)."""

    def __init__(self, pr_utils):
        self._utils = pr_utils

    def encounter_check(self, day):
        # Encounter detection uses the psp_waves encounter list (24 encounters,
        # within the v42 ephemeris range) rather than psp_regions' list
        # (42 encounters, v43-derived), which extends beyond the v42 data.
        return _encounter_check_local(day)

    def fix_hmi_meta(self, header):
        if self._utils is not None:
            return self._utils.fix_hmi_meta(header)
        return _fix_hmi_meta_local(header)

    @property
    def CONFIG(self):
        if self._utils is not None:
            return self._utils.CONFIG
        return {'region_data_dir': os.environ.get(
            'PSP_REGION_DATA_DIR',
            '~/Desktop/Quiescent Region Connectivity/psp_regions_radial/region_data/')}


def _encounter_check_local(day):
    """Local re-implementation of psp_regions.utils.encounter_check."""
    i_day = pys.time_float(day)
    encounter = None
    for enci, enc in enumerate(enc_flt):
        if (i_day > enc[0]) and (i_day < enc[1]):
            encounter = enci + 1
    return encounter


def _fix_hmi_meta_local(header):
    """Local re-implementation of psp_regions.utils.fix_hmi_meta."""
    import sunpy
    import datetime as _dt

    if header['cunit1'] == 'Degree':
        header['cunit1'] = 'deg'
    if header['cunit2'] == 'Sine Latitude' or header['cunit2'] == 'sin(deg)':
        header['cunit2'] = 'deg'
        header['cdelt2'] = 180 / np.pi * header['cdelt2']
        header['cdelt1'] = np.abs(header['cdelt1'])
    if header['bunit'] == 'Mx/cm^2':
        header['bunit'] = 'G'
    if 'DATE-OBS' not in header:
        date_str = header['T_OBS']
        dt = _dt.datetime.strptime(date_str, '%Y.%m.%d_%H:%M:%S.%f_TAI')
        header['DATE-OBS'] = dt.strftime('%Y-%m-%dT%H:%M:%S.%f')
    if 'HGLT_OBS' not in header:
        meta_update = _earth_obs_coord_meta_local(header['DATE-OBS'])
        header['HGLT_OBS'] = meta_update['HGLT_OBS']
        header['HGLN_OBS'] = meta_update['HGLN_OBS']
        header['DSUN_OBS'] = meta_update['DSUN_OBS']
        # DSUN_OBS is computed in km here; convert to meters.
        header['DSUN_OBS'] = header['DSUN_OBS'] * 10**3
    header['CRVAL1'] = 120 + sunpy.coordinates.sun.L0(time=header['DATE-OBS']).value
    header['CUNIT1'] = 'deg'
    return header


def _earth_obs_coord_meta_local(obstime):
    """Local re-implementation of psp_regions.utils.earth_obs_coord_meta."""
    import sunpy
    import astropy.units as u
    observer_coord = sunpy.coordinates.get_earth(obstime)
    new_obs_frame = sunpy.coordinates.HeliographicStonyhurst(obstime=observer_coord.obstime)
    observer_coord = observer_coord.transform_to(new_obs_frame)
    return {
        'HGLT_OBS': observer_coord.lat.to_value(u.deg),
        'HGLN_OBS': observer_coord.lon.to_value(u.deg),
        'DSUN_OBS': observer_coord.radius.to_value(u.km),
    }


# ---------------------------------------------------------------------------
# Ephemeris (v42 full-mission)
# ---------------------------------------------------------------------------

def _ephemeris_path():
    base = get_local_data_dir()
    return os.path.join(
        base, 'fields/l1/ephem_eclipj2000/full_mission/'
        'spp_fld_l1_ephem_eclipj2000_20180812_090000_20250831_090000_v42.cdf')


_EPH_CACHE = {}


def _load_ephemeris():
    """Load the v42 full-mission ephemeris. Returns (times, positions_km).

    Cached for the life of the process: the file is large and read-only.
    """
    if 'eph' in _EPH_CACHE:
        return _EPH_CACHE['eph']
    created = pys.cdf_to_tplot(_ephemeris_path())
    hpos = pys.get_data('position')
    times, arr = hpos[0], hpos[1]
    # Delete only the variables created here, not everything in tplot.
    for name in created:
        try:
            pys.del_data(name)
        except Exception:
            pass
    _EPH_CACHE['eph'] = (times, arr)
    return times, arr


# ---------------------------------------------------------------------------
# Encounter / quiescent-region helpers
# ---------------------------------------------------------------------------

def _encounter_for(date_str, pr_utils):
    """Return the encounter number for a date string (1-based).

    Uses the local encounter-detection routine (psp_waves' 24-encounter list,
    consistent with the v42 ephemeris). Returns None (not an exception) when
    the date is outside every encounter.
    """
    try:
        enc = pr_utils.encounter_check(date_str)
    except Exception:
        enc = None
    return enc


def _region_csv_path(pr_utils, enc):
    """Path to the radial quiescent-region CSV for an encounter."""
    region_dir = None
    if pr_utils is not None:
        try:
            region_dir = pr_utils.CONFIG.get('region_data_dir')
        except Exception:
            region_dir = None
    if region_dir is None:
        region_dir = os.environ.get(
            'PSP_REGION_DATA_DIR',
            '~/Desktop/Quiescent Region Connectivity/psp_regions_radial/region_data/')
    return os.path.join(os.path.expanduser(region_dir), 'enc_%d_regions_raw.csv' % enc)


_QUIESCENT_INTERVALS_CACHE = {}


def _quiescent_intervals(enc, pr_utils):
    """Return list of (t0_float, t1_float) quiescent intervals for an encounter."""
    if enc in _QUIESCENT_INTERVALS_CACHE:
        return _QUIESCENT_INTERVALS_CACHE[enc]
    intervals = []
    try:
        path = _region_csv_path(pr_utils, enc)
        if os.path.isfile(path):
            df = pd.read_csv(path)
            # Validate the expected header (columns are start dates / end dates).
            cols = list(df.columns)
            if 'start dates' in cols and 'end dates' in cols:
                for _, row in df.iterrows():
                    try:
                        t0 = pys.time_float(str(row['start dates']))
                        t1 = pys.time_float(str(row['end dates']))
                    except Exception:
                        continue
                    intervals.append((t0, t1))
            else:
                print('  (unrecognized quiescent CSV header: %s; skipping)' % (cols,))
    except Exception as e:
        print('  (could not read quiescent intervals for enc %d: %s)' % (enc, e))
    _QUIESCENT_INTERVALS_CACHE[enc] = intervals
    return intervals


def _is_quiescent(ti_doub, intervals):
    for t0, t1 in intervals:
        if t0 < ti_doub < t1:
            return True
    return False


# ---------------------------------------------------------------------------
# AIA 193 A image
# ---------------------------------------------------------------------------

def _hmi_date_str(hmi_file):
    """Parse the date from an HMI synoptic filename (e.g. 20220224_121200)."""
    m = re.search(r'(\d{8})_(\d{6})', hmi_file)
    if not m:
        return None
    d = m.group(1)
    t = m.group(2)
    return '%s-%s-%s %s:%s:%s' % (d[:4], d[4:6], d[6:8], t[:2], t[2:4], t[4:6])


def _earth_carrington(obstime):
    """Observer (Earth) position in carrington coordinates."""
    from sunpy.coordinates import HeliographicCarrington, get_earth
    obs = get_earth(obstime)
    target = HeliographicCarrington(obstime=obs.obstime, observer=obs)
    return obs.transform_to(target)


def _near_side_mask(lon_deg, lat_deg, obs_lon_deg, obs_lat_deg):
    """Boolean mask of photospheric points on the near side of the Sun."""
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    obs_lon = np.radians(float(obs_lon_deg))
    obs_lat = np.radians(float(obs_lat_deg))
    cos_ang = (np.sin(lat) * np.sin(obs_lat)
               + np.cos(lat) * np.cos(obs_lat) * np.cos(lon - obs_lon))
    return cos_ang > 0


_AIA_IMAGE_CACHE = {}


def _find_aia_image(target_time, max_age_hours=36.0):
    """Find a recent AIA 193 A image for the given window start.

    Returns the absolute path, or None if no image exists within
    `max_age_hours` of the window start (i.e. the overlay would be stale).
    Image dates are parsed from the filename (cheap) rather than by opening
    each file with sunpy.
    """
    key = str(pys.time_string(pys.time_float(target_time)))[:10]
    if key in _AIA_IMAGE_CACHE:
        return _AIA_IMAGE_CACHE[key]
    aia_root = os.path.join(get_spedas_data_dir(), 'sunpy/AIA', str(AIA_WAVEN))
    if not os.path.isdir(aia_root):
        return None
    target = (pys.time_float(target_time) if isinstance(target_time, str)
              else float(target_time))
    best, best_dt = None, None
    for f in glob.glob(os.path.join(aia_root, '**', '*image_lev1.fits'), recursive=True):
        m = re.search(r'(\d{4}-\d{2}-\d{2}T\d{6}Z?)', f)
        if not m:
            continue
        try:
            # Filenames look like 2022-02-25T153606Z -> 2022-02-25T15:36:06
            stamp = m.group(1).rstrip('Z')
            file_time = pys.time_float(
                stamp[:10] + 'T' + stamp[11:13] + ':' + stamp[13:15] + ':' + stamp[15:17])
        except Exception:
            continue
        dt = abs(file_time - target)
        if dt > max_age_hours * 3600.0:
            continue
        if best_dt is None or dt < best_dt:
            best, best_dt = f, dt
    _AIA_IMAGE_CACHE[key] = best
    return best


# ---------------------------------------------------------------------------
# Footpoint loading (pickled xarray, bypass the broken tplot restore)
# ---------------------------------------------------------------------------

_FILE_TIME_CACHE = {}


def _file_time_span(path):
    """(min, max) unix time from a footpoint pickle's solar_lon time coord."""
    if path in _FILE_TIME_CACHE:
        return _FILE_TIME_CACHE[path]
    span = (None, None)
    try:
        import pickle
        import xarray as xr
        from astropy.time import Time
        with open(path, 'rb') as f:
            temp = pickle.load(f)
        for i in range(1, temp[0] + 1):
            v = temp[i]
            if isinstance(v, xr.DataArray) and v.name == 'solar_lon' and 'time' in v.coords:
                times = np.array(Time(v.coords['time'].values).unix, dtype=float)
                if len(times):
                    span = (times[0], times[-1])
                break
    except Exception:
        span = (None, None)
    _FILE_TIME_CACHE[path] = span
    return span


def _footpoint_path(enc):
    region_root = os.path.expanduser(FOOTPOINT_DIR)
    candidates = glob.glob(os.path.join(region_root, 'Enc_%d_footpoint_coords*.cdf' % enc))
    candidates = [c for c in candidates if 'old' not in c]
    if not candidates:
        return None
    # Rank by overlap of the file's time span with this encounter's date range
    # (the untagged encounter-specific file often wins), then prefer the HMI
    # source and the rss=3.1 variant.
    enc_start, enc_end = enc_flt[enc - 1]

    def _overlap(c):
        s, e = _file_time_span(c)
        if s is None:
            return -1.0
        return max(0.0, min(e, enc_end) - max(s, enc_start))

    def _rank(c):
        ov = _overlap(c)
        hmi = 0 if '_hmi_' in c else 1
        m = re.search(r'_rss_(\d+)_(\d+)', c)
        rss = float(m.group(1) + '.' + m.group(2)) if m else 99.0
        exact_31 = 0 if rss == 3.1 else 1
        return (-ov, hmi, exact_31, rss)

    return sorted(candidates, key=_rank)[0]


_FOOTPOINT_CACHE = {}


def _read_footpoints(enc):
    """Read the footpoint pickle for an encounter.

    Returns a dict of numpy arrays: solar_lon, solar_lat, PSP_lon, PSP_lat,
    PSP_Rs, rss, corrected_time, Vsw_Rs, Temp_p, polarity, expansion_factor,
    and the observation time floats under 'times'. Returns None when the file
    is missing or unreadable.
    """
    if enc in _FOOTPOINT_CACHE:
        return _FOOTPOINT_CACHE[enc]
    import pickle
    import xarray as xr
    from astropy.time import Time
    path = _footpoint_path(enc)
    if path is None:
        _FOOTPOINT_CACHE[enc] = None
        return None
    try:
        with open(path, 'rb') as f:
            temp = pickle.load(f)
        arrays = {}
        solar_lon_da = None
        for i in range(1, temp[0] + 1):
            v = temp[i]
            if isinstance(v, xr.DataArray) and v.name in (
                    'solar_lon', 'solar_lat', 'PSP_lon', 'PSP_lat', 'PSP_Rs',
                    'rss', 'corrected_time', 'Vsw_Rs', 'Temp_p', 'polarity',
                    'expansion_factor'):
                arrays[v.name] = v.values
                if v.name == 'solar_lon':
                    solar_lon_da = v
        # The observation time comes from solar_lon's own time coordinate
        # (not from corrected_time, which is the plasma launch time and
        # would shift the window by the travel time).
        times = None
        if solar_lon_da is not None and 'time' in solar_lon_da.coords:
            try:
                times = np.array(Time(solar_lon_da.coords['time'].values).unix,
                                 dtype=float)
            except Exception:
                times = None
    except Exception as e:
        print('  (footpoint read failed for enc %d: %s)' % (enc, _redact(e)))
        _FOOTPOINT_CACHE[enc] = None
        return None
    if 'solar_lon' not in arrays or 'solar_lat' not in arrays:
        _FOOTPOINT_CACHE[enc] = None
        return None
    n = arrays['solar_lon'].shape[0]
    if times is None or len(times) != n:
        _FOOTPOINT_CACHE[enc] = None
        return None
    # Validate the time axis against the encounter's date range: some files
    # are anchored near the previous encounter's start, which would silently
    # misalign every window.
    try:
        enc_start, enc_end = enc_flt[enc - 1]
        if times[0] < enc_start - 86400.0 or times[-1] > enc_end + 86400.0:
            print('  (enc %d footpoint times span %s .. %s, covering more than one '
                  'encounter; per-window masking still selects the right rows)' % (
                      enc, pys.time_string(times[0]), pys.time_string(times[-1])))
    except Exception:
        pass
    arrays['times'] = times
    _FOOTPOINT_CACHE[enc] = arrays
    return arrays


# ---------------------------------------------------------------------------
# PFSS solve + field-line tracing
# ---------------------------------------------------------------------------

_HMI_FILE_CACHE = {}


def _find_hmi_file(target_time, max_age_hours=36.0):
    """Find the HMI synoptic file for a window time (nearest, bounded).

    Parses the date from the filename, which is reliable even when the header
    DATE-OBS is stale or absent (as in the 720s synoptic series). Returns None
    if no synoptic is within `max_age_hours` of the window start.
    """
    key = str(pys.time_string(pys.time_float(target_time)))[:10]
    if key in _HMI_FILE_CACHE:
        return _HMI_FILE_CACHE[key]
    hmi_root = os.path.join(get_spedas_data_dir(), 'sunpy/hmi')
    if not os.path.isdir(hmi_root):
        return None
    target = (pys.time_float(target_time) if isinstance(target_time, str)
              else float(target_time))
    best, best_dt = None, None
    for f in glob.glob(os.path.join(hmi_root, 'hmi.mrdailysynframe*.fits')):
        m = re.search(r'(\d{8})_(\d{6})', f)
        if not m:
            continue
        try:
            file_time = pys.time_float(m.group(1)[:4] + '-' + m.group(1)[4:6] + '-' + m.group(1)[6:] + ' ' + m.group(2)[:2] + ':' + m.group(2)[2:4] + ':' + m.group(2)[4:])
        except Exception:
            continue
        dt = abs(file_time - target)
        if dt > max_age_hours * 3600.0:
            continue
        if best_dt is None or dt < best_dt:
            best, best_dt = f, dt
    _HMI_FILE_CACHE[key] = best
    return best


_PFSS_CACHE = {}
_PFSS_CACHE_MAX = 2


def _solve_pfss(hmi_file, pr_utils, rss=None):
    """Solve PFSS on an HMI synoptic. Returns (pfss_out, pfss_map).

    `rss` is the source-surface radius in R_sun (default PFSS_RSS). Cached by
    (file path, rss) since a full PFSS solve is expensive.
    """
    rss = PFSS_RSS if rss is None else float(rss)
    cache_key = (hmi_file, rss)
    if cache_key in _PFSS_CACHE:
        return _PFSS_CACHE[cache_key]
    import sunpy
    import sunpy.map as sunpy_map
    from astropy.io import fits as fits_mod
    from sunkit_magex import pfss
    hmi_data, hmi_header = fits_mod.getdata(hmi_file, header=True)
    hmi_data = np.array(hmi_data, dtype=float)
    hmi_data[np.isnan(hmi_data)] = np.nanmean(hmi_data)
    new_header = pr_utils.fix_hmi_meta(hmi_header)
    pfss_map = sunpy_map.Map(hmi_data, new_header)
    pfss_map.meta['rsun'] = sunpy.sun.constants.radius.value
    pfss_in = pfss.Input(pfss_map, PFSS_N_RHO, rss)
    pfss_out = pfss.pfss(pfss_in)
    if len(_PFSS_CACHE) >= _PFSS_CACHE_MAX:
        # Evict the oldest entry (FIFO) — the cache holds one PFSS solve per
        # HMI file (i.e. per day); keeping the two most recent is enough.
        oldest = next(iter(_PFSS_CACHE))
        del _PFSS_CACHE[oldest]
    _PFSS_CACHE[cache_key] = (pfss_out, pfss_map)
    return pfss_out, pfss_map


def _trace_field_lines(pfss_out, lon_deg, lat_deg):
    """Trace PFSS field lines from the given footpoints.

    Returns an empty array when there is nothing to trace (e.g. every
    footpoint is on the far side), which the streamtracer cannot handle.
    """
    from sunkit_magex import pfss
    from astropy.coordinates import SkyCoord
    from astropy.constants import R_sun
    import astropy.units as u
    lon_tmp = np.asarray(lon_deg, dtype=float).ravel()
    lat_tmp = np.asarray(lat_deg, dtype=float).ravel()
    if lon_tmp.size == 0 or lat_tmp.size == 0:
        return np.array([], dtype=object)
    tracer = pfss.tracing.PerformanceTracer()
    r = 1.0 * R_sun  # seed at the photosphere at the stored footpoint
    seeds = SkyCoord(lon_tmp * u.deg, lat_tmp * u.deg, r, frame=pfss_out.coordinate_frame)
    return tracer.trace(seeds, pfss_out)


# ---------------------------------------------------------------------------
# SPAN moment loading
# ---------------------------------------------------------------------------

def _load_span_moments(t0_str, tf_str, species, sweap_id, sweap_pass, suffix=''):
    """Load SPAN-i L3 moment data for a date range.

    species: 'proton' (sf00) or 'alpha' (sf0a). Uses the public/Berkeley load
    path with the local cache. Returns a dict with keys DENS, VEL_RTN_SUN,
    T_TENSOR_INST, MAGF_INST, TEMP, EFLUX_VS_ENERGY, EFLUX_VS_THETA (values are
    pyspedas get_data namedtuples, or None).
    """
    datatype = 'spi_sf00' if species == 'proton' else 'spi_sf0a_l3_mom'
    psp.spi(trange=[t0_str, tf_str], datatype=datatype, level='L3',
            last_version=True, no_update=True,
            username=sweap_id, password=sweap_pass, suffix=suffix)

    def _get(name):
        try:
            d = pys.get_data(name + (suffix if suffix else ''))
        except Exception:
            return None
        return d

    out = {}
    out['DENS'] = _get('psp_spi_DENS')
    out['VEL_RTN_SUN'] = _get('psp_spi_VEL_RTN_SUN')
    out['T_TENSOR_INST'] = _get('psp_spi_T_TENSOR_INST')
    out['MAGF_INST'] = _get('psp_spi_MAGF_INST')
    out['TEMP'] = _get('psp_spi_TEMP')
    out['EFLUX_VS_ENERGY'] = _get('psp_spi_EFLUX_VS_ENERGY')
    out['EFLUX_VS_THETA'] = _get('psp_spi_EFLUX_VS_THETA')
    return out


def _span_array(var, index=1):
    """Return the data array from a get_data namedtuple (or None)."""
    if var is None:
        return None
    try:
        return var[index]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Plasma beta
# ---------------------------------------------------------------------------

def _david_rot_mat(B):
    """Rotation matrix aligning z-axis with B.

    Local re-implementation of psp_regions.davidtensor.david_rot_mat so the
    beta panel does not need to import the full psp_regions package.
    """
    mag_x, mag_y, mag_z = B[0], B[1], B[2]
    xy_mag = np.sqrt(mag_x**2 + mag_y**2)
    if xy_mag < 1e-30:
        # Purely axial field — no rotation needed.
        return np.eye(3)
    phi = np.arctan2(abs(mag_y), abs(mag_x))
    theta = np.arctan(mag_z / xy_mag)
    if mag_x > 0 and mag_y < 0:
        phi = 2. * np.pi - phi
    elif mag_x < 0 and mag_y > 0:
        phi = np.pi - phi
    elif mag_x < 0 and mag_y < 0:
        phi = phi + np.pi
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    rot_phi = np.array([[cos_phi, sin_phi, 0.0],
                        [-sin_phi, cos_phi, 0.0],
                        [0.0, 0.0, 1.0]])
    rot_theta = np.array([[cos_theta, 0.0, sin_theta],
                          [0.0, 1.0, 0.0],
                          [-sin_theta, 0.0, cos_theta]])
    return rot_theta @ rot_phi


def _compute_beta(span):
    """Compute parallel/perpendicular plasma beta and alfvén speed from SPAN data.

    Returns dict with beta_par, beta_perp, alfven_vel, T_par, T_perp, times.
    Unit handling matches psp_regions.quiescent_analysis.t_anis_beta:
      - density (cm^-3) -> 1/m^3 (x1e6)
      - magnetic field (nT) -> T (x1e-9)
      - temperature (eV) -> J (x1.60218e-19)
    """
    if span is None:
        return None
    tens = _span_array(span.get('T_TENSOR_INST'))
    mag = _span_array(span.get('MAGF_INST'))
    dens = _span_array(span.get('DENS'))
    tens_var = span.get('T_TENSOR_INST')
    if tens_var is not None:
        try:
            times = tens_var[0]
        except Exception:
            times = None
    else:
        times = None
    if tens is None or mag is None or dens is None:
        return None
    # Validate that the three arrays share a time base before truncating.
    time_arrs = []
    for var in (span.get('T_TENSOR_INST'), span.get('MAGF_INST'), span.get('DENS')):
        try:
            if var is not None:
                time_arrs.append(var[0])
        except Exception:
            pass
    if len(time_arrs) == 3:
        if not (np.array_equal(time_arrs[0], time_arrs[1]) and np.array_equal(time_arrs[0], time_arrs[2])):
            print('  (WARNING: T_TENSOR_INST / MAGF_INST / DENS time axes differ; '
                  'beta rows may be misaligned)')
    n = min(len(tens), len(mag), len(dens))
    tens = tens[:n]
    mag = mag[:n]
    dens_cm3 = dens[:n]
    if times is None:
        times = np.arange(n, dtype=float)
    else:
        times = times[:n]
    density_SI = dens_cm3 * 1e6  # cm^-3 -> m^-3
    beta_par = np.full(n, np.nan)
    beta_perp = np.full(n, np.nan)
    alfven = np.full(n, np.nan)
    t_par = np.full(n, np.nan)
    t_perp = np.full(n, np.nan)
    for j in range(n):
        Bx, By, Bz = mag[j, 0], mag[j, 1], mag[j, 2]
        B_nT = np.sqrt(Bx**2 + By**2 + Bz**2)
        B_mag = B_nT * 1e-9  # nT -> T
        if B_mag == 0 or not np.isfinite(B_mag) or not np.isfinite(density_SI[j]):
            continue
        rot = _david_rot_mat([Bx, By, Bz])
        try:
            rot_inv = np.linalg.inv(rot)
        except Exception:
            continue
        Txx, Tyy, Tzz = tens[j, 0], tens[j, 1], tens[j, 2]
        Txy, Txz, Tyz = tens[j, 3], tens[j, 4], tens[j, 5]
        tensor = np.array([[Txx, Txy, Txz], [Txy, Tyy, Tyz], [Txz, Tyz, Tzz]])
        tmp = rot @ tensor
        tens_fin = tmp @ rot_inv
        T_par_tmp = tens_fin[0, 0]
        T_perp_tmp = (tens_fin[1, 1] + tens_fin[2, 2]) / 2.0
        T_par_J = T_par_tmp * EV_TO_J
        T_perp_J = T_perp_tmp * EV_TO_J
        beta_par[j] = 2 * MU0 * density_SI[j] * T_par_J / B_mag**2
        beta_perp[j] = 2 * MU0 * density_SI[j] * T_perp_J / B_mag**2
        alfven[j] = B_mag / np.sqrt(MU0 * MP_SI * density_SI[j]) * 1e-3  # km/s
        t_par[j] = T_par_tmp
        t_perp[j] = T_perp_tmp
    return {
        'times': times,
        'beta_par': beta_par,
        'beta_perp': beta_perp,
        'alfven_vel': alfven,
        'T_par': t_par,
        'T_perp': t_perp,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

class MathTextSciFormatter(mticker.Formatter):
    def __init__(self, fmt="%1.0e"):
        self.fmt = fmt

    def __call__(self, x, pos=None):
        s = self.fmt % x
        decimal_point = '.'
        positive_sign = '+'
        tup = s.split('e')
        significand = tup[0].rstrip(decimal_point)
        sign = tup[1][0].replace(positive_sign, '')
        exponent = tup[1][1:].lstrip('0')
        if exponent:
            exponent = '10^{%s%s}' % (sign, exponent)
        if significand and exponent:
            s = r'%s{\times}%s' % (significand, exponent)
        else:
            s = r'%s%s' % (significand, exponent)
        return "${}$".format(s)


def _save_window(fig, ti_doub, save_subdir='psp_pictures/'):
    savepath = output_path(save_subdir) + pys.time_string(ti_doub, fmt='%Y/%m/%d/')
    savename = "psp_" + pys.time_string(ti_doub, fmt='%Y%m%d%H%M') + "_plot.png"
    os.makedirs(savepath, exist_ok=True)
    fig.savefig(savepath + savename, bbox_inches='tight', pad_inches=0.2)
    print('Saved:', pys.time_string(ti_doub, fmt='%Y-%m-%d/%H:%M'))


# ---------------------------------------------------------------------------
# Hammogram panel
# ---------------------------------------------------------------------------

def _hammogram_panel(axs, times, eflux, energy_vals, title):
    """Hammerhead-style VDF plot: energy-flux spectrogram over time.

    times: (N,), eflux: (N, E), energy_vals: (N, E) or (E, N) or (E,)
    """
    if eflux is None or energy_vals is None:
        axs.text(0.5, 0.5, 'No SPAN-i data', ha='center', va='center', transform=axs.transAxes)
        axs.set_title(title)
        return
    eflux = np.asarray(eflux)
    energy_vals = np.asarray(energy_vals)
    n = len(times)
    if eflux.shape[0] != n:
        axs.text(0.5, 0.5, 'EFLUX/time mismatch', ha='center', va='center', transform=axs.transAxes)
        axs.set_title(title)
        return
    # Normalize the energy grid: it may be (E,), (N, E) or (E, N).
    if energy_vals.ndim == 2:
        if energy_vals.shape[0] == n and energy_vals.shape[1] == eflux.shape[1]:
            energy = np.nanmedian(energy_vals, axis=0)
        elif energy_vals.shape[1] == n and energy_vals.shape[0] == eflux.shape[1]:
            energy = np.nanmedian(energy_vals, axis=1)
        else:
            energy = energy_vals.ravel()
    elif energy_vals.ndim == 1:
        energy = energy_vals
    else:
        energy = energy_vals.ravel()
    # Guard against a grid that does not match the flux columns.
    if len(energy) != eflux.shape[1]:
        axs.text(0.5, 0.5, 'Energy grid mismatch (%d vs %d)' % (len(energy), eflux.shape[1]),
                 ha='center', va='center', transform=axs.transAxes)
        axs.set_title(title)
        return
    mask = (np.isfinite(eflux)) & (eflux > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_flux = np.where(mask, np.log10(eflux), np.nan)
    # Keep only positive energy bins; drop their flux columns to stay aligned.
    positive = energy > 0
    if not positive.all():
        energy = energy[positive]
        log_flux = log_flux[:, positive]
    if energy.size == 0 or not np.isfinite(log_flux).any():
        axs.text(0.5, 0.5, 'No positive-energy flux', ha='center', va='center', transform=axs.transAxes)
        axs.set_title(title)
        return
    axs.pcolormesh(times, energy, log_flux.T, cmap='inferno',
                   shading='auto', vmin=np.nanmin(log_flux) if np.isfinite(log_flux).any() else 0,
                   vmax=np.nanmax(log_flux) if np.isfinite(log_flux).any() else 1)
    axs.set_yscale('log')
    axs.set_ylabel('Energy (eV)')
    axs.set_title(title)
    axs.set_xlabel('Time')
    _set_time_axis(axs, times, n=4)


# ---------------------------------------------------------------------------
# AIA + PFSS panel
# ---------------------------------------------------------------------------

def _aia_pfss_panel(fig, grid_cell, enc, ti_doub, pr_utils, window_width=1200.0):
    """AIA 193 A image with PFSS footpoints and traced field lines."""
    import sunpy.map as sunpy_map
    from astropy.coordinates import SkyCoord
    from astropy.constants import R_sun
    import astropy.units as u

    aia_path = _find_aia_image(ti_doub)
    fps = _read_footpoints(enc)

    if aia_path is None:
        # No recent AIA image: still show footpoints on a blank disk so the
        # PFSS context is not lost.
        ax = fig.add_subplot(grid_cell)
        ax.set_title('AIA 193 A (no image in cache)', fontsize=12)
        ax.text(0.5, 0.97, 'No AIA 193 A image within 36 h', ha='center', va='top',
                transform=ax.transAxes, fontsize=9, color='yellow')
        _plot_footpoints_blank(ax, fps, enc, ti_doub, window_width)
        return ax
    aia_map = sunpy_map.Map(aia_path)
    ax = fig.add_subplot(grid_cell, projection=aia_map)
    ax.set_title('AIA 193 A, Encounter %d\n(%s)' % (
        enc, aia_map.date.strftime('%Y-%m-%d %H:%M')), fontsize=11)
    aia_map.plot(clip_interval=(1, 99.99) * u.percent, cmap='binary_r')

    # Footpoints in the window (by time).
    if fps is None or 'times' not in fps or len(fps['times']) == 0:
        ax.text(0.5, 0.03, 'No footpoint file for enc %d' % enc,
                ha='center', transform=ax.transAxes, fontsize=10, color='yellow')
        return ax
    times = fps['times']
    lat = fps['solar_lat']
    lon = fps['solar_lon']
    tf_doub = ti_doub + window_width
    mask = (times >= ti_doub) & (times <= tf_doub)
    w_lon = lon[mask]
    w_lat = lat[mask]
    if len(w_lon) == 0:
        ax.text(0.5, 0.03, 'No footpoints in window',
                ha='center', transform=ax.transAxes, fontsize=10, color='yellow')
        return ax

    # Use one obstime (the HMI synoptic date when available) for the dots,
    # the traced lines, and the visibility test.
    hmi_file = _find_hmi_file(ti_doub)
    hmi_date = _hmi_date_str(hmi_file) if hmi_file is not None else None
    obstime = hmi_date if hmi_date else aia_map.date
    obs = _earth_carrington(obstime)

    # Keep only near-side footpoints (far-side points would project onto
    # the visible disk and mislead the overlay).
    vis = _near_side_mask(w_lon, w_lat, obs.lon.value, obs.lat.value)
    w_lon = w_lon[vis]
    w_lat = w_lat[vis]
    if len(w_lon) == 0:
        ax.text(0.5, 0.03, 'No near-side footpoints in window',
                ha='center', transform=ax.transAxes, fontsize=10, color='yellow')
        return ax

    # Convert carrington footpoints to the AIA map frame.
    sol_coords = SkyCoord(w_lon * u.deg, w_lat * u.deg, frame='heliographic_carrington',
                          obstime=obstime, observer='earth')
    sol_coords_aia = sol_coords.transform_to(aia_map.coordinate_frame)
    ax.plot_coord(sol_coords_aia, '.', color='lime', markersize=9, label='PFSS Footpoints')

    # Trace field lines and plot them (clipped to the visible disk).
    if hmi_file is not None:
        try:
            pfss_out, _ = _solve_pfss(hmi_file, pr_utils)
            field_lines = _trace_field_lines(pfss_out, w_lon, w_lat)
            for fl in field_lines:
                if fl.coords.shape != (0,):
                    coords = fl.coords
                    mask_r = coords.radius < 1.15 * R_sun
                    if mask_r.any():
                        coords = coords[mask_r]
                        # Keep only near-side points.
                        hgc = coords.transform_to('heliographic_carrington')
                        vis2 = _near_side_mask(hgc.lon.value, hgc.lat.value,
                                               obs.lon.value, obs.lat.value)
                        if vis2.any():
                            coords2 = coords[vis2].transform_to(aia_map.coordinate_frame)
                            ax.plot_coord(coords2, color='cyan', linewidth=1.2, alpha=0.8)
        except BaseException as e:
            # The streamtracer can panic on degenerate input (pyo3 PanicException
            # is a BaseException, not an Exception) — the panel is decorative.
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            print('  (PFSS field-line trace skipped: %s)' % _redact(e))
    else:
        print('  (No HMI synoptic found; footpoints plotted without field lines)')
    return ax


def _plot_footpoints_blank(ax, fps, enc, ti_doub, window_width=1200.0):
    """Plot footpoints on a blank disk when no AIA image is available."""
    from astropy.coordinates import SkyCoord
    from sunpy.coordinates import Helioprojective
    import astropy.units as u

    if fps is None or 'times' not in fps or len(fps['times']) == 0:
        ax.text(0.5, 0.5, 'No footpoint file for enc %d' % enc,
                ha='center', va='center', transform=ax.transAxes, fontsize=10, color='yellow')
        return
    times = fps['times']
    lat = fps['solar_lat']
    lon = fps['solar_lon']
    tf_doub = ti_doub + window_width
    mask = (times >= ti_doub) & (times <= tf_doub)
    w_lon = lon[mask]
    w_lat = lat[mask]
    if len(w_lon) == 0:
        ax.text(0.5, 0.5, 'No footpoints in window',
                ha='center', va='center', transform=ax.transAxes, fontsize=10, color='yellow')
        return

    # Use the HMI synoptic date when available so the projection is consistent
    # with the footpoint generation, else the window time.
    hmi_file = _find_hmi_file(ti_doub)
    hmi_date = _hmi_date_str(hmi_file) if hmi_file is not None else None
    obs_time = hmi_date if hmi_date else pys.time_string(ti_doub)
    obs = _earth_carrington(obs_time)
    vis = _near_side_mask(w_lon, w_lat, obs.lon.value, obs.lat.value)
    w_lon = w_lon[vis]
    w_lat = w_lat[vis]
    if len(w_lon) == 0:
        ax.text(0.5, 0.5, 'No near-side footpoints in window',
                ha='center', va='center', transform=ax.transAxes, fontsize=10, color='yellow')
        return

    ax.set_aspect('equal')
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    circle = plt.Circle((0, 0), 1.0, fill=False, edgecolor='gray', linewidth=1.5)
    ax.add_patch(circle)
    ax.text(0, 0, '%s Encounter %d' % (pys.time_string(ti_doub, fmt='%Y-%m-%d %H:%M'), enc),
            ha='center', va='center', fontsize=8, color='gray')
    # Footpoints: project onto a helioprojective disk (normalized to Rs).
    sol_coords = SkyCoord(w_lon * u.deg, w_lat * u.deg, frame='heliographic_carrington',
                          obstime=obs_time, observer='earth')
    disk_frame = Helioprojective(obstime=obs_time, observer='earth', rsun=1.0 * u.R_sun)
    helio = sol_coords.transform_to(disk_frame)
    rsun_arcsec = disk_frame.angular_radius.to(u.arcsec).value
    x = helio.Tx.to(u.arcsec).value / rsun_arcsec
    y = helio.Ty.to(u.arcsec).value / rsun_arcsec
    ax.plot(x, y, '.', color='lime', markersize=9)


# ---------------------------------------------------------------------------
# Per-window panel plotting
# ---------------------------------------------------------------------------

def _plot_window(window, days_data, pr_utils, fast=True):
    """Plot one 20-minute window."""
    ti_doub, tf_doub, enc, is_q = window
    date_str = pys.time_string(ti_doub, fmt='%Y-%m-%d')

    mag = days_data['mag']
    acspec = days_data['acspec']
    dcspec = days_data['dcspec']
    vel_spc = days_data['vel_spc']
    eph = days_data['ephemeris']
    span_proton = days_data['span_proton']
    span_alpha = days_data['span_alpha']

    # ---- Extract window data ----
    if mag is not None and len(mag) > 1:
        mag_times = mag[0]
        mag_arr = mag[1]
    else:
        mag_times = np.array([])
        mag_arr = np.zeros((0, 3))
    mag_where = np.where((mag_times > ti_doub) & (mag_times < tf_doub))[0]

    def _extract(d):
        if d is None:
            return None, None
        t = d[0]
        arr = d[1]
        w = np.where((t > ti_doub) & (t < tf_doub))[0]
        return t[w], arr[w]

    ac_time_w, ac_data_w = _extract(acspec)
    dc_time_w, dc_data_w = _extract(dcspec)
    vel_spc_time, vel_spc_arr = _extract(vel_spc)

    # ---- Grid ----
    fig = plt.figure(figsize=(25, 32))
    gs = gridspec.GridSpec(7, 2, width_ratios=[1, 1],
                          height_ratios=[1.0, 1.0, 1.0, 1.7, 1.3, 1.2, 1.1],
                          hspace=0.34, wspace=0.22)

    title = pys.time_string(ti_doub, fmt='%Y-%m-%d/%H:%M:%S') + ' Encounter ' + str(enc)
    title += '  [Quiescent]' if is_q else '  [Non-quiescent]'

    # ---- Magnetic field ----
    axs1 = fig.add_subplot(gs[0, :])
    axs1.set_title(title, fontsize=18)
    if len(mag_where) > 0:
        B_time = mag_times[mag_where]
        B_data = mag_arr[mag_where, :]
        linewidth = 0.4 if fast else 0.2
        # Plot against time so gaps in the data are visible on the axis.
        axs1.plot(B_time, B_data[:, 0], linewidth=linewidth, label='Br')
        axs1.plot(B_time, B_data[:, 1], linewidth=linewidth, label='Bt')
        axs1.plot(B_time, B_data[:, 2], linewidth=linewidth, label='Bn')
        axs1.legend(loc='upper right')
        axs1.set_ylabel('mag_RTN (nT)')
        axs1.grid(True)
        axs1.yaxis.set_minor_locator(AutoMinorLocator())
        _set_time_axis(axs1, B_time, n=4)
        axs1.set_xlabel('Time (UTC)')
    else:
        axs1.text(0.5, 0.5, 'No magnetic field data', ha='center', va='center', transform=axs1.transAxes)

    # ---- AC spec ----
    axs2 = fig.add_subplot(gs[1, :])
    if ac_data_w is not None and len(ac_data_w) > 0:
        _plot_spec_panel(axs2, ac_time_w, ac_data_w, days_data.get('acspec_freq'),
                         'ac_spec (Hz)', noise=days_data.get('acspec_noise'))
    else:
        axs2.text(0.5, 0.5, 'No AC spec data', ha='center', va='center', transform=axs2.transAxes)

    # ---- DC spec ----
    axs3 = fig.add_subplot(gs[2, :])
    if dc_data_w is not None and len(dc_data_w) > 0:
        _plot_spec_panel(axs3, dc_time_w, dc_data_w, days_data.get('dcspec_freq'),
                         'dc_spec (Hz)', noise=days_data.get('dcspec_noise'))
    else:
        axs3.text(0.5, 0.5, 'No DC spec data', ha='center', va='center', transform=axs3.transAxes)

    # ---- AIA + PFSS ----
    _aia_pfss_panel(fig, gs[3, 0], enc, ti_doub, pr_utils, window_width=days_data.get('window_width', 1200.0))

    # ---- Parker position ----
    axs5 = fig.add_subplot(gs[3, 1])
    _plot_parker_position(axs5, ti_doub, tf_doub, enc, eph)

    # ---- Hammogram ----
    axs6 = fig.add_subplot(gs[4, :])
    _hammogram_panel_from_span(axs6, span_proton, ti_doub, tf_doub)

    # ---- SPAN panels: alpha density | velocity | beta ----
    axs_dens = fig.add_subplot(gs[5, 0])
    _plot_alpha_density(axs_dens, span_alpha, ti_doub, tf_doub)

    axs_vel = fig.add_subplot(gs[5, 1])
    _plot_solar_wind_velocity(axs_vel, span_proton, vel_spc_time, vel_spc_arr, ti_doub, tf_doub)

    # ---- Plasma beta (full-width strip) ----
    axs_beta = fig.add_subplot(gs[6, :])
    _plot_plasma_beta(axs_beta, days_data.get('beta'), ti_doub, tf_doub)

    fig.suptitle('PSP Auto Plot - %s' % date_str, fontsize=22)
    plt.tight_layout()
    _save_window(fig, ti_doub)
    plt.close(fig)
    return fig



# ---- SPAN panel helpers ----

def _span_window_mask(var, ti_doub, tf_doub):
    """Return (times, arr) for the window from a get_data namedtuple."""
    if var is None:
        return None, None
    try:
        t = var[0]
        arr = var[1]
    except Exception:
        return None, None
    m = (t > ti_doub) & (t < tf_doub)
    return t[m], arr[m]


def _plot_alpha_density(axs, span_alpha, ti_doub, tf_doub):
    """Alpha density panel (SPAN-i sf0a DENS)."""
    dens_var = span_alpha.get('DENS') if span_alpha else None
    t, arr = _span_window_mask(dens_var, ti_doub, tf_doub)
    if t is None or len(t) == 0 or np.asarray(arr).ndim != 1:
        axs.text(0.5, 0.5, 'No alpha data', ha='center', va='center', transform=axs.transAxes)
        axs.set_title('Alpha density (SPAN-i)')
        return
    axs.plot(t, arr, linewidth=0.8, color='tab:green')
    axs.set_ylabel('Alpha density (cm$^{-3}$)')
    axs.set_title('Alpha density (SPAN-i)')
    axs.grid(True)
    _set_time_axis(axs, t, n=4)


def _plot_solar_wind_velocity(axs, span_proton, vel_spc_time, vel_spc_arr, ti_doub, tf_doub):
    """Solar-wind velocity panel: SPAN first, SPC fallback."""
    vel_var = span_proton.get('VEL_RTN_SUN') if span_proton else None
    t, arr = _span_window_mask(vel_var, ti_doub, tf_doub)
    if t is not None and len(t) > 0 and arr.ndim == 2 and arr.shape[1] >= 3:
        vel_mag = np.sqrt(arr[:, 0]**2 + arr[:, 1]**2 + arr[:, 2]**2)
        axs.plot(t, vel_mag, linewidth=0.8, color='tab:orange')
        axs.set_ylabel('Velocity (km/s)')
        axs.set_title('Solar-wind velocity (SPAN-i)')
        axs.grid(True)
        _set_time_axis(axs, t, n=4)
        return
    # Fall back to SPC
    if vel_spc_time is not None and vel_spc_arr is not None and len(vel_spc_time) > 0:
        m = (vel_spc_time > ti_doub) & (vel_spc_time < tf_doub)
        if m.any():
            vel_mag = np.sqrt(vel_spc_arr[:, 0]**2 + vel_spc_arr[:, 1]**2 + vel_spc_arr[:, 2]**2)
            axs.plot(vel_spc_time[m], vel_mag[m], linewidth=0.8, color='tab:blue')
            axs.set_ylabel('Velocity (km/s)')
            axs.set_title('Solar-wind velocity (SPC)')
            axs.grid(True)
            _set_time_axis(axs, vel_spc_time[m], n=4)
            return
    axs.text(0.5, 0.5, 'No velocity data', ha='center', va='center', transform=axs.transAxes)
    axs.set_title('Solar-wind velocity')


def _plot_plasma_beta(axs, result, ti_doub, tf_doub):
    """Plasma beta panel (beta_par and beta_perp, SPAN-i)."""
    if result is None or len(result['times']) == 0:
        axs.text(0.5, 0.5, 'No beta data', ha='center', va='center', transform=axs.transAxes)
        axs.set_title('Plasma beta (SPAN-i)')
        return
    times = result['times']
    m = (times > ti_doub) & (times < tf_doub)
    if not m.any():
        axs.text(0.5, 0.5, 'No beta data in window', ha='center', va='center', transform=axs.transAxes)
        axs.set_title('Plasma beta (SPAN-i)')
        return
    axs.plot(times[m], result['beta_par'][m], linewidth=0.8, color='tab:red', label='beta_par')
    axs.plot(times[m], result['beta_perp'][m], linewidth=0.8, color='tab:purple', label='beta_perp')
    axs.set_ylabel('Plasma beta')
    axs.set_title('Plasma beta (SPAN-i)')
    axs.grid(True)
    axs.legend(loc='upper right', fontsize=8)
    _set_time_axis(axs, times[m], n=4)



def _set_time_axis(axs, times, n=4, fontsize=8):
    """Format a unix-time axis with readable UTC labels."""
    times = np.asarray(times)
    if times.size == 0:
        return
    idx = np.linspace(0, times.size - 1, min(n, times.size)).astype(int)
    axs.set_xticks(times[idx])
    axs.set_xticklabels([pys.time_string(times[i], fmt='%H:%M:%S') for i in idx],
                        rotation=30, ha='right', fontsize=fontsize)


def _noise_floor(data):
    """Per-day noise floor: nanmedian of the column (0 -> NaN)."""
    import warnings
    ac_tmp = np.array(data, dtype=float)
    ac_tmp[ac_tmp == 0] = np.nan
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        noise = np.nanmedian(ac_tmp, axis=0)
    # Guard against a non-finite or non-positive noise floor.
    noise = np.where(np.isfinite(noise) & (noise > 0), noise, np.nanmedian(ac_tmp))
    return noise


def _plot_spec_panel(axs, time_w, data_w, freq_arr, ylabel, noise=None):
    """Plot one AC/DC spec panel (pcolormesh of 10*log10(flux/noise))."""
    try:
        ac_tmp = np.array(data_w, dtype=float)
        ac_tmp[ac_tmp == 0] = np.nan
        if noise is None:
            noise = _noise_floor(ac_tmp)
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.where(np.isfinite(ac_tmp) & (ac_tmp > 0) & (noise > 0),
                           10 * np.log10(ac_tmp / noise), np.nan)
        data_plot = out.T
        if freq_arr is not None:
            freq = freq_arr
        else:
            freq = np.arange(data_plot.shape[0])
        axs.pcolormesh(time_w, freq, data_plot, cmap='nipy_spectral', shading='nearest', vmin=-5, vmax=35)
        axs.set_yscale('log')
        axs.set_ylabel(ylabel)
        axs.set_title(ylabel.split(' ')[0] + ' spectrum')
        axs.yaxis.set_major_formatter(MathTextSciFormatter("%1.2e"))
        _set_time_axis(axs, time_w, n=4)
    except Exception as e:
        axs.text(0.5, 0.5, 'Spec plot failed: %s' % e, ha='center', va='center', transform=axs.transAxes)


def _plot_parker_position(axs, ti_doub, tf_doub, enc, eph):
    """Plot PSP position in orbit (Parker spiral context).

    The ephemeris is hourly, so the window arc is interpolated linearly between
    bracketing ephemeris points.
    """
    eph_times, eph_arr = eph
    if eph_times is None or len(eph_times) == 0:
        axs.text(0.5, 0.5, 'No ephemeris data', ha='center', va='center', transform=axs.transAxes)
        axs.set_title('PSP Position in Orbit')
        return
    # Encounter orbit arc
    enc_index = enc - 1 if enc is not None else None
    if enc_index is not None and enc_index < len(enc_flt):
        enc_start, enc_end = enc_flt[enc_index]
        where = np.where((eph_times > enc_start) & (eph_times < enc_end))[0]
        if len(where) > 0:
            x = eph_arr[where, 0] / RS_KM
            y = eph_arr[where, 1] / RS_KM
            axs.plot(x, y, color='whitesmoke', linewidth=0.8)
    axs.plot(0, 0, color='goldenrod', marker='o', markersize=8)
    axs.set_facecolor('xkcd:navy')

    # Window arc (interpolated)
    mask = (eph_times >= ti_doub) & (eph_times <= tf_doub)
    if mask.sum() >= 2:
        xs = eph_arr[mask, 0]
        ys = eph_arr[mask, 1]
    else:
        times_q = np.linspace(ti_doub, tf_doub, 20)
        xs = np.interp(times_q, eph_times, eph_arr[:, 0])
        ys = np.interp(times_q, eph_times, eph_arr[:, 1])
    axs.plot(xs / RS_KM, ys / RS_KM, marker='^', color='xkcd:blood orange',
             markersize=5, linestyle='-', linewidth=1.0)
    r0 = np.sqrt((xs[0] / RS_KM)**2 + (ys[0] / RS_KM)**2)
    axs.text(5, -75, 'PSP Radial Distance: %.1f Rs' % r0, color='whitesmoke', fontsize=12)
    axs.set_aspect(1)
    axs.set_title('PSP Position in Orbit')


def _hammogram_panel_from_span(axs, span, ti_doub, tf_doub):
    """Plot the hammogram from a SPAN proton/alpha dict."""
    eflux_var = span.get('EFLUX_VS_ENERGY') if span else None
    if eflux_var is None:
        axs.text(0.5, 0.5, 'No EFLUX_VS_ENERGY data', ha='center', va='center', transform=axs.transAxes)
        axs.set_title('Hammogram (proton EFLUX vs energy)')
        return
    times = eflux_var[0]
    eflux = np.asarray(eflux_var[1])
    energy_vals = eflux_var[2] if len(eflux_var) > 2 else None
    if eflux.ndim != 2:
        axs.text(0.5, 0.5, 'Unsupported EFLUX_VS_ENERGY shape %s' % (eflux.shape,),
                 ha='center', va='center', transform=axs.transAxes)
        axs.set_title('Hammogram (proton EFLUX vs energy)')
        return
    m = (times > ti_doub) & (times < tf_doub)
    if not m.any():
        axs.text(0.5, 0.5, 'No SPAN data in window', ha='center', va='center', transform=axs.transAxes)
        return
    # Energy grid may be (N, E), (E, N) or (E,). Slice per-window only if the
    # first axis is the time axis.
    if energy_vals is not None:
        ev = np.asarray(energy_vals)
        if ev.ndim == 2 and ev.shape[0] == len(times):
            energy_vals = ev[m]
        elif ev.ndim == 2 and ev.shape[1] == len(times):
            energy_vals = ev[:, m]
    _hammogram_panel(axs, times[m], eflux[m], energy_vals,
                     'Hammogram (proton EFLUX vs energy)')


# ---------------------------------------------------------------------------
# Spec (AC/DC) loading from the local cache
# ---------------------------------------------------------------------------

_MISSING_CACHE_NOTED = set()


def _note_missing_cache(datatype):
    """One-time note that a direct-CDF loader has no local cache."""
    if datatype in _MISSING_CACHE_NOTED:
        return
    _MISSING_CACHE_NOTED.add(datatype)
    print('  (%s not found in the local cache; AC/DC/SPC panels will be empty '
          'unless the data is pre-downloaded, e.g. via psp.fields/psp.spc)' % datatype)


def _load_spec_file(path, instrument=None):
    """Load a single dfb spec CDF via cdflib. Returns dict or None."""
    try:
        cdf = cdflib.CDF(path)
        zvars = cdf.cdf_info().zVariables
        epoch_var = next((z for z in zvars if z.startswith('epoch_')), None)
        freq_var = next((z for z in zvars if 'frequency_bins' in z), None)
        if instrument is not None:
            # Match the expected data variable for this instrument
            # (e.g. psp_fld_l2_dfb_ac_spec_SCMvlfhg).
            data_var = next((z for z in zvars if 'frequency_bins' not in z
                             and not z.startswith('epoch_')
                             and 'saturation' not in z
                             and instrument in z), None)
        else:
            data_var = next((z for z in zvars if 'frequency_bins' not in z
                             and not z.startswith('epoch_')
                             and 'saturation' not in z), None)
        if epoch_var is None or data_var is None:
            return None
        epoch_ns = cdf.varget(epoch_var)
        times = np.array(cdflib.cdfepoch.unixtime(epoch_ns))
        freq = cdf.varget(freq_var) if freq_var else None
        data = np.asarray(cdf.varget(data_var), dtype=float)
        # Mask CDF fill values (e.g. -9.99e30) to NaN.
        data = np.where(np.abs(data) > 1e29, np.nan, data)
        if freq is not None:
            freq = np.asarray(freq, dtype=float)
            freq = freq[0] if freq.ndim == 2 else freq
        return {'times': times, 'data': data, 'freq': freq}
    except Exception:
        return None


def _load_spec(t0_str, tf_str, datatype='dfb_ac_spec', instruments=None):
    """Load spec CDFs for a date range from the local cache.

    Uses the first instrument in `instruments` that has data. Defaults to the
    instrument actually present in the local cache (SCMvlfhg for AC,
    SCMulfhg for DC). Returns dict with times, data (N, F), and freq (F,),
    or None.
    """
    if instruments is None:
        # The local cache holds SCM-instrument files; keep the legacy
        # dV12hg/dV34hg names as fallbacks for other caches.
        instruments = (('SCMvlfhg', 'dV12hg', 'dV34hg')
                       if datatype == 'dfb_ac_spec'
                       else ('SCMulfhg', 'dV12hg', 'dV34hg'))
    base = os.path.join(get_local_data_dir(), 'fields/l2', datatype)
    if not os.path.isdir(base):
        _note_missing_cache(datatype)
        return None
    t0 = pys.time_float(t0_str)
    t1 = pys.time_float(tf_str)
    # Iterate over the calendar days touched by [t0, t1): the local cache is
    # organized by day-token filenames under fields/l2/<datatype>/<YYYY>/<MM>/.
    # Day-outer/instrument-inner so each day uses the best available instrument.
    times_list = []
    data_list = []
    freq_list = []
    day = pys.time_float(pys.time_string(t0)[:10])  # midnight of the first day
    while day < t1:
        day_str = pys.time_string(day)[:10]
        parts = day_str.split('-')
        day_dir = os.path.join(base, parts[0], parts[1])
        search_dir = day_dir if os.path.isdir(day_dir) else base
        day_token = '_%s%s%s_' % (parts[0], parts[1], parts[2])
        day_times, day_data, day_freq = [], [], None
        for instrument in instruments:
            instrument_times, instrument_data, instrument_freq = [], [], None
            for f in sorted(glob.glob(os.path.join(search_dir, '*%s*.cdf' % instrument))):
                if day_token not in os.path.basename(f):
                    continue
                loaded = _load_spec_file(f, instrument)
                if loaded is None:
                    continue
                mask = (loaded['times'] >= t0) & (loaded['times'] < t1)
                if not mask.any():
                    continue
                instrument_times.append(loaded['times'][mask])
                instrument_data.append(loaded['data'][mask])
                if loaded['freq'] is not None:
                    instrument_freq = np.asarray(loaded['freq'], dtype=float)
            if instrument_times:
                day_times, day_data, day_freq = instrument_times, instrument_data, instrument_freq
                break
        if day_times:
            times_list.append(np.concatenate(day_times))
            data_list.append(np.concatenate(day_data))
            if day_freq is not None:
                freq_list.append(day_freq)
        day = day + 86400.0
    if not times_list:
        return None
    times = np.concatenate(times_list)
    data = np.concatenate(data_list)
    # Stable sort, then keep the LAST occurrence of each timestamp: files
    # are processed in version order, so the last occurrence is the
    # newest file version.
    order = np.argsort(times, kind='stable')
    times_s, data_s = times[order], data[order]
    _, idx_last = np.unique(times_s[::-1], return_index=True)
    idx_last = (len(times_s) - 1) - idx_last
    idx_last.sort()
    times_out, data_out = times_s[idx_last], data_s[idx_last]
    freq = freq_list[0] if freq_list else None
    return {'times': times_out, 'data': data_out, 'freq': freq}


# ---------------------------------------------------------------------------
# SPC loading (direct CDF load)
# ---------------------------------------------------------------------------

def _load_spc_file(path):
    """Load a single SPC L3i CDF via cdflib. Returns dict or None."""
    try:
        cdf = cdflib.CDF(path)
        zvars = cdf.cdf_info().zVariables
        if 'Epoch' not in zvars or 'np_fit' not in zvars:
            return None
        epoch = cdf.varget('Epoch')
        times = np.array(cdflib.cdfepoch.unixtime(epoch))
        dens = np.asarray(cdf.varget('np_fit'), dtype=float)
        vel = cdf.varget('vp_fit_RTN') if 'vp_fit_RTN' in zvars else None
        dens = np.where(np.abs(dens) > 1e29, np.nan, dens)
        if vel is not None:
            vel = np.where(np.abs(vel) > 1e29, np.nan, np.asarray(vel, dtype=float))
        return {'times': times, 'dens': dens, 'vel': vel}
    except Exception:
        return None


def _load_spc(t0_str, tf_str):
    """Load SPC L3i data for a date range from the local cache.

    Returns dict with times, dens (N,), vel (N, 3) or None.
    """
    base = os.path.join(get_local_data_dir(), 'sweap/spc/L3')
    if not os.path.isdir(base):
        _note_missing_cache('sweap/spc/L3')
        return None
    t0 = pys.time_float(t0_str)
    t1 = pys.time_float(tf_str)
    times_list, dens_list, vel_list = [], [], []
    # Iterate over the calendar days touched by [t0, t1): the local cache is
    # organized by day-token filenames under sweap/spc/L3/<YYYY>/<MM>/.
    day = pys.time_float(pys.time_string(t0)[:10])  # midnight of the first day
    while day < t1:
        day_str = pys.time_string(day)[:10]
        parts = day_str.split('-')
        day_dir = os.path.join(base, parts[0], parts[1])
        search_dir = day_dir if os.path.isdir(day_dir) else base
        day_token = '_%s%s%s_' % (parts[0], parts[1], parts[2])
        for f in sorted(glob.glob(os.path.join(search_dir, '*.cdf'))):
            if day_token not in os.path.basename(f):
                continue
            loaded = _load_spc_file(f)
            if loaded is None:
                continue
            mask = (loaded['times'] >= t0) & (loaded['times'] < t1)
            if not mask.any():
                continue
            times_list.append(loaded['times'][mask])
            dens_list.append(loaded['dens'][mask])
            if loaded['vel'] is not None:
                vel_list.append(loaded['vel'][mask])
            else:
                # Keep the time/density/velocity triplets aligned: fill missing
                # velocity with NaNs rather than dropping the samples.
                vel_list.append(np.full((mask.sum(), 3), np.nan))
        day = day + 86400.0
    if not times_list:
        return None
    times = np.concatenate(times_list)
    dens = np.concatenate(dens_list)
    vel = np.concatenate(vel_list)
    # Stable sort, then keep the LAST occurrence of each timestamp: files are
    # processed in version order, so the last occurrence is the newest file.
    order = np.argsort(times, kind='stable')
    times_s, dens_s, vel_s = times[order], dens[order], vel[order]
    _, idx_last = np.unique(times_s[::-1], return_index=True)
    idx_last = (len(times_s) - 1) - idx_last
    idx_last.sort()
    times_out, dens_out, vel_out = times_s[idx_last], dens_s[idx_last], vel_s[idx_last]
    return {'times': times_out, 'dens': dens_out, 'vel': vel_out}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def auto_plot(fd='2018-10-03', *, tf=None, fast=True, window_width=1200.0):
    """Plot 20-minute windows of PSP data for a range of days.

    Parameters
    ----------
    fd : str
        Start date (YYYY-MM-DD).
    tf : str, optional
        End date (YYYY-MM-DD), exclusive. Defaults to today.
    fast : bool
        Use the faster 4-per-cycle magnetic field data.
    window_width : float
        Window width in seconds (default 1200 = 20 minutes).
    """
    _load_zshrc_env()
    pr_utils = _import_psp_regions()
    cred = _credentials()
    fields_id = cred['fields_id'] or None
    fields_pass = cred['fields_pass'] or None
    sweap_id = cred['sweap_id'] or None
    sweap_pass = cred['sweap_pass'] or None

    if window_width <= 0:
        raise ValueError('window_width must be positive (got %s)' % (window_width,))

    first_day = fd
    current_day = tf or date.today().strftime('%Y-%m-%d')
    i_day = pys.time_float(first_day)
    loop_end = pys.time_float(current_day)

    while i_day < loop_end:
        t0 = pys.time_string(i_day)
        tf_str = pys.time_string(i_day + 86400.)

        # ---- Encounter detection (local, v42-consistent) ----
        # No day-level skip: build the windows and drop only those outside
        # any encounter (a day may straddle a boundary or a gap).
        print('Processing %s' % t0)

        # ---- Ephemeris (v42) ----
        try:
            eph_times, eph_arr = _load_ephemeris()
        except Exception as e:
            print('  Ephemeris load failed: %s' % _redact(e))
            eph_times, eph_arr = np.array([]), np.zeros((0, 3))

        # ---- FIELDS: magnetic field ----
        # Legacy behavior: the private mag_RTN product requires credentials;
        # the public mag_rtn product is used when they are absent.
        base_mag = 'mag_RTN' if fields_id else 'mag_rtn'
        mag_type = (base_mag + '_4_Sa_per_Cyc') if fast else base_mag
        # The tplot variable is always canonical (psp_fld_l2_mag_RTN[...])
        # regardless of the download datatype's casing.
        mag_name = 'psp_fld_l2_mag_RTN' + ('_4_Sa_per_Cyc' if fast else '')
        try:
            psp.fields(trange=[t0, tf_str], datatype=mag_type, level='l2',
                       last_version=True, no_update=True,
                       username=fields_id, password=fields_pass)
            mag_var = pys.get_data(mag_name)
        except Exception as e:
            print('  mag load failed: %s' % _redact(e))
            mag_var = None

        # ---- FIELDS: AC/DC specs (direct CDF load) ----
        try:
            acspec = _load_spec(t0, tf_str, 'dfb_ac_spec')
        except Exception as e:
            print('  AC spec load failed: %s' % _redact(e))
            acspec = None
        try:
            dcspec = _load_spec(t0, tf_str, 'dfb_dc_spec')
        except Exception as e:
            print('  DC spec load failed: %s' % _redact(e))
            dcspec = None

        # ---- SPC: density / velocity (direct CDF load) ----
        spc_data = None
        try:
            spc_data = _load_spc(t0, tf_str)
        except Exception as e:
            print('  SPC load failed: %s' % _redact(e))
        vel_spc = _spec_dict_to_namedtuple(
            {'times': spc_data['times'], 'data': spc_data['vel'], 'freq': None}) if spc_data else None

        # ---- SPAN-i: proton + alpha moments ----
        span_proton = None
        span_alpha = None
        try:
            span_proton = _load_span_moments(t0, tf_str, 'proton', sweap_id, sweap_pass, suffix='')
        except Exception as e:
            print('  proton SPAN load failed: %s' % _redact(e))
        try:
            span_alpha = _load_span_moments(t0, tf_str, 'alpha', sweap_id, sweap_pass, suffix='_a')
        except Exception as e:
            print('  alpha SPAN load failed: %s' % _redact(e))

        if mag_var is None:
            print('  WARNING: no magnetic-field data for %s; the mag panel will be empty' % t0)

        # ---- Build window list ----
        # Encounter and quiescent status are assigned per window so a day
        # straddling an encounter boundary gets the right data for each window.
        windows = []
        i_min = 0.0
        loop_limit = 86400.0 - window_width
        while i_min <= loop_limit + 1e-6:
            ti_doub = pys.time_double(t0) + i_min
            tf_doub = ti_doub + window_width
            enc_w = _encounter_for(pys.time_string(ti_doub), pr_utils)
            if enc_w is not None:
                intervals = _quiescent_intervals(enc_w, pr_utils)
                is_q = _is_quiescent(ti_doub, intervals)
                windows.append((ti_doub, tf_doub, enc_w, is_q))
            # Advance regardless of encounter status — dropping the window
            # must not stop the loop.
            i_min += window_width

        if not windows:
            print('No encounter windows for %s; skipping' % t0)
            i_day += 86400.
            continue

        # Sort: quiescent windows first
        windows.sort(key=lambda w: (not w[3], w[0]))

        # ---- Per-day data dict ----
        days_data = {
            'mag': mag_var,
            'acspec': _spec_dict_to_namedtuple(acspec),
            'dcspec': _spec_dict_to_namedtuple(dcspec),
            'acspec_freq': acspec['freq'] if acspec else None,
            'dcspec_freq': dcspec['freq'] if dcspec else None,
            'acspec_noise': _noise_floor(acspec['data']) if acspec else None,
            'dcspec_noise': _noise_floor(dcspec['data']) if dcspec else None,
            'vel_spc': vel_spc,
            'ephemeris': (eph_times, eph_arr),
            'span_proton': span_proton,
            'span_alpha': span_alpha,
            'beta': _compute_beta(span_proton),
            'window_width': window_width,
        }

        # ---- Plot each window ----
        # No mag-data skip: _plot_window renders the other panels even when
        # the mag data is missing or sparse (the mag panel shows a placeholder).
        for window in windows:
            ti_doub = window[0]
            try:
                _plot_window(window, days_data, pr_utils, fast=fast)
            except Exception as e:
                print('  window %s failed: %s' % (pys.time_string(ti_doub, fmt='%Y-%m-%d/%H:%M'), _redact(e)))

        # ---- Clean up tplot (only the variables this function created) ----
        try:
            names = [mag_name, 'psp_fld_l2_quality_flags']
            for suffix in ('', '_a'):
                for base in ('DENS', 'VEL_RTN_SUN', 'T_TENSOR_INST',
                             'MAGF_INST', 'TEMP', 'EFLUX_VS_ENERGY',
                             'EFLUX_VS_THETA', 'VEL_INST', 'VEL_SC',
                             'QUAT_SC_TO_RTN', 'VENUS_DIST', 'SC_VEL_RTN_SUN',
                             'EFLUX_VS_PHI', 'QUALITY_FLAG', 'MAGF_SC',
                             'SUN_DIST'):
                    names.append('psp_spi_' + base + suffix)
            pys.del_data(names)
        except Exception:
            pass

        i_day += 86400.


def _spec_dict_to_namedtuple(spec):
    """Convert a _load_spec dict to a get_data-like namedtuple."""
    if spec is None:
        return None

    class _Spec:
        __slots__ = ('times', 'data', 'freq')

        def __init__(self, spec):
            self.times = spec['times']
            self.data = spec['data']
            self.freq = spec['freq']

        def __getitem__(self, idx):
            return [self.times, self.data, self.freq][idx]

        def __len__(self):
            return 3

    return _Spec(spec)


def spec_plot(t0='2018-10-03', tf='2018-10-04'):
    """Legacy AC spec plot (kept for backwards compatibility).

    Note: this no longer reproduces the legacy figure exactly — the fce/fpp
    overlays were dropped in the rewrite, only the AC spectrum is plotted
    (no DC panel), and the mag panel x-axis is a sample index rather than
    UTC time. It is kept so existing callers do not break.
    """
    _load_zshrc_env()
    cred = _credentials()
    try:
        psp.fields(trange=[t0, tf], datatype='mag_RTN_4_Sa_per_Cyc', level='l2',
                   last_version=True, no_update=True,
                   username=cred['fields_id'], password=cred['fields_pass'])
        mag_data = pys.get_data('psp_fld_l2_mag_RTN_4_Sa_per_Cyc')
        mag_data_arr = mag_data[1] if mag_data is not None else None
    except Exception as e:
        print('  (spec_plot mag load failed: %s)' % _redact(e))
        mag_data_arr = None

    acspec = _load_spec(t0, tf, 'dfb_ac_spec')

    fig = plt.figure(figsize=(25, 13))
    axs1 = fig.add_subplot(211)
    if acspec is not None:
        _plot_spec_panel(axs1, acspec['times'], acspec['data'], acspec['freq'], 'V12 AC Spectrum (Hz)')
    axs1.set_title('AC Spectrum', fontsize=28)
    axs1.set_yscale('log')

    axs2 = fig.add_subplot(212)
    if mag_data_arr is None:
        axs2.text(0.5, 0.5, 'No magnetic-field data', ha='center', va='center',
                  transform=axs2.transAxes)
        plt.show()
        return
    axs2.plot(mag_data_arr[:, 0], linewidth=2, label='Br')
    axs2.plot(mag_data_arr[:, 1], linewidth=2, label='Bt')
    axs2.plot(mag_data_arr[:, 2], linewidth=2, label='Bn')
    Bmag = np.sqrt(mag_data_arr[:, 0]**2 + mag_data_arr[:, 1]**2 + mag_data_arr[:, 2]**2)
    axs2.plot(Bmag, linewidth=2, label='|B|', color='black')
    axs2.tick_params(which='major', width=3, length=9)
    axs2.tick_params(which='minor', width=2, length=6)
    axs2.tick_params(axis='both', labelsize=20)
    axs2.legend(loc='upper left', fontsize=20)
    axs2.set_xlabel('Time (UTC)', fontsize=26)
    axs2.set_ylabel('Magnetic Field Vector B (nT)', fontsize=22)
    axs2.grid(True)
    plt.subplots_adjust(hspace=0.3)
    plt.show()
