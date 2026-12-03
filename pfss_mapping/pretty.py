#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pretty PFSS models for each PSP encounter.

One figure per encounter: a 3D globe textured with the STEREO-SSC AIA 193 A
Carrington synoptic map (for the rotation containing perihelion) with the PFSS
(source surface 2.5 R_sun) field lines drawn on top.

Line conventions (these follow the PFSS topology, not the footpoint pickles):
  * OPEN field lines reach the source surface and carry a polarity:
    red = outward (+), blue = inward (-)
  * CLOSED field lines have no polarity and are drawn white
The global structure is traced from a seed grid on the perihelion-day PFSS
solve. The PSP-connected footpoints (one per calendar day, from the existing
footpoint pickles) are traced from each day's own solve and drawn thicker with
a marker at the footpoint.

Outputs: an interactive plotly HTML plus static PNGs (north pole, south pole
and three equatorial sides of the Sun).

Geometry convention: right-handed, +z = solar north, Carrington longitude
increases from +x toward +y (counter-clockwise seen from the north pole).
"""
import gzip
import importlib
import os
import shutil
import urllib.request

import numpy as np
import pyspedas as pys

from . import config, encounters, footpoints as fp_mod, magnetogram as mg

RS_M = 6.957e8               # solar radius in metres (sunpy/pfss value)
PRETTY_RSS = config.PFSS_RSS   # PFSS source-surface radius (R_sun)

SEED_STEP_DEG = 3.0          # seed spacing (equal-area) of the global grid
MAX_OPEN_LINES = 350         # cap on drawn open lines (random subsample)
MAX_CLOSED_LINES = 200       # cap on drawn closed (white) lines
LINE_POINTS = 72             # points per resampled line
SURFACE_TOL = 0.06           # R_sun: how close to r=1 / r=rss counts as 'on' the surface

SYN_URL = ('https://stereo-ssc.nascom.nasa.gov/data/ins_data/secchi/carrmaps/'
           'aia/cm/fits/cmAIA193cr%04dC0.fts.gz')
SYN_RES = 0.125              # degrees per pixel of the SSC synoptic maps

OPEN_POS = ('rgba(255,90,90,0.28)', '#ff3b3b')      # outward  (glow, core)
OPEN_NEG = ('rgba(90,160,255,0.28)', '#3b82ff')     # inward   (glow, core)
CLOSED = ('rgba(255,255,255,0.18)', '#ffffff')


# ---------------------------------------------------------------------------
# Footpoints / encounter timing
# ---------------------------------------------------------------------------

def _encounter_dates(enc):
    """(t0, t1) unix floats for the encounter's date range."""
    t0, t1 = encounters.enc_window(enc)
    return t0, t1


def load_encounter_footpoints(enc):
    """Footpoint arrays for an encounter, restricted to the encounter's dates.

    Some footpoint files span several encounters; rows outside this
    encounter's date range are dropped so perihelion and the per-day lines
    belong to this encounter.
    """
    fps = fp_mod.read_footpoints(enc)
    if fps is None:
        return None
    t0, t1 = _encounter_dates(enc)
    times = np.asarray(fps['times'], dtype=float)
    keep = (times >= t0) & (times <= t1)
    if not keep.any():
        return None
    out = {}
    for k, v in fps.items():
        v = np.asarray(v)
        out[k] = v[keep] if (v.ndim == 1 and v.shape[0] == times.shape[0]) else v
    return out


def _day_key(t):
    return str(pys.time_string(float(t)))[:10]


def perihelion_index(fps):
    """Index of the closest PSP approach (min PSP_Rs) in the footpoint rows."""
    if 'PSP_Rs' in fps:
        rs = np.asarray(fps['PSP_Rs'], dtype=float)
        if np.isfinite(rs).any():
            return int(np.nanargmin(rs))
    return len(fps['times']) // 2


# ---------------------------------------------------------------------------
# AIA 193 A synoptic texture (STEREO SSC Carrington maps)
# ---------------------------------------------------------------------------

def carrington_rotation(t):
    from sunpy.coordinates.sun import carrington_rotation_number
    return int(np.floor(float(carrington_rotation_number(pys.time_string(float(t))))))


def synoptic_path(cr):
    """Local path of the SSC AIA 193 synoptic map for a rotation (downloads once)."""
    cache = config.data_dir('sunpy', 'AIA_synoptic', '193')
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, 'cmAIA193cr%04dC0.fts.gz' % cr)
    if os.path.isfile(path) and os.path.getsize(path) > 1e6:
        return path
    url = SYN_URL % cr
    tmp = path + '.part'
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, 'wb') as f:
            shutil.copyfileobj(resp, f)
        gzip.open(tmp).read(10)          # sanity: valid gzip
        os.replace(tmp, path)
    except Exception as e:
        if os.path.isfile(tmp):
            os.remove(tmp)
        raise RuntimeError('Could not fetch AIA 193 synoptic map for CR %d (%s): %s'
                           % (cr, url, e))
    return path


def load_synoptic(cr):
    """Cleaned AIA 193 synoptic map for a rotation, scaled to [0, 1].

    Array shape (1440, 2880): row 0 = south pole, column j = Carrington
    longitude (j + 0.5) * 0.125 deg (orientation verified against a
    Carrington reprojection of a full-disk AIA image).
    """
    from astropy.io import fits
    data = np.asarray(fits.getdata(synoptic_path(cr)), dtype=float)
    good = np.isfinite(data) & (data > 0)
    good &= data > 0.1 * np.median(data[good])        # partial-coverage slivers
    logd = np.where(good, np.log10(np.where(good, data, 1.0)), np.nan)

    # Drop whole columns that are much darker than their neighbours: the SSC
    # maps have thin dropout strips (bad central-meridian strips) and the edges
    # of coverage gaps are partially exposed.
    band = slice(int(0.25 * logd.shape[0]), int(0.75 * logd.shape[0]))   # |lat| < 45
    with np.errstate(all='ignore'):
        col_med = np.nanmedian(logd[band], axis=0)
    pad = 120
    ext = np.concatenate([col_med[-pad:], col_med, col_med[:pad]])
    run = np.array([np.nanmedian(ext[i:i + 2 * pad + 1]) for i in range(col_med.size)])
    bad_col = ~np.isfinite(col_med) | (col_med < run - 0.12)       # >~25% darker
    bad_col = np.convolve(bad_col.astype(float), np.ones(5), mode='same') > 0
    logd[:, bad_col] = np.nan

    # Fill gaps by interpolating along longitude within each row (periodic),
    # which continues the structure on either side instead of blurring it.
    ncol = logd.shape[1]
    xs = np.arange(ncol)
    filled = logd.copy()
    for i in range(logd.shape[0]):
        ok = np.isfinite(logd[i])
        if ok.sum() >= 2 and not ok.all():
            filled[i] = np.interp(xs, xs[ok], logd[i, ok], period=ncol)
    # Rows with no data at all (extreme polar rows): copy the nearest filled row.
    row_ok = np.isfinite(filled).all(axis=1)
    if not row_ok.all():
        idx = np.where(row_ok)[0]
        for i in np.where(~row_ok)[0]:
            filled[i] = filled[idx[np.argmin(np.abs(idx - i))]]
    # Soften the interpolated pixels (only) vertically so the bridge across a
    # coverage gap reads as a smooth continuation rather than row streaks.
    from scipy.ndimage import gaussian_filter
    was_missing = ~np.isfinite(logd)
    smooth = gaussian_filter(filled, sigma=(12, 3), mode=('nearest', 'wrap'))
    filled = np.where(was_missing, smooth, filled)
    lo, hi = np.percentile(filled, [2.0, 99.7])
    return np.clip((filled - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def texture_on_grid(tex, lon_grid, lat_grid, res_deg):
    """Sample the synoptic texture at mesh vertices (block-mean, then bilinear)."""
    from scipy.ndimage import map_coordinates
    f = max(int(round(res_deg / SYN_RES)), 1)
    r, c = tex.shape
    coarse = tex[:r // f * f, :c // f * f].reshape(r // f, f, c // f, f).mean(axis=(1, 3))
    step = SYN_RES * f
    row = (lat_grid + 90.0) / step - 0.5
    col = (lon_grid % 360.0) / step - 0.5
    # longitude wraps; latitude clamps at the poles
    padded = np.concatenate([coarse[:, -2:], coarse, coarse[:, :2]], axis=1)
    out = map_coordinates(padded, [np.clip(row, 0, coarse.shape[0] - 1), col + 2],
                          order=1, mode='nearest')
    return out


def _texture_cmap():
    import matplotlib
    import sunpy.visualization.colormaps  # noqa: F401  (registers sdoaia193)
    return matplotlib.colormaps['sdoaia193']


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _sphere_point(lon_deg, lat_deg, r=1.0):
    """(x, y, z) for a Carrington point: right-handed, +z north, lon x->y."""
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    return (r * np.cos(lat) * np.cos(lon),
            r * np.cos(lat) * np.sin(lon),
            r * np.sin(lat))


def _grid_sphere(res_deg):
    """Vertex mesh of the unit sphere (lon 0..360 inclusive, lat -90..90)."""
    lats = np.arange(-90.0, 90.0 + 1e-9, res_deg)
    lons = np.arange(0.0, 360.0 + 1e-9, res_deg)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing='ij')
    x, y, z = _sphere_point(lon_grid, lat_grid)
    return x, y, z, lon_grid, lat_grid


def _cam_dir(azim_deg, elev_deg):
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def _visible_runs(xyz, cam):
    """Split a line into runs that are not hidden behind the solar disk.

    A point is hidden when it is on the far side of the Sun (depth < 0) and
    projects inside the disk (perpendicular distance < 1 R_sun).
    """
    depth = xyz @ cam
    perp = np.linalg.norm(xyz - np.outer(depth, cam), axis=1)
    vis = (depth > 0) | (perp > 1.0)
    runs, cur = [], []
    for i, v in enumerate(vis):
        if v:
            cur.append(i)
        else:
            if len(cur) >= 2:
                runs.append(xyz[cur])
            cur = []
    if len(cur) >= 2:
        runs.append(xyz[cur])
    return runs


# ---------------------------------------------------------------------------
# Field lines
# ---------------------------------------------------------------------------

def _trace(pfss_out, lons, lats):
    """Trace from photospheric footpoints; [] on failure (streamtracer panics)."""
    try:
        return list(mg.trace_from_surface(pfss_out, lons, lats))
    except BaseException as e:           # pyo3 PanicException is a BaseException
        if isinstance(e, KeyboardInterrupt):
            raise
        print('  (tracing failed: %s)' % config.redact(e))
        return []


def _line_record(fl, rss):
    """Resampled xyz + topology for a FieldLine.

    Topology is decided from where the line ends, not from FieldLine.is_open
    (which only tests |r_start - r_end| > 0.1 and so mislabels traces that
    stalled mid-corona as open):
      open   : one end on the photosphere, the other on the source surface
      closed : both ends on the photosphere
    Anything else is a truncated trace -> returns 'truncated' (to be dropped).
    Returns None for degenerate lines.
    """
    c = fl.coords
    if len(c) < 2:
        return None
    r = c.radius.to_value('m') / RS_M
    ends = (r[0], r[-1])
    lo, hi = min(ends), max(ends)
    if lo - 1.0 < SURFACE_TOL and hi > rss - SURFACE_TOL:
        is_open = True
    elif hi - 1.0 < SURFACE_TOL:
        is_open = False
    else:
        return 'truncated'
    xyz = np.column_stack(_sphere_point(c.lon.to_value('deg'), c.lat.to_value('deg'), r))
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    if arc[-1] < 1e-6:
        return None
    tgt = np.linspace(0.0, arc[-1], LINE_POINTS)
    xyz = np.column_stack([np.interp(tgt, arc, xyz[:, i]) for i in range(3)])
    # Polarity = sign(Br) on the solar surface (library value; open lines only).
    # Take it before re-orienting: the library derives it from the trace order.
    pol = int(np.sign(fl.polarity)) if is_open else 0
    # Orient photosphere-first so index 0 is the footpoint (the tracer may
    # return either end first).
    if np.linalg.norm(xyz[0]) > np.linalg.norm(xyz[-1]):
        xyz = xyz[::-1].copy()
    return {'xyz': xyz, 'open': is_open, 'pol': pol}


def global_lines(pfss_out, rss, seed=0):
    """Open and closed lines traced from a lat/lon seed grid (random subsample).

    Returns (open, closed, n_truncated).
    """
    # Equal-area seeds: fewer longitudes at high latitude so the poles are not
    # over-sampled (a plain lat/lon grid piles hundreds of lines at each pole).
    lat_l, lon_l = [], []
    for lat in np.arange(-87.0, 87.1, SEED_STEP_DEG):
        n = max(int(round(360.0 * np.cos(np.radians(lat)) / SEED_STEP_DEG)), 1)
        lon_l.extend(np.linspace(0.0, 360.0, n, endpoint=False) + 0.37 * SEED_STEP_DEG)
        lat_l.extend([lat] * n)
    recs = [_line_record(fl, rss) for fl in _trace(pfss_out, np.array(lon_l) % 360.0, lat_l)]
    n_trunc = sum(1 for r in recs if isinstance(r, str))
    recs = [r for r in recs if isinstance(r, dict)]
    opn = [r for r in recs if r['open']]
    cls = [r for r in recs if not r['open']]
    rng = np.random.default_rng(seed)
    if len(opn) > MAX_OPEN_LINES:
        opn = [opn[i] for i in sorted(rng.choice(len(opn), MAX_OPEN_LINES, replace=False))]
    if len(cls) > MAX_CLOSED_LINES:
        cls = [cls[i] for i in sorted(rng.choice(len(cls), MAX_CLOSED_LINES, replace=False))]
    return opn, cls, n_trunc


def psp_lines(fps, rss, max_lines=None):
    """One PSP-connected footpoint per calendar day, each from its own day's solve."""
    times = np.asarray(fps['times'], dtype=float)
    first = {}
    for i, t in enumerate(times):
        first.setdefault(_day_key(t), i)
    days = sorted(first)[:max_lines]
    out = []
    for day in days:
        i = first[day]
        frame = mg.find_frame(times[i], tolerance_days=1.5, download=False)
        if frame is None or frame[3] == 'persistence':
            print('  (no HMI synoptic for %s; skipping)' % day)
            continue
        pfss_out = mg.solve_pfss(frame[0], rss=rss)
        lon, lat = float(fps['solar_lon'][i]), float(fps['solar_lat'][i])
        fls = _trace(pfss_out, [lon], [lat])
        rec = _line_record(fls[0], rss) if fls else None
        if not isinstance(rec, dict):
            print('  (PSP line for %s dropped: %s)' % (day, rec or 'degenerate'))
            continue
        rec.update({'day': day, 'lon': lon, 'lat': lat})
        out.append(rec)
    return out


def _colors(rec):
    if not rec['open']:
        return CLOSED
    return OPEN_POS if rec['pol'] > 0 else OPEN_NEG


# ---------------------------------------------------------------------------
# Textures: continuous (AIA 193 synoptic) or categorical (SUVI thematic mosaic)
# ---------------------------------------------------------------------------

def aia_texture(cr):
    return {'kind': 'continuous', 'data': load_synoptic(cr), 'res': SYN_RES,
            'label': 'AIA 193 \u00c5 synoptic CR %d' % cr, 'prefix': '', 'name': 'AIA 193'}


def suvi_texture(cr):
    ss = importlib.import_module('pfss_mapping.suvi')
    m = ss.thematic_mosaic(cr)
    return {'kind': 'categorical', 'data': m['index'], 'res': m['res'], 'palette': ss.PALETTE,
            'label': 'SUVI thematic map (%s) CR %d' % (m['sats'], cr), 'prefix': 'suvi_',
            'name': 'SUVI thematic', 'coverage': m['coverage']}


TEXTURE_BUILDERS = {'aia': aia_texture, 'suvi': suvi_texture}


def _palette_rgb(tex):
    import matplotlib.colors as mcolors
    return np.array([mcolors.to_rgb(c) for _, c in tex['palette']])


def class_at(tex, lon, lat):
    """Nearest palette index of a categorical texture at (lon, lat) in degrees."""
    arr, res = tex['data'], tex['res']
    j = np.clip(np.floor((np.asarray(lon, dtype=float) % 360.0) / res).astype(int), 0, arr.shape[1] - 1)
    i = np.clip(np.floor((np.asarray(lat, dtype=float) + 90.0) / res).astype(int), 0, arr.shape[0] - 1)
    return arr[i, j]


def texture_rgba(tex, lon_g, lat_g, mesh_res):
    """RGBA colours of the texture at mesh vertices (for matplotlib)."""
    if tex['kind'] == 'continuous':
        return _texture_cmap()(texture_on_grid(tex['data'], lon_g, lat_g, mesh_res))
    idx = class_at(tex, lon_g, lat_g)
    rgba = np.ones(idx.shape + (4,))
    rgba[..., :3] = _palette_rgb(tex)[idx]
    return rgba


def legend_entries(tex, min_fraction=0.0005):
    """(name, colour) of the classes actually present in a categorical texture."""
    if tex['kind'] != 'categorical':
        return []
    counts = np.bincount(tex['data'].ravel(), minlength=len(tex['palette']))
    frac = counts / counts.sum()
    return [(n, c) for (n, c), f in zip(tex['palette'], frac) if f >= min_fraction]


def nearest_structure_deg(tex, lon, lat, class_name, stride=2):
    """Great-circle distance (deg) from (lon, lat) to the nearest pixel of a class.

    Returns NaN when the class is absent from the (categorical) texture.
    """
    names = [n for n, _ in tex['palette']]
    k = names.index(class_name)
    ii, jj = np.nonzero(tex['data'][::stride, ::stride] == k)
    if ii.size == 0:
        return np.nan
    plat = np.radians(-90.0 + (ii * stride + 0.5) * tex['res'])
    plon = np.radians((jj * stride + 0.5) * tex['res'])
    la, lo = np.radians(lat), np.radians(lon)
    c = np.sin(la) * np.sin(plat) + np.cos(la) * np.cos(plat) * np.cos(lo - plon)
    return float(np.degrees(np.arccos(np.clip(c.max(), -1.0, 1.0))))


STRUCTURES = ('Coronal hole', 'Bright region')


# ---------------------------------------------------------------------------
# Interactive plotly figure
# ---------------------------------------------------------------------------

def _concat(recs):
    """One NaN-separated polyline for many lines (a single plotly trace)."""
    if not recs:
        return [np.nan], [np.nan], [np.nan]
    parts = []
    for r in recs:
        parts.append(r['xyz'])
        parts.append(np.full((1, 3), np.nan))
    a = np.vstack(parts)
    return a[:, 0], a[:, 1], a[:, 2]


def _focus(model):
    """(lon, lat) the camera looks at: the PSP footpoints, else model['focus']."""
    pts = [(r['lon'], r['lat']) for r in model['psp']] or list(model.get('focus') or [])
    if not pts:
        return 0.0, 0.0
    lon = np.degrees(np.arctan2(np.mean(np.sin(np.radians([p[0] for p in pts]))),
                                np.mean(np.cos(np.radians([p[0] for p in pts])))))
    return float(lon), float(np.mean([p[1] for p in pts]))


def _track_xyz(tr, radius=1.006):
    """Surface polyline (N, 3) of a predicted-footpoint track."""
    return np.column_stack(_sphere_point(np.asarray(tr['lon']), np.asarray(tr['lat']), radius))


def _topology_text(r):
    return 'closed' if not r['open'] else ('open, outward (+)' if r['pol'] > 0 else 'open, inward (\u2212)')


def _subtitle(enc, model, tex):
    t0, t1 = _encounter_dates(enc)
    return '%s \u2192 %s  \u00b7  PFSS source surface %.1f R\u2609  \u00b7  %s' % (
        pys.time_string(t0)[:10], pys.time_string(t1)[:10], model['rss'], tex['label'])


def render_html(enc, model, tex_key='aia', out_html=None, title=None, subtitle=None):
    import plotly.graph_objects as go
    tex = model['textures'][tex_key]

    categorical = tex['kind'] == 'categorical'
    res = 0.5 if categorical else 1.0
    x, y, z, lon_g, lat_g = _grid_sphere(res)
    if categorical:
        n = len(tex['palette'])
        surfacecolor = class_at(tex, lon_g, lat_g).astype(np.float32)
        colorscale = []
        for i, (_, c) in enumerate(tex['palette']):          # stepped (discrete) scale
            colorscale += [[i / n, c], [(i + 1) / n, c]]
        cmin, cmax = -0.5, n - 0.5
        x, y, z = x.astype(np.float32), y.astype(np.float32), z.astype(np.float32)
    else:
        cmap = _texture_cmap()
        surfacecolor = texture_on_grid(tex['data'], lon_g, lat_g, res)
        colorscale = [[v, '#%02x%02x%02x' % tuple(int(255 * c) for c in cmap(v)[:3])]
                      for v in np.linspace(0, 1, 32)]
        cmin, cmax = 0, 1

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=x, y=y, z=z, surfacecolor=surfacecolor, colorscale=colorscale, cmin=cmin, cmax=cmax,
        showscale=False, hoverinfo='skip',
        lighting=dict(ambient=0.8, diffuse=0.4, specular=0.03, roughness=0.9), name=tex['name']))

    # Texture legend (categorical maps): one swatch per class present
    for i, (name, color) in enumerate(legend_entries(tex)):
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode='markers', name=name, legendgroup='tex',
            legendgrouptitle=dict(text=tex['name'] + ' classes') if i == 0 else None,
            marker=dict(size=9, color=color, symbol='square', line=dict(color='#e8e8e8', width=1)),
            showlegend=True))

    def add(recs, colors, glow_w, core_w, name, group):
        gx, gy, gz = _concat(recs)
        fig.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode='lines', hoverinfo='skip',
                                   line=dict(color=colors[0], width=glow_w),
                                   showlegend=False, legendgroup=group))
        fig.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode='lines', hoverinfo='skip',
                                   line=dict(color=colors[1], width=core_w),
                                   name=name, showlegend=bool(recs), legendgroup=group,
                                   legendgrouptitle=dict(text='Field lines') if group == 'c' else None))

    opn = model['open']
    add(model['closed'], CLOSED, 3, 1.0, 'Closed (no polarity)', 'c')
    add([r for r in opn if r['pol'] > 0], OPEN_POS, 7, 2.0, 'Open, outward (+)', 'op')
    add([r for r in opn if r['pol'] < 0], OPEN_NEG, 7, 2.0, 'Open, inward (\u2212)', 'on')

    psp = model['psp']
    add([r for r in psp if r['open'] and r['pol'] > 0], OPEN_POS, 11, 4.0, 'PSP-connected, open (+)', 'pp')
    add([r for r in psp if r['open'] and r['pol'] < 0], OPEN_NEG, 11, 4.0, 'PSP-connected, open (\u2212)', 'pn')
    add([r for r in psp if not r['open']], CLOSED, 9, 3.0, 'PSP-connected, closed', 'pc')
    if psp:
        hover = []
        for r in psp:
            txt = '%s \u00b7 %s' % (r['day'], _topology_text(r))
            if categorical:
                txt += ' \u00b7 footpoint on: %s' % tex['palette'][int(class_at(tex, r['lon'], r['lat']))][0]
                for st in STRUCTURES:
                    d = nearest_structure_deg(tex, r['lon'], r['lat'], st)
                    if np.isfinite(d):
                        txt += ' \u00b7 %.1f\u00b0 to nearest %s' % (d, st.lower())
            hover.append(txt)
        fig.add_trace(go.Scatter3d(
            x=[r['xyz'][0, 0] for r in psp], y=[r['xyz'][0, 1] for r in psp],
            z=[r['xyz'][0, 2] for r in psp], mode='markers', hovertext=hover, hoverinfo='text',
            name='PSP footpoints (daily)',
            marker=dict(size=4, color='#ffffff', line=dict(color='#05070d', width=1))))

    # Predicted spacecraft connections (mapping module): field lines + footpoint tracks
    for con in model.get('connections', []):
        gx, gy, gz = _concat(con['lines'])
        fig.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode='lines', hoverinfo='skip',
                                   line=dict(color=con['color'], width=4), name=con['name'],
                                   legendgroup='sc', showlegend=bool(con['lines']),
                                   legendgrouptitle=dict(text='Predicted connection')))
    for tr in model.get('tracks', []):
        xyz = _track_xyz(tr)
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode='lines+markers', hovertext=tr['hover'],
            hoverinfo='text', name=tr['name'], legendgroup='tracks',
            legendgrouptitle=dict(text='Predicted footpoints'),
            line=dict(color=tr['color'], width=5),
            marker=dict(size=3.5, color=tr['color'], line=dict(color='#05070d', width=0.5))))
        fig.add_trace(go.Scatter3d(
            x=xyz[:1, 0], y=xyz[:1, 1], z=xyz[:1, 2], mode='markers', hoverinfo='skip',
            legendgroup='tracks', showlegend=False,
            marker=dict(size=7, color=tr['color'], symbol='diamond', line=dict(color='#ffffff', width=1.5))))

    ml, mb = _focus(model)
    ex, ey, ez = _sphere_point(ml, mb + 8.0, 1.0)

    lim = model['rss'] + 0.1
    ax = dict(visible=False, showbackground=False, range=[-lim, lim])
    fig.update_layout(
        title=dict(text='<b>%s</b><br><span style="font-size:13px;color:#c8c8c8">%s</span>' % (
                       title or 'Encounter %d \u2014 PFSS Model' % enc,
                       subtitle or _subtitle(enc, model, tex)),
                   x=0.5, xanchor='center', font=dict(color='#f2f2f2', size=22)),
        paper_bgcolor='#05070d', font=dict(color='#e8e8e8'),
        margin=dict(l=0, r=0, t=90, b=0),
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode='cube', bgcolor='#05070d',
                   camera=dict(eye=dict(x=ex * 1.15, y=ey * 1.15, z=ez * 1.15),
                               up=dict(x=0, y=0, z=1))),
        legend=dict(font=dict(color='#e8e8e8', size=12), bgcolor='rgba(5,7,13,0.55)',
                    bordercolor='#3a3f4b', borderwidth=1, groupclick='toggleitem'))
    if out_html is not None:
        fig.write_html(out_html, include_plotlyjs='cdn')
    return fig


# ---------------------------------------------------------------------------
# Static PNGs
# ---------------------------------------------------------------------------

def save_pngs(enc, model, out_dir, tex_key='aia', title=None, subtitle=None, stem=None):
    """Static views: north pole, south pole, and three equatorial sides."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    tex = model['textures'][tex_key]
    res = 0.5
    x, y, z, lon_g, lat_g = _grid_sphere(res)
    rgba_base = texture_rgba(tex, lon_g, lat_g, res)
    nrm = np.stack([x, y, z], axis=-1)

    psp = model['psp']
    ml, _ = _focus(model)
    views = [('north_pole', ml, 90.0), ('south_pole', ml, -90.0),
             ('side_1', ml, 12.0), ('side_2', ml + 120.0, 12.0), ('side_3', ml + 240.0, 12.0)]

    sub = subtitle or _subtitle(enc, model, tex)
    legend = legend_entries(tex)
    stem = stem or 'Enc_%d' % enc
    lim = model['rss'] + 0.1
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for name, azim, elev in views:
        cam = _cam_dir(azim, elev)
        fig = plt.figure(figsize=(10, 10.4), facecolor='#05070d')
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.92], projection='3d', facecolor='#05070d')
        ax.set_axis_off()
        ax.set_proj_type('ortho')
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1), zoom=1.75)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)

        # Globe with limb darkening so it reads as a sphere
        shade = 0.30 + 0.70 * np.clip(nrm @ cam, 0, 1) ** 0.6
        rgba = rgba_base.copy()
        rgba[..., :3] *= shade[..., None]
        ax.plot_surface(x, y, z, facecolors=rgba, rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)

        def draw(recs, colors, glow_w, core_w):
            runs = [run for r in recs for run in _visible_runs(r['xyz'], cam)]
            if not runs:
                return
            ax.add_collection3d(Line3DCollection(runs, colors=colors[0], linewidths=glow_w), autolim=False)
            ax.add_collection3d(Line3DCollection(runs, colors=colors[1], linewidths=core_w), autolim=False)

        # matplotlib wants hex/rgba, not css rgba() strings
        g = {'c': ((1, 1, 1, 0.18), '#ffffff'),
             'p': ((1.0, 0.35, 0.35, 0.30), '#ff3b3b'),
             'n': ((0.35, 0.63, 1.0, 0.30), '#3b82ff')}
        draw(model['closed'], g['c'], 3, 0.9)
        draw([r for r in model['open'] if r['pol'] > 0], g['p'], 5, 1.4)
        draw([r for r in model['open'] if r['pol'] < 0], g['n'], 5, 1.4)
        draw([r for r in psp if not r['open']], g['c'], 8, 3.0)
        draw([r for r in psp if r['open'] and r['pol'] > 0], g['p'], 9, 3.4)
        draw([r for r in psp if r['open'] and r['pol'] < 0], g['n'], 9, 3.4)
        # Predicted spacecraft connections (mapping module)
        for con in model.get('connections', []):
            runs = [run for ln in con['lines'] for run in _visible_runs(ln['xyz'], cam)]
            if runs:
                ax.add_collection3d(Line3DCollection(runs, colors=con['color'], linewidths=2.2,
                                                     alpha=0.9), autolim=False)
        for tr in model.get('tracks', []):
            xyz = _track_xyz(tr)
            for run in _visible_runs(xyz, cam):
                ax.plot(run[:, 0], run[:, 1], run[:, 2], color='#05070d', linewidth=5.5)
                ax.plot(run[:, 0], run[:, 1], run[:, 2], color=tr['color'], linewidth=3.0)
            vis = (xyz @ cam) > 0
            if vis.any():
                ax.scatter(xyz[vis, 0], xyz[vis, 1], xyz[vis, 2], s=16, c=tr['color'],
                           edgecolors='#05070d', linewidths=0.5, depthshade=False)
            if vis[0]:
                ax.scatter(xyz[:1, 0], xyz[:1, 1], xyz[:1, 2], s=70, c=tr['color'], marker='D',
                           edgecolors='#ffffff', linewidths=1.2, depthshade=False)
        for r in psp:                                  # footpoint markers (front side only)
            p = r['xyz'][0]
            if p @ cam > 0:
                ax.scatter([p[0]], [p[1]], [p[2]], s=22, c='#ffffff',
                           edgecolors='#05070d', linewidths=0.6, depthshade=False)

        fig.text(0.5, 0.965, title or 'Encounter %d \u2014 PFSS Model' % enc, ha='center',
                 fontsize=22, fontweight='bold', color='#f2f2f2')
        fig.text(0.5, 0.935, sub, ha='center', fontsize=11.5, color='#c8c8c8')
        fig.text(0.015, 0.012,
                 'red = open, outward (+)    blue = open, inward (\u2212)    white = closed',
                 fontsize=10, color='#9aa3b2',
                 bbox=dict(facecolor='#05070d', edgecolor='none', alpha=0.85, pad=4))
        tr_handles = [Line2D([0], [0], color=t['color'], lw=3, marker='D', ms=6, label=t['name'])
                      for t in model.get('tracks', [])]
        if tr_handles:
            leg2 = fig.legend(handles=tr_handles, loc='lower left', bbox_to_anchor=(0.01, 0.055),
                              fontsize=10, title='Predicted footpoints (\u25c6 = start)', title_fontsize=10.5,
                              facecolor='#05070d', edgecolor='#3a3f4b', framealpha=0.92)
            leg2.get_title().set_color('#e8e8e8')
            for t in leg2.get_texts():
                t.set_color('#e8e8e8')
        if legend:
            leg = fig.legend(handles=[Patch(facecolor=c, edgecolor='#e8e8e8', linewidth=0.6, label=n)
                                      for n, c in legend],
                             loc='lower right', bbox_to_anchor=(0.99, 0.035), fontsize=10,
                             title=tex['name'] + ' classes', title_fontsize=10.5,
                             facecolor='#05070d', edgecolor='#3a3f4b', framealpha=0.92)
            leg.get_title().set_color('#e8e8e8')
            for t in leg.get_texts():
                t.set_color('#e8e8e8')
        out_path = os.path.join(out_dir, '%s_%s%s.png' % (stem, tex['prefix'], name))
        fig.savefig(out_path, dpi=170, facecolor='#05070d')
        plt.close(fig)
        saved.append(out_path)
    return saved


def save_footpoint_table(enc, model, out_dir, tex_key='suvi'):
    """CSV of each PSP-connected footpoint: topology, the class under it, and the
    angular distance to the nearest coronal hole / bright region."""
    import csv
    tex = model['textures'][tex_key]
    path = os.path.join(out_dir, 'Enc_%d_%sfootpoints.csv' % (enc, tex['prefix']))
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['day', 'carrington_lon_deg', 'carrington_lat_deg', 'topology', 'polarity',
                    tex['name'] + '_class'] + ['deg_to_nearest_' + s.lower().replace(' ', '_')
                                               for s in STRUCTURES])
        for r in model['psp']:
            cls = tex['palette'][int(class_at(tex, r['lon'], r['lat']))][0]
            dists = ['%.1f' % d if np.isfinite(d) else ''
                     for d in (nearest_structure_deg(tex, r['lon'], r['lat'], st) for st in STRUCTURES)]
            w.writerow([r['day'], '%.2f' % r['lon'], '%.2f' % r['lat'],
                        'open' if r['open'] else 'closed', r['pol'], cls] + dists)
    return path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_model(enc, rss=PRETTY_RSS, max_psp_lines=None, textures=('aia',), verbose=True):
    """Assemble everything needed to render an encounter."""
    fps = load_encounter_footpoints(enc)
    if fps is None:
        raise RuntimeError('No footpoint data for encounter %d' % enc)
    ip = perihelion_index(fps)
    t_peri = float(fps['times'][ip])
    cr = carrington_rotation(t_peri)
    if verbose:
        print('Encounter %d: %d footpoints, perihelion %s (CR %d)'
              % (enc, len(fps['times']), pys.time_string(t_peri)[:16], cr))

    tex_built, tex_errors = {}, {}
    for key in textures:
        try:
            tex_built[key] = TEXTURE_BUILDERS[key](cr)
        except Exception as e:              # noqa: BLE001  (e.g. SUVI archive starts 2021)
            tex_errors[key] = str(e)
            if verbose:
                print('  (%s texture unavailable: %s)' % (key, str(e)[:160]))
    if not tex_built:
        raise RuntimeError('No texture could be built for encounter %d: %s' % (enc, tex_errors))

    frame = mg.find_frame(t_peri, tolerance_days=1.5, download=False)
    if frame is None or frame[3] == 'persistence':
        raise RuntimeError('No HMI synoptic near perihelion for encounter %d' % enc)
    hmi = frame[0]
    pfss_out = mg.solve_pfss(hmi, rss=rss)
    opn, cls, n_trunc = global_lines(pfss_out, rss)
    psp = psp_lines(fps, rss, max_lines=max_psp_lines)
    if verbose:
        n_po = sum(r['open'] for r in psp)
        print('  global lines: %d open, %d closed (drawn), %d truncated traces dropped'
              '  |  PSP daily lines: %d open, %d closed'
              % (len(opn), len(cls), n_trunc, n_po, len(psp) - n_po))
        # compare PFSS polarity with the pickle's, where a day is open
        i_by_day = {}
        for i, t in enumerate(fps['times']):
            i_by_day.setdefault(_day_key(t), i)
        diff = sum(1 for r in psp if r['open']
                   and np.sign(fps['polarity'][i_by_day[r['day']]]) not in (0, r['pol']))
        if diff:
            print('  note: %d open PSP line(s) have the opposite polarity to the pickle' % diff)
    return {'textures': tex_built, 'texture_errors': tex_errors, 'open': opn, 'closed': cls,
            'psp': psp, 'rss': rss, 'cr': cr, 'hmi': os.path.basename(hmi)}


def pretty_pfss(enc, out_dir=None, pngs=True, html=True, rss=PRETTY_RSS,
                max_psp_lines=None, textures=('aia', 'suvi'), verbose=True):
    """Build the pretty PFSS models for an encounter. Returns the output paths.

    `textures`: 'aia' (AIA 193 synoptic) and/or 'suvi' (SUVI thematic-map
    mosaic, encounters 8+). Each gets its own HTML + PNG set; the field-line
    model is computed once and shared.
    """
    if out_dir is None:
        out_dir = os.path.join(config.output_dir(), 'PFSS Models', 'Enc_%d' % enc)
    os.makedirs(out_dir, exist_ok=True)
    model = build_model(enc, rss=rss, max_psp_lines=max_psp_lines, textures=textures, verbose=verbose)
    outputs = {'dir': out_dir, 'html': {}, 'pngs': {}, 'tables': {}, 'skipped': model['texture_errors']}
    for key, tex in model['textures'].items():
        if html:
            p = os.path.join(out_dir, 'Enc_%d_%smodel.html' % (enc, tex['prefix'] or 'pretty_'))
            render_html(enc, model, key, out_html=p)
            outputs['html'][key] = p
            if verbose:
                print('  saved HTML: %s' % p)
        if pngs:
            outputs['pngs'][key] = save_pngs(enc, model, out_dir, key)
            if verbose:
                for p in outputs['pngs'][key]:
                    print('  saved PNG: %s' % p)
        if tex['kind'] == 'categorical':
            outputs['tables'][key] = save_footpoint_table(enc, model, out_dir, key)
            if verbose:
                print('  saved table: %s' % outputs['tables'][key])
    return outputs


def _main():
    import argparse
    parser = argparse.ArgumentParser(description='Build pretty PFSS models')
    parser.add_argument('enc', type=int, nargs='+', help='Encounter number(s)')
    parser.add_argument('--out', default=None, help='Output directory (default ~/Desktop/PFSS Models/Enc_N)')
    parser.add_argument('--rss', type=float, default=PRETTY_RSS, help='Source-surface radius (R_sun)')
    parser.add_argument('--textures', nargs='+', default=['aia', 'suvi'], choices=sorted(TEXTURE_BUILDERS))
    parser.add_argument('--no-html', action='store_true')
    parser.add_argument('--no-pngs', action='store_true')
    args = parser.parse_args()
    for enc in args.enc:
        pretty_pfss(enc, out_dir=args.out, rss=args.rss, textures=tuple(args.textures),
                    html=not args.no_html, pngs=not args.no_pngs)


if __name__ == '__main__':
    _main()
