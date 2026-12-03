#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pretty PFSS models for each PSP encounter.

One figure per encounter: a 3D globe with the AIA 193 A image wrapped on it
and the encounter's PFSS field lines drawn atop, colored blue/red by
polarity (dark background, glowing lines, clean typography). Saved as an
interactive HTML (plotly) plus static PNGs (matplotlib 3D) from a
north-south view and three sides of the Sun.

One footpoint per day in the encounter is traced (using the cached PFSS
solves from psp_waves.auto_plot). The AIA texture is a single
representative image per encounter (the perihelion day if available),
reprojected to an all-sky Carrington equirectangular map.
"""
import os

import numpy as np
import pyspedas as pys

from .config import output_path
import importlib

ap = importlib.import_module('psp_waves.auto_plot')

RS_KM = 6.957e5  # solar radius in km

GLOBE_RES = 5.0          # degrees per grid cell for the globe mesh
TRACE_MAX_POINTS = 300   # cap on traced-line points per line
LINE_RADIUS_CLIP = 2.2   # clip lines beyond this radius (Rs) — corona
CORONA_SCALE = 1.0       # compress the corona's display radius (1.0 = physical)


# ---------------------------------------------------------------------------
# Footpoint / data loading
# ---------------------------------------------------------------------------

def load_encounter_footpoints(enc):
    """Return the footpoint arrays for an encounter (from the shared reader)."""
    return ap._read_footpoints(enc)


def _encounter_dates(enc):
    """(t0, t1) unix floats for the encounter's date range."""
    t0, t1 = ap.enc_flt[enc - 1]
    return t0, t1


def pick_aia_image(enc, fps=None):
    """Pick the AIA 193 A image to use as the globe texture.

    Uses the image nearest to the PSP perihelion day (the encounter's most
    significant moment); falls back to the nearest image to the encounter
    middle.
    """
    if fps is None:
        fps = load_encounter_footpoints(enc)
    if fps is None or 'times' not in fps:
        return None
    times = fps['times']
    # perihelion: the time with the minimum PSP_Rs
    if 'PSP_Rs' in fps:
        psp_rs = fps['PSP_Rs']
        # smooth: use the first index of the minimum (first perihelion)
        idx = int(np.argmin(psp_rs))
        target = times[idx]
    else:
        target = times[len(times) // 2]
    return ap._find_aia_image(target)


# ---------------------------------------------------------------------------
# Globe texture
# ---------------------------------------------------------------------------

def build_globe_texture(aia_path, shape=(180, 360)):
    """Reproject the AIA image to an all-sky Carrington equirectangular map.

    Returns (data, sampler) where sampler(lon_deg, lat_deg) -> value.
    """
    import sunpy.map as sunpy_map
    from sunpy.map.header_helper import make_heliographic_header

    m = sunpy_map.Map(aia_path)
    obs = m.observer_coordinate
    header = make_heliographic_header(m.date, obs, shape, frame='carrington')
    out = m.reproject_to(header)
    data = np.asarray(out.data, dtype=float)

    def sampler(lon_deg, lat_deg):
        x = (lon_deg + 179.5) % 360.0
        y = lat_deg + 89.5
        ix, iy = int(np.floor(x)), int(np.floor(y))
        if 0 <= ix < data.shape[1] and 0 <= iy < data.shape[0]:
            return data[iy, ix]
        return np.nan

    return data, sampler


# ---------------------------------------------------------------------------
# 3D geometry
# ---------------------------------------------------------------------------

def _clip_front_hemisphere(coords, azim_deg, elev_deg, margin=0.08):
    """Keep only the points on the camera-facing hemisphere.

    coords: (N, 3) array in 3D (sun-centered). Returns a (M, 3) array.
    """
    if len(coords) == 0:
        return coords
    azim = np.radians(azim_deg)
    elev = np.radians(elev_deg)
    cam_dir = np.array([np.cos(elev) * np.cos(azim),
                        np.cos(elev) * np.sin(azim),
                        np.sin(elev)])
    dirs = coords / np.linalg.norm(coords, axis=1)[:, None]
    keep = (dirs @ cam_dir) > margin
    if keep.sum() < 2:
        # Fall back to the full line (better than nothing).
        return coords
    # Re-connect the kept segments: keep maximal contiguous runs.
    out = []
    run = []
    for i, k in enumerate(keep):
        if k:
            run.append(i)
        else:
            if len(run) >= 2:
                out.append(coords[run])
            run = []
    if len(run) >= 2:
        out.append(coords[run])
    return out if out else coords


def _sphere_point(lon_deg, lat_deg, r=1.0):
    """(x, y, z) for a carrington point at radius r (north pole at +z)."""
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    x = r * np.cos(lat) * np.sin(lon)
    y = r * np.cos(lat) * np.cos(lon)
    z = r * np.sin(lat)
    return x, y, z


def _grid_sphere(res=GLOBE_RES):
    """3D mesh of the sphere + its per-point (lon, lat).

    The longitude axis is closed (0 and 360 coincide), so the mesh wraps
    cleanly around the globe.
    """
    lats = np.arange(-90.0, 90.0 + res, res)
    lons = np.arange(0.0, 360.0 + res, res)  # 0..360 inclusive
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing='ij')
    lat_r = np.radians(lat_grid)
    lon_r = np.radians(lon_grid)
    x = np.cos(lat_r) * np.sin(lon_r)
    y = np.cos(lat_r) * np.cos(lon_r)
    z = np.sin(lat_r)
    return x, y, z, lon_grid, lat_grid


def _mesh3d_indices(x):
    """Triangle index arrays (i, j, k) for a gridded sphere mesh."""
    nlat, nlon = x.shape
    i, j, k = [], [], []
    for li in range(nlat - 1):
        for lo in range(nlon - 1):
            a = li * nlon + lo
            b = (li + 1) * nlon + lo
            c = (li + 1) * nlon + lo + 1
            d = li * nlon + lo + 1
            i.extend([a, a])
            j.extend([b, c])
            k.extend([c, d])
    return np.array(i), np.array(j), np.array(k)


# ---------------------------------------------------------------------------
# Field-line tracing (one footpoint per day)
# ---------------------------------------------------------------------------

def _day_key(t):
    return pys.time_string(t)[:10]


def trace_encounter_lines(fps, pr_utils=None, max_lines=None):
    """Trace one footpoint per calendar day in the encounter.

    Returns a list of dicts: {'coords': (N, 3) array in 3D, 'polarity': float,
    'day': str, 'lon': float, 'lat': float}.
    """
    times = fps['times']
    lons = fps['solar_lon']
    lats = fps['solar_lat']
    polarity = fps.get('polarity')

    # One footpoint per calendar day: the first of the day.
    per_day = {}
    for i in range(len(times)):
        day = _day_key(times[i])
        if day not in per_day:
            per_day[day] = i
    days = sorted(per_day)
    if max_lines is not None:
        days = days[:max_lines]

    if pr_utils is None:
        pr_utils = ap._import_psp_regions()

    lines = []
    for day in days:
        i = per_day[day]
        t = times[i]
        hmi_file = ap._find_hmi_file(t)
        if hmi_file is None:
            print('  (no HMI synoptic for %s; skipping)' % day)
            continue
        try:
            pfss_out, _ = ap._solve_pfss(hmi_file, pr_utils)
            field_lines = ap._trace_field_lines(pfss_out, [lons[i]], [lats[i]])
        except Exception as e:
            print('  (trace failed for %s: %s)' % (day, ap._redact(e)))
            continue
        if len(field_lines) == 0:
            continue
        fl = field_lines[0]
        coords = fl.coords
        if coords.shape == (0,):
            continue
        # 3D points (clipped to the visible-radius range)
        mask_r = coords.radius.to_value('m') < LINE_RADIUS_CLIP * RS_KM * 1e3  # meters
        coords = coords[mask_r]
        if coords.shape == (0,):
            continue
        # Resample to a fixed number of points along the arc length so the
        # lines render smoothly (the tracer emits few, unevenly spaced points).
        xyz = np.zeros((len(coords), 3))
        for k in range(len(coords)):
            c = coords[k]
            r_rs = c.radius.to_value('m') / (RS_KM * 1e3)  # meters -> Rs
            # CORONA_SCALE = 1.0 keeps the physical radial extent; a smaller
            # value compresses the corona's display radius for a bigger globe.
            r_display = 1.0 + (r_rs - 1.0) * CORONA_SCALE
            lon = c.lon.to_value('deg')
            lat = c.lat.to_value('deg')
            xyz[k, 0], xyz[k, 1], xyz[k, 2] = _sphere_point(lon, lat, r_display)
        if len(xyz) >= 2:
            seg = np.diff(xyz, axis=0)
            seg_len = np.sqrt((seg**2).sum(axis=1))
            arc = np.concatenate([[0.0], np.cumsum(seg_len)])
            total = arc[-1]
            if total > 1e-6:
                target = np.linspace(0.0, total, min(TRACE_MAX_POINTS, 120))
                xyz = np.column_stack([np.interp(target, arc, xyz[:, i]) for i in range(3)])
        pol = float(polarity[i]) if polarity is not None else 1.0
        lines.append({'coords': xyz, 'polarity': pol, 'day': day,
                      'lon': float(lons[i]), 'lat': float(lats[i])})
    return lines


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _static_colors(polarity):
    """(glow, core) hex colors for the static PNG path."""
    if polarity >= 0:
        return '#ff6666', '#ff2a2a'
    return '#66aaff', '#2266ff'


def _polarity_colors(polarity):
    """(glow, core) color pair for a polarity sign.

    Glow colors are rgba() strings with low alpha; core colors are solid.
    """
    if polarity >= 0:
        return 'rgba(255,102,102,0.30)', '#ff2a2a'   # red family (positive)
    return 'rgba(102,170,255,0.30)', '#2266ff'       # blue family (negative)


def render_pretty_pfss(enc, fps=None, lines=None, texture_data=None, sampler=None,
                      aia_path=None, out_html=None, title=None):
    """Build the interactive (plotly) 3D figure. Returns the Figure."""
    import plotly.graph_objects as go

    if fps is None:
        fps = load_encounter_footpoints(enc)
    if aia_path is None:
        aia_path = pick_aia_image(enc, fps)
    if texture_data is None or sampler is None:
        texture_data, sampler = build_globe_texture(aia_path)
    if lines is None:
        lines = trace_encounter_lines(fps)

    x, y, z, lon_grid, lat_grid = _grid_sphere()
    tex = np.full(lon_grid.shape, np.nan)
    flat_lon = lon_grid.ravel()
    flat_lat = lat_grid.ravel()
    flat_tex = np.array([sampler(lo, la) for lo, la in zip(flat_lon, flat_lat)])
    tex = flat_tex.reshape(lon_grid.shape)
    # Replace NaN (unobserved) with a very dark value.
    with np.errstate(invalid='ignore'):
        if np.any(np.isfinite(tex)):
            tex_plot = np.where(np.isfinite(tex), tex, np.nanmin(tex) * 0.05)
        else:
            tex_plot = np.full(tex.shape, 1e-2)

    # Normalize texture to [0, 1] for coloring (log scale for contrast)
    with np.errstate(invalid='ignore'):
        log_tex = np.log10(np.maximum(tex_plot, 1e-3))
    tex_norm = (log_tex - np.nanmin(log_tex)) / (np.nanmax(log_tex) - np.nanmin(log_tex) + 1e-12)
    tex_norm = np.nan_to_num(tex_norm, nan=0.0, posinf=1.0, neginf=0.0)

    i, j, k = _mesh3d_indices(x)
    fig = go.Figure()

    # Globe surface
    fig.add_trace(go.Mesh3d(
        x=x.ravel(), y=y.ravel(), z=z.ravel(),
        i=i, j=j, k=k,
        vertexcolor=tex_norm.ravel(),
        colorscale=[[0.0, '#0a0e1a'], [0.45, '#1a2b45'], [0.75, '#3d5a80'], [0.92, '#8ecae6'], [1.0, '#ffffff']],
        showscale=False,
        lighting=dict(ambient=0.55, diffuse=0.75, specular=0.08, roughness=0.85),
        flatshading=False,
        name='AIA globe',
    ))

    # Field lines: glow + core
    for i, line in enumerate(lines):
        glow_c, core_c = _polarity_colors(line['polarity'])
        coords = line['coords']
        # glow
        fig.add_trace(go.Scatter3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            mode='lines',
            line=dict(color=glow_c, width=7),
            hoverinfo='skip', showlegend=False,
        ))
        # core
        fig.add_trace(go.Scatter3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            mode='lines',
            line=dict(color=core_c, width=2.2),
            hoverinfo='skip', showlegend=False,
        ))

    # Legend: positive / negative polarity
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None], mode='lines',
        line=dict(color='#ff2a2a', width=5), name='Positive polarity',
        showlegend=True,
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None], mode='lines',
        line=dict(color='#2266ff', width=5), name='Negative polarity',
        showlegend=True,
    ))

    if lines:
        mean_lon = np.degrees(np.arctan2(
            np.mean(np.sin(np.radians([line['lon'] for line in lines]))),
            np.mean(np.cos(np.radians([line['lon'] for line in lines])))))
        mean_lat = np.mean([line['lat'] for line in lines])
        dir_lon = np.radians(mean_lon)
        dir_lat = np.radians(mean_lat)
        # Camera eye along the mean footpoint direction (slightly raised).
        cam_eye = (np.cos(dir_lat) * np.sin(dir_lon) * 2.2,
                   np.cos(dir_lat) * np.cos(dir_lon) * 2.2,
                   np.sin(dir_lat) * 2.2 + 0.35)
    else:
        cam_eye = (1.4, 1.4, 0.8)

    if title is None:
        title = 'Encounter %d — PFSS Model' % enc
    t0, t1 = _encounter_dates(enc)
    subtitle = '%s → %s' % (pys.time_string(t0, fmt='%Y-%m-%d'), pys.time_string(t1, fmt='%Y-%m-%d'))

    fig.update_layout(
        title=dict(text='<b>%s</b><br><span style="font-size:13px;color:#c8c8c8">%s</span>' % (title, subtitle),
                   x=0.5, xanchor='center', font=dict(color='#f2f2f2', size=22)),
        paper_bgcolor='#05070d',
        font=dict(color='#e8e8e8'),
        margin=dict(l=0, r=0, t=90, b=0),
        scene=dict(
            xaxis=dict(visible=False, backgroundcolor='#05070d', showbackground=False),
            yaxis=dict(visible=False, backgroundcolor='#05070d', showbackground=False),
            zaxis=dict(visible=False, backgroundcolor='#05070d', showbackground=False),
            aspectmode='cube',
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=cam_eye[0], y=cam_eye[1], z=cam_eye[2])),
            bgcolor='#05070d',
        ),
        legend=dict(font=dict(color='#e8e8e8', size=13), bgcolor='rgba(5,7,13,0.55)',
                    bordercolor='#3a3f4b', borderwidth=1),
    )

    if out_html is not None:
        fig.write_html(out_html, include_plotlyjs='cdn')
    return fig


# ---------------------------------------------------------------------------
# Static PNG saves (north-south + three sides)
# ---------------------------------------------------------------------------

def save_static_pngs(enc, fps=None, lines=None, sampler=None, tex_norm=None,
                    out_dir=None):
    """Save static 3D PNGs: a north-south view and three sides of the Sun."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if fps is None:
        fps = load_encounter_footpoints(enc)
    if sampler is None:
        aia_path = pick_aia_image(enc, fps)
        texture_data, sampler = build_globe_texture(aia_path)
    if lines is None:
        lines = trace_encounter_lines(fps)

    x, y, z, lon_grid, lat_grid = _grid_sphere()
    tex = np.full(lon_grid.shape, np.nan)
    flat = [sampler(lo, la) for lo, la in zip(lon_grid.ravel(), lat_grid.ravel())]
    tex = np.array(flat).reshape(lon_grid.shape)
    with np.errstate(invalid='ignore'):
        log_tex = np.log10(np.maximum(tex, 1e-3))
        if np.any(np.isfinite(log_tex)):
            tex_norm = (log_tex - np.nanmin(log_tex)) / (np.nanmax(log_tex) - np.nanmin(log_tex) + 1e-12)
        else:
            tex_norm = np.zeros(tex.shape)
    tex_norm = np.nan_to_num(tex_norm, nan=0.0)

    # Face the camera at the encounter's mean footpoint direction (slightly
    # raised) so the field lines are centered; the three sides offset around it.
    if lines:
        mean_lon = np.degrees(np.arctan2(
            np.mean(np.sin(np.radians([line['lon'] for line in lines]))),
            np.mean(np.cos(np.radians([line['lon'] for line in lines])))))
        mean_lat = np.mean([line['lat'] for line in lines])
    else:
        mean_lon = 0.0
        mean_lat = 0.0
    azim_home = 90.0 - mean_lon
    view_specs = [
        ('north_south',  azim_home,       mean_lat + 4),
        ('side_1',       azim_home + 120, mean_lat + 4),
        ('side_2',       azim_home + 240, mean_lat + 4),
        ('side_3',       azim_home - 120, mean_lat + 4),
    ]

    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for name, azim, elev in view_specs:
        fig = plt.figure(figsize=(10, 10), facecolor='#05070d')
        ax = fig.add_subplot(111, projection='3d', facecolor='#05070d')
        ax.set_position([0.0, 0.0, 1.0, 0.88])
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1), zoom=1.05)
        t0, t1 = _encounter_dates(enc)
        fig.suptitle('Encounter %d — PFSS Model' % enc,
                     y=0.975, fontsize=22, fontweight='bold', color='#f2f2f2')
        fig.text(0.5, 0.925, '%s → %s' % (pys.time_string(t0, fmt='%Y-%m-%d'),
                                           pys.time_string(t1, fmt='%Y-%m-%d')),
                 ha='center', fontsize=12, color='#c8c8c8')
        lim = 1.0 + (LINE_RADIUS_CLIP - 1.0) * CORONA_SCALE + 0.15
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_proj_type('ortho')

        # Globe (semi-transparent so the lines glow through it)
        tex_rgba = _tex_to_rgba(tex_norm).copy()
        tex_rgba[..., 3] = 0.75
        ax.plot_surface(x, y, z, facecolors=tex_rgba,
                        linewidth=0, antialiased=False, shade=False)

        # Lines (clipped to the camera-facing hemisphere)
        for line in lines:
            glow_c, core_c = _static_colors(line['polarity'])
            segments = _clip_front_hemisphere(line['coords'], azim, elev)
            for seg in (segments if isinstance(segments, list) else [segments]):
                ax.plot(seg[:, 0], seg[:, 1], seg[:, 2],
                        color=glow_c, linewidth=7, alpha=0.40)
                ax.plot(seg[:, 0], seg[:, 1], seg[:, 2],
                        color=core_c, linewidth=2.6, alpha=0.98)

        out_path = os.path.join(out_dir, 'Enc_%d_%s.png' % (enc, name))
        fig.savefig(out_path, dpi=180, facecolor='#05070d',
                    bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
        saved.append(out_path)
    return saved


def _tex_to_rgba(tex_norm, res=None):
    """Map the normalized texture grid to RGBA facecolors."""
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'aia_dark', ['#0a0e1a', '#1a2b45', '#3d5a80', '#8ecae6', '#ffffff'])
    return cmap(tex_norm)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def pretty_pfss(enc, out_dir=None, pngs=True, html=True, max_lines=None,
                title=None, verbose=True):
    """Build the pretty PFSS model for an encounter.

    Parameters
    ----------
    enc : int
        Encounter number (1-based).
    out_dir : str, optional
        Output directory (default: ~/Desktop/PFSS Models/Enc_N).
    pngs : bool
        Save static PNG saves (north-south + three sides).
    html : bool
        Save the interactive plotly HTML.
    max_lines : int, optional
        Cap the number of traced lines (per-day sample).
    title : str, optional
    verbose : bool

    Returns
    -------
    dict with the output paths.
    """
    if out_dir is None:
        out_dir = os.path.join(output_path(), 'PFSS Models', 'Enc_%d' % enc)
    os.makedirs(out_dir, exist_ok=True)

    if verbose:
        print('Encounter %d: loading footpoints...' % enc)
    fps = load_encounter_footpoints(enc)
    if fps is None:
        raise RuntimeError('No footpoint file for encounter %d' % enc)
    print('  %d footpoints, %d days' % (len(fps['times']),
                                       len(set(_day_key(t) for t in fps['times']))))

    if verbose:
        print('Encounter %d: choosing AIA image...' % enc)
    aia_path = pick_aia_image(enc, fps)
    if aia_path is None:
        raise RuntimeError('No AIA 193 A image found for encounter %d' % enc)
    print('  texture: %s' % os.path.basename(aia_path))

    texture_data, sampler = build_globe_texture(aia_path)

    if verbose:
        print('Encounter %d: tracing lines (one per day)...' % enc)
    lines = trace_encounter_lines(fps, max_lines=max_lines)
    print('  traced %d lines' % len(lines))

    outputs = {'dir': out_dir, 'html': None, 'pngs': []}

    if html:
        html_path = os.path.join(out_dir, 'Enc_%d_pretty_model.html' % enc)
        render_pretty_pfss(enc, fps=fps, lines=lines, sampler=sampler,
                          texture_data=texture_data, aia_path=aia_path,
                          out_html=html_path, title=title)
        outputs['html'] = html_path
        print('  saved HTML: %s' % html_path)

    if pngs:
        saved = save_static_pngs(enc, fps=fps, lines=lines, sampler=sampler,
                                 out_dir=out_dir)
        outputs['pngs'] = saved
        for p in saved:
            print('  saved PNG: %s' % p)

    return outputs


def _main():
    import argparse
    parser = argparse.ArgumentParser(description='Build pretty PFSS models')
    parser.add_argument('enc', type=int, nargs='+', help='Encounter number(s)')
    parser.add_argument('--out', default=None, help='Output directory (default ~/Desktop/PFSS Models/Enc_N)')
    parser.add_argument('--no-html', action='store_true')
    parser.add_argument('--no-pngs', action='store_true')
    parser.add_argument('--max-lines', type=int, default=None)
    args = parser.parse_args()
    for enc in args.enc:
        pretty_pfss(enc, out_dir=args.out, html=not args.no_html,
                    pngs=not args.no_pngs, max_lines=args.max_lines)


if __name__ == '__main__':
    _main()
