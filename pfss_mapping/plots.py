# -*- coding: utf-8 -*-
"""Figures for MappingResult: 2D Carrington maps and the 3D globe.

* plot_maps():  one equirectangular Carrington map per solar rotation with the
  predicted footpoint tracks of every spacecraft over an AIA 193 synoptic or
  SUVI thematic background, plus the PFSS open-flux footprint (red/blue dots)
  and the speed-scenario envelope.
* plot_globe(): the 3D PFSS globe (interactive HTML, optional PNGs) with the
  tracks and a few traced connection lines.

A footpoint belongs to the rotation in which its plasma LEFT the Sun (launch
time), which can precede the spacecraft observation by several days.
"""
import os

import numpy as np

from . import config, encounters, ephemeris, magnetogram, pretty


def stem_of(meta):
    if meta.get('kind') == 'encounter':
        return 'Enc_%d' % meta['encounter']
    if meta.get('kind') == 'rotation':
        return 'CR_%d' % meta['rotation']
    return '%s_%s_%s' % ('-'.join(meta['spacecraft']), meta['t0_utc'][:10], meta['t1_utc'][:10])


def _default_out(result):
    return config.output_dir('PFSS Mapping', stem_of(result.meta))


def rows_by_rotation(result):
    """{CR: boolean mask over result.table} for mapped rows, by launch-time rotation."""
    tab = result.table
    ok = (tab['status'] == 'ok').values
    if not ok.any():
        return {}
    launch = tab['launch_unix'].values
    lo, hi = np.nanmin(launch[ok]), np.nanmax(launch[ok])
    crs = list(range(encounters.carrington_rotation(lo), encounters.carrington_rotation(hi) + 1))
    edges = [encounters.rotation_window(c)[0] for c in crs] + [encounters.rotation_window(crs[-1])[1]]
    idx = np.clip(np.searchsorted(edges, np.where(ok, launch, np.nan), side='right') - 1, 0, len(crs) - 1)
    out = {}
    for k, c in enumerate(crs):
        m = ok & (idx == k)
        if m.any():
            out[c] = m
    return out


def _texture(key, cr):
    """Texture dict or None (e.g. no SUVI archive before 2021, AIA synoptic beyond the SSC archive)."""
    if key in (None, 'none'):
        return None
    try:
        return pretty.TEXTURE_BUILDERS[key](cr)
    except Exception as e:                      # noqa: BLE001
        print('  (%s texture unavailable for CR %d: %s)' % (key, cr, str(e)[:120]))
        return None


def _mid_frame(tab, mask):
    t = float(np.nanmedian(tab['launch_unix'].values[mask]))
    return magnetogram.find_frame(t, tolerance_days=1.5, download=False)


def _break_wrap(lon, lat, jump=60.0):
    """Insert NaN where the track wraps in longitude so lines do not cross the map."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    xs, ys = [lon[0]], [lat[0]]
    for i in range(1, len(lon)):
        if abs(lon[i] - lon[i - 1]) > jump:
            xs.append(np.nan)
            ys.append(np.nan)
        xs.append(lon[i])
        ys.append(lat[i])
    return np.array(xs), np.array(ys)


# ---------------------------------------------------------------------------
# 2D Carrington maps
# ---------------------------------------------------------------------------

def plot_maps(result, texture='aia', out_dir=None, rotations=None, show_open=True, verbose=True):
    """One Carrington map per rotation. Returns the list of PNG paths."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    tab, meta = result.table, result.meta
    out_dir = out_dir or _default_out(result)
    os.makedirs(out_dir, exist_ok=True)
    groups = rows_by_rotation(result)
    if rotations is not None:
        groups = {c: m for c, m in groups.items() if c in set(rotations)}
    saved = []
    for cr, mask in groups.items():
        tex = _texture(texture, cr)
        fig, ax = plt.subplots(figsize=(16, 8.6), facecolor='#05070d')
        ax.set_facecolor('#0b1020')
        ext = [0, 360, -90, 90]
        legend_patches = []
        if tex is not None and tex['kind'] == 'continuous':
            ax.imshow(tex['data'], origin='lower', extent=ext, aspect='auto',
                      cmap=pretty._texture_cmap(), interpolation='bilinear')
        elif tex is not None:
            pal = ListedColormap([c for _, c in tex['palette']])
            ax.imshow(tex['data'], origin='lower', extent=ext, aspect='auto', cmap=pal,
                      vmin=-0.5, vmax=len(tex['palette']) - 0.5, interpolation='nearest')
            legend_patches = [Patch(facecolor=c, edgecolor='#e8e8e8', label=n)
                              for n, c in pretty.legend_entries(tex)]

        # PFSS open-flux footprint (coronal-hole analogue) from the rotation's middle map
        fr = _mid_frame(tab, mask)
        if show_open and fr is not None:
            try:
                opn, _, _ = pretty.global_lines(magnetogram.solve_pfss(fr[0], rss=meta['rss']), meta['rss'])
                for pol, col in ((1, '#ff3b3b'), (-1, '#3b82ff')):
                    pts = np.array([ln['xyz'][0] for ln in opn if ln['pol'] == pol])
                    if len(pts):
                        lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360.0
                        lat = np.degrees(np.arcsin(np.clip(pts[:, 2] / np.linalg.norm(pts, axis=1), -1, 1)))
                        ax.scatter(lon, lat, s=7, c=col, alpha=0.55, linewidths=0, zorder=3)
            except Exception as e:              # noqa: BLE001
                print('  (open-flux footprint skipped: %s)' % config.redact(e)[:100])

        handles = []
        for sc in meta['spacecraft']:
            g = tab[mask & (tab['spacecraft'] == sc).values]
            if g.empty:
                continue
            color = ephemeris.color(sc)
            speeds = sorted(g['vsw_kms'].unique())
            # speed-scenario envelope (thin dotted lines)
            if len(speeds) > 1:
                for v in (speeds[0], speeds[-1]):
                    e = g[g['vsw_kms'] == v].sort_values('time_unix')
                    x, y = _break_wrap(e['foot_lon'], e['foot_lat'])
                    ax.plot(x, y, color=color, lw=1.3, ls=':', alpha=0.8, zorder=4)
            nom = g[g['nominal']].sort_values('time_unix')
            if nom.empty:
                continue
            x, y = _break_wrap(nom['foot_lon'], nom['foot_lat'])
            ax.plot(x, y, color='#05070d', lw=5.5, zorder=5)
            ax.plot(x, y, color=color, lw=3.0, zorder=6)
            ax.scatter(nom['foot_lon'], nom['foot_lat'], s=34, c=color, zorder=7, linewidths=1.6,
                       edgecolors=np.where(nom['polarity'] > 0, '#ff3b3b', '#3b82ff'))
            ax.scatter(nom['foot_lon'].iloc[:1], nom['foot_lat'].iloc[:1], s=150, marker='D', c=color,
                       edgecolors='#ffffff', linewidths=1.8, zorder=8)
            # a few date labels evenly spaced along the track
            n_lbl = min(len(nom), 8)
            for row in nom.iloc[np.linspace(0, len(nom) - 1, n_lbl).round().astype(int)].itertuples():
                ax.annotate(row.time_utc[5:10], (row.foot_lon, row.foot_lat), xytext=(0, 11),
                            textcoords='offset points', fontsize=8, ha='center', color='#ffffff', zorder=9,
                            path_effects=[pe.withStroke(linewidth=2.5, foreground='#05070d')])
            handles.append(Line2D([0], [0], color=color, lw=3.5, marker='D', ms=7,
                                  label='%s  (V = %s km/s, nominal %.0f)' % (
                                      ephemeris.label(sc), '/'.join('%.0f' % v for v in speeds),
                                      nom['vsw_kms'].iloc[0])))

        ax.set_xlim(0, 360)
        ax.set_ylim(-90, 90)
        ax.set_xticks(range(0, 361, 30))
        ax.set_yticks(range(-90, 91, 30))
        ax.set_xlabel('Carrington longitude (\u00b0)', color='#c8c8c8')
        ax.set_ylabel('Carrington latitude (\u00b0)', color='#c8c8c8')
        ax.tick_params(colors='#c8c8c8')
        ax.grid(color='#ffffff', alpha=0.12, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color('#3a3f4b')
        modes = tab.loc[mask, 'map_mode']
        ages = tab.loc[mask, 'map_age_days'].abs()
        note = ('HMI daily synoptic PFSS, source surface %.1f R\u2609; ballistic Parker spiral, constant speed'
                % meta['rss'])
        if (modes == 'persistence').any():
            note += '; %.0f%% of samples use persistence (newest map up to %.0f d old)' % (
                100 * (modes == 'persistence').mean(), ages.max())
        title = 'Predicted magnetic footpoints \u2014 Carrington rotation %d' % cr
        if meta.get('kind') == 'encounter':
            title = 'PSP Encounter %d \u2014 predicted magnetic footpoints (CR %d)' % (meta['encounter'], cr)
        sub = '%s \u2192 %s UTC' % (tab.loc[mask, 'time_utc'].min()[:16], tab.loc[mask, 'time_utc'].max()[:16])
        if tex is not None:
            sub += '  \u00b7  background: ' + tex['label']
        fig.suptitle(title, color='#f2f2f2', fontsize=20, fontweight='bold', y=0.985)
        fig.text(0.5, 0.925, sub + '\n' + note, ha='center', va='top', color='#c8c8c8', fontsize=10)
        handles += [Line2D([0], [0], marker='o', color='none', markerfacecolor='#888888', markeredgecolor='#ff3b3b',
                           markeredgewidth=1.8, ms=8, label='footpoint ring: open outward (+)'),
                    Line2D([0], [0], marker='o', color='none', markerfacecolor='#888888', markeredgecolor='#3b82ff',
                           markeredgewidth=1.8, ms=8, label='footpoint ring: open inward (\u2212)'),
                    Line2D([0], [0], color='#cccccc', lw=1.3, ls=':', label='speed-scenario envelope'),
                    Line2D([0], [0], marker='o', color='none', markerfacecolor='#ff3b3b', ms=4, alpha=0.7,
                           label='PFSS open flux (+)'),
                    Line2D([0], [0], marker='o', color='none', markerfacecolor='#3b82ff', ms=4, alpha=0.7,
                           label='PFSS open flux (\u2212)')]
        leg = ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=9,
                        facecolor='#05070d', edgecolor='#3a3f4b', framealpha=0.95)
        for t in leg.get_texts():
            t.set_color('#e8e8e8')
        if legend_patches:
            leg2 = ax.legend(handles=legend_patches, loc='lower right', fontsize=9, title=tex['name'] + ' classes',
                             facecolor='#05070d', edgecolor='#3a3f4b', framealpha=0.92)
            leg2.get_title().set_color('#e8e8e8')
            for t in leg2.get_texts():
                t.set_color('#e8e8e8')
            ax.add_artist(leg)
        fig.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.2)
        suffix = 'plain' if tex is None else ('aia' if tex['kind'] == 'continuous' else 'suvi')
        path = os.path.join(out_dir, '%s_CR%d_map_%s.png' % (stem_of(meta), cr, suffix))
        fig.savefig(path, dpi=150, facecolor='#05070d')
        plt.close(fig)
        saved.append(path)
        if verbose:
            print('  saved map: %s' % path)
    return saved


# ---------------------------------------------------------------------------
# 3D globe
# ---------------------------------------------------------------------------

def _tracks_for(result, mask):
    tab = result.table
    tracks = []
    for sc in result.meta['spacecraft']:
        g = tab[mask & (tab['spacecraft'] == sc).values & tab['nominal'].values].sort_values('time_unix')
        if g.empty:
            continue
        hover = ['%s \u00b7 %s \u00b7 r = %.1f R\u2609 \u00b7 V = %.0f km/s \u00b7 %s \u00b7 map %s' % (
            ephemeris.label(sc), t[:16], r, v, 'outward (+)' if p > 0 else 'inward (\u2212)', m[:10])
            for t, r, v, p, m in zip(g['time_utc'], g['r_rsun'], g['vsw_kms'], g['polarity'], g['map_time_utc'])]
        tracks.append({'name': ephemeris.label(sc), 'color': ephemeris.color(sc), 'lon': g['foot_lon'].values,
                       'lat': g['foot_lat'].values, 'hover': hover, 'key': sc})
    return tracks


def _connections(result, mask, per_spacecraft=5):
    """Field lines from the source surface to the photosphere for a few shared sample times."""
    tab, rss = result.table, result.meta['rss']
    nom = tab[mask & tab['nominal'].values]
    if nom.empty:
        return []
    times = np.sort(nom['time_unix'].unique())
    pick = times[np.unique(np.linspace(0, len(times) - 1, per_spacecraft).round().astype(int))]
    out = []
    for sc in result.meta['spacecraft']:
        rows = nom[(nom['spacecraft'] == sc) & nom['time_unix'].isin(pick)]
        lines = []
        for path in rows['map_file'].unique():
            full = [f for f in magnetogram.local_frames() if os.path.basename(f[1]) == path]
            if not full:
                continue
            sub = rows[rows['map_file'] == path]
            pfss_out = magnetogram.solve_pfss(full[0][1], rss=rss)
            for fl in magnetogram._trace(pfss_out, sub['src_lon'].values, sub['src_lat'].values, rss):
                rec = pretty._line_record(fl, rss)
                if isinstance(rec, dict):
                    lines.append(rec)
        if lines:
            out.append({'name': ephemeris.label(sc) + ' connection', 'color': ephemeris.color(sc), 'lines': lines})
    return out


def plot_globe(result, texture='aia', out_dir=None, rotation=None, html=True, pngs=False, verbose=True,
              global_lines=True):
    """3D globe for one rotation (default: the one with most mapped samples).

    Returns {'html': path or None, 'pngs': [...], 'rotation': CR}.
    """
    groups = rows_by_rotation(result)
    if not groups:
        raise RuntimeError('No mapped samples to plot')
    cr = rotation if rotation is not None else max(groups, key=lambda c: int(groups[c].sum()))
    if cr not in groups:
        raise ValueError('rotation %s not in result (have %s)' % (cr, sorted(groups)))
    mask = groups[cr]
    tab, meta = result.table, result.meta
    out_dir = out_dir or _default_out(result)
    os.makedirs(out_dir, exist_ok=True)
    tex = _texture(texture if texture not in (None, 'none') else 'aia', cr)
    alt = None
    if tex is None:
        alt = 'suvi' if texture == 'aia' else 'aia'
        tex = _texture(alt, cr)
    if tex is None:
        raise RuntimeError('No %s or %s texture for CR %d (choose a rotation with one available)'
                           % (texture, alt, cr))
    key = 'aia' if tex['kind'] == 'continuous' else 'suvi'

    fr = _mid_frame(tab, mask)
    opn, cls = [], []
    if fr is not None and global_lines:
        opn, cls, _ = pretty.global_lines(magnetogram.solve_pfss(fr[0], rss=meta['rss']), meta['rss'])
    tracks = _tracks_for(result, mask)
    model = {'textures': {key: tex}, 'open': opn, 'closed': cls, 'psp': [], 'rss': meta['rss'], 'cr': cr,
             'tracks': tracks, 'connections': _connections(result, mask),
             'focus': [(float(np.mean(t['lon'])), float(np.mean(t['lat']))) for t in tracks]}
    title = ('PSP Encounter %d \u2014 predicted connections' % meta['encounter']
             if meta.get('kind') == 'encounter' else 'Predicted spacecraft connections \u2014 CR %d' % cr)
    sub = '%s \u2192 %s  \u00b7  PFSS source surface %.1f R\u2609  \u00b7  %s' % (
        tab.loc[mask, 'time_utc'].min()[:10], tab.loc[mask, 'time_utc'].max()[:10], meta['rss'], tex['label'])
    out = {'html': None, 'pngs': [], 'rotation': cr}
    stem = '%s_CR%d' % (stem_of(meta), cr)
    if html:
        p = os.path.join(out_dir, '%s_globe_%s.html' % (stem, key))
        pretty.render_html(None, model, key, out_html=p, title=title, subtitle=sub)
        out['html'] = p
        if verbose:
            print('  saved globe: %s' % p)
    if pngs:
        out['pngs'] = pretty.save_pngs(None, model, out_dir, key, title=title, subtitle=sub, stem=stem + '_globe')
        if verbose:
            for p in out['pngs']:
                print('  saved PNG: %s' % p)
    return out
