#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SUVI thematic-map Carrington mosaics.

GOES-R SUVI Level-2 thematic maps are full-disk, near-side-only classification
images (coronal hole, bright region, filament, flare, quiet Sun, ...). To wrap
them on a globe we build a synoptic (Carrington) mosaic for one rotation: for
every Carrington pixel we take the class from the daily map in which that
pixel was viewed closest to disk centre.

Data: NOAA/NCEI GOES-R SUVI L2 thematic maps (FITS), GOES-16 -> 18 -> 19.
Archive starts April 2021 (encounter 8 onward). Files are read straight into
memory; only the small finished mosaic is cached on disk.

Do not redistribute the SUVI files (NCEI data policy); the cached mosaics are
derived products for local use.
"""
import datetime as dt
import io
import os
import re
import urllib.request

import numpy as np

from .config import get_spedas_data_dir

THMAP_URL = ('https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/'
             'goes/%s/l2/data/suvi-l2-thmap/%04d/%02d/%02d/')
SATELLITES = ('goes16', 'goes18', 'goes19')    # tried in this order for each day
RS_M = 6.957e8
ARCSEC_PER_PIX = 2.5
MIN_VIEW_COS = 0.20                            # use pixels within ~78 deg of disk centre; the best
                                               # (most face-on) day wins, so grazing views only fill
                                               # the polar caps that no day sees face-on

# index -> (name, colour). Index 0 is "no coverage" (never classified).
PALETTE = [
    ('No SUVI coverage', '#0b1020'),
    ('Unlabeled',        '#1e293b'),
    ('Quiet Sun',        '#475569'),
    ('Coronal hole',     '#14b8a6'),
    ('Bright region',    '#f59e0b'),
    ('Filament',         '#a855f7'),
    ('Flare',            '#fde047'),
]
# SUVI thematic-map value -> palette index (values from the FITS class table).
# empty_outer_space (1), prominence (5) and limb (8) are not usable on the disk.
CODE_TO_INDEX = {0: 1, 7: 2, 6: 3, 3: 4, 4: 5, 9: 6}
VALID_CODES = np.array(sorted(CODE_TO_INDEX))


def _open(url, timeout=60, tries=3):
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:                  # noqa: BLE001
            last = e
            if getattr(e, 'code', None) == 404:
                return None
    raise RuntimeError('fetch failed: %s (%s)' % (url, last))


def _noon_file(sat, day, hour=12):
    """URL + name of the thematic map nearest `hour` UT on `day`, or None."""
    base = THMAP_URL % (sat, day.year, day.month, day.day)
    page = _open(base)
    if page is None:
        return None
    names = sorted(set(re.findall(r'(dr_suvi-l2-thmap_g\d+_s\d{8}T\d{6}Z_e\d{8}T\d{6}Z_v[\d-]+\.fits)',
                                  page.decode('utf-8', 'ignore'))))
    if not names:
        return None
    target = hour * 3600

    def secs(n):
        m = re.search(r'_s\d{8}T(\d{2})(\d{2})(\d{2})Z', n)
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    best = min(names, key=lambda n: abs(secs(n) - target))
    return base + best


def fetch_thematic(day):
    """(data, header, sat) for the day's ~noon thematic map, or None."""
    from astropy.io import fits
    for sat in SATELLITES:
        url = _noon_file(sat, day)
        if url is None:
            continue
        raw = _open(url)
        if raw is None:
            continue
        with fits.open(io.BytesIO(raw)) as h:
            return np.array(h[0].data, dtype=np.uint8), h[0].header.copy(), sat
    return None


def view_geometry(lon_deg, lat_deg, l0_deg, b0_deg):
    """Heliographic -> (x, y, z) in R_sun, observer on +z (right-handed, y north).

    x > 0 is solar west (increasing Carrington longitude); z > 0 faces the observer.
    """
    rel = np.radians(lon_deg - l0_deg)
    lat = np.radians(lat_deg)
    b0 = np.radians(b0_deg)
    x = np.cos(lat) * np.sin(rel)
    y = np.sin(lat) * np.cos(b0) - np.cos(lat) * np.cos(rel) * np.sin(b0)
    z = np.sin(lat) * np.sin(b0) + np.cos(lat) * np.cos(rel) * np.cos(b0)
    return x, y, z


def project_to_pixels(lon_deg, lat_deg, l0_deg, b0_deg, dsun_rs, npix=1280, crpix=640.5):
    """Helioprojective (TAN, small-angle) pixel indices (col, row) + view cosine."""
    x, y, z = view_geometry(lon_deg, lat_deg, l0_deg, b0_deg)
    tx = np.degrees(np.arctan2(x, dsun_rs - z)) * 3600.0
    ty = np.degrees(np.arctan2(y, dsun_rs - z)) * 3600.0
    col = np.rint(tx / ARCSEC_PER_PIX + crpix - 1.0).astype(int)
    row = np.rint(ty / ARCSEC_PER_PIX + crpix - 1.0).astype(int)
    return col, row, z


def _cache_path(cr, res):
    d = os.path.join(get_spedas_data_dir(), 'suvi', 'synoptic')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, 'thmap_v2_cr%04d_%.2fdeg.npz' % (cr, res))


def thematic_mosaic(cr, res=0.25, verbose=True):
    """Synoptic SUVI thematic mosaic for a Carrington rotation.

    Returns dict: index (nlat, nlon) uint8 palette indices (row 0 = south pole,
    col j = lon (j+0.5)*res), res, sats, n_days, coverage (fraction classified).
    """
    from sunpy.coordinates import sun
    path = _cache_path(cr, res)
    if os.path.isfile(path):
        z = np.load(path, allow_pickle=False)
        return {'index': z['index'], 'res': float(z['res']), 'sats': str(z['sats']),
                'n_days': int(z['n_days']), 'coverage': float(z['coverage'])}

    t_start = sun.carrington_rotation_time(cr).to_datetime()
    t_end = sun.carrington_rotation_time(cr + 1).to_datetime()
    day0 = dt.date(t_start.year, t_start.month, t_start.day) - dt.timedelta(days=1)
    day1 = dt.date(t_end.year, t_end.month, t_end.day) + dt.timedelta(days=1)

    lons = (np.arange(int(round(360.0 / res))) + 0.5) * res
    lats = -90.0 + (np.arange(int(round(180.0 / res))) + 0.5) * res
    lon_g, lat_g = np.meshgrid(lons, lats)
    best = np.full(lon_g.shape, -1.0)
    index = np.zeros(lon_g.shape, dtype=np.uint8)
    sats_used, n_days = set(), 0

    day = day0
    while day <= day1:
        got = fetch_thematic(day)
        if got is None:
            if verbose:
                print('  SUVI %s: no thematic map' % day)
            day += dt.timedelta(days=1)
            continue
        data, hd, sat = got
        t = dt.datetime.strptime(hd['DATE-OBS'][:19], '%Y-%m-%dT%H:%M:%S')
        l0 = float(sun.L0(t).to_value('deg'))
        b0 = float(hd['SOLAR_B0'])
        dsun = float(hd['DSUN_OBS']) / RS_M
        col, row, zc = project_to_pixels(lon_g, lat_g, l0, b0, dsun, npix=data.shape[0])
        ok = (zc > MIN_VIEW_COS) & (col >= 0) & (col < data.shape[1]) & (row >= 0) & (row < data.shape[0])
        cls = np.zeros(lon_g.shape, dtype=np.uint8)
        cls[ok] = data[row[ok], col[ok]]
        usable = ok & np.isin(cls, VALID_CODES)
        take = usable & (zc > best)
        lut = np.zeros(256, dtype=np.uint8)
        for code, idx in CODE_TO_INDEX.items():
            lut[code] = idx
        index[take] = lut[cls[take]]
        best[take] = zc[take]
        sats_used.add(sat)
        n_days += 1
        day += dt.timedelta(days=1)

    if n_days == 0:
        raise RuntimeError('No SUVI thematic maps found for CR %d' % cr)
    coverage = float((index > 0).mean())
    sats = '/'.join(s.upper().replace('GOES', 'GOES-') for s in sorted(sats_used))
    np.savez_compressed(path, index=index, res=res, sats=sats, n_days=n_days, coverage=coverage)
    if verbose:
        print('  SUVI mosaic CR %d: %d daily maps (%s), %.0f%% of the sphere classified'
              % (cr, n_days, sats, 100 * coverage))
    return {'index': index, 'res': res, 'sats': sats, 'n_days': n_days, 'coverage': coverage}
