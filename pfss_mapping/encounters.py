# -*- coding: utf-8 -*-
"""PSP encounter windows and Carrington-rotation helpers.

Encounter windows come from psp_regions.config.enc_flt (42 encounters) when
psp_regions imports; otherwise the 24 encounters inside the v42 ephemeris are
used (value-identical to psp_regions for 1-24).
"""
import numpy as np
import pyspedas as pys

from . import config

_FALLBACK = [
    ('2018-08-23 05:51:00', '2019-01-20 01:03:00'),
    ('2019-01-20 01:04:00', '2019-06-18 20:14:30'),
    ('2019-06-18 20:14:30', '2019-11-15 13:43:30'),
    ('2019-11-15 13:43:30', '2020-04-03 09:00:00'),
    ('2020-04-03 09:01:00', '2020-08-02 08:49:30'),
    ('2020-08-02 08:49:30', '2020-11-22 13:28:00'),
    ('2020-11-22 13:28:00', '2021-03-09 13:14:00'),
    ('2021-03-09 13:14:00', '2021-06-19 13:59:30'),
    ('2021-06-19 13:59:30', '2021-09-23 17:03:00'),
    ('2021-09-30 13:47:00', '2022-01-08 12:00:30'),
    ('2022-01-08 12:00:30', '2022-04-14 19:14:30'),
    ('2022-04-14 19:14:30', '2022-07-20 02:27:30'),
    ('2022-07-20 02:27:30', '2022-10-24 09:40:00'),
    ('2022-10-24 09:40:00', '2023-01-28 16:53:00'),
    ('2023-01-28 16:53:00', '2023-05-05 00:08:00'),
    ('2023-05-05 00:08:00', '2023-08-10 01:37:00'),
    ('2023-08-10 01:37:00', '2023-11-13 00:11:00'),
    ('2023-11-13 00:11:00', '2024-02-13 01:37:00'),
    ('2024-02-13 01:37:00', '2024-05-15 03:03:00'),
    ('2024-05-15 03:03:00', '2024-08-15 04:29:30'),
    ('2024-08-15 04:29:30', '2024-11-11 20:27:00'),
    ('2024-11-11 20:27:00', '2025-02-06 17:03:00'),
    ('2025-02-06 17:03:00', '2025-05-06 03:47:00'),
    ('2025-05-06 03:47:00', '2025-08-02 14:31:00'),
]

_WINDOWS = []


def enc_windows():
    """List of (t0, t1) unix-time windows, one per PSP encounter (orbit)."""
    if _WINDOWS:
        return _WINDOWS
    cfg = config.psp_regions_module('config')
    wins = None
    if cfg is not None and hasattr(cfg, 'enc_flt'):
        try:
            wins = [(float(w[0]), float(w[1])) for w in cfg.enc_flt]
        except Exception:                       # noqa: BLE001
            wins = None
    if wins is None:
        wins = [(pys.time_float(a), pys.time_float(b)) for a, b in _FALLBACK]
    _WINDOWS.extend(wins)
    return _WINDOWS


def enc_window(enc):
    wins = enc_windows()
    if not 1 <= enc <= len(wins):
        raise ValueError('encounter must be 1..%d (got %s)' % (len(wins), enc))
    return wins[enc - 1]


def encounter_of(t):
    """Encounter number containing unix time t (None when between windows)."""
    for i, (a, b) in enumerate(enc_windows()):
        if a < t < b:
            return i + 1
    return None


def psp_encounter_span(enc, rlim=55.0, step_minutes=60):
    """(t0, t1, t_perihelion) while PSP is inside `rlim` R_sun around perihelion.

    rlim=None returns the whole orbit window (aphelion to aphelion).
    """
    from . import ephemeris
    a, b = enc_window(enc)
    trk = ephemeris.get_track('PSP', a, b, step_minutes=step_minutes)
    ok = np.isfinite(trk['r'])
    if not ok.any():
        raise RuntimeError('No PSP ephemeris for encounter %d' % enc)
    ip = int(np.nanargmin(np.where(ok, trk['r'], np.inf)))
    if rlim is None:
        return a, b, float(trk['t'][ip])
    inside = ok & (trk['r'] < rlim)
    if not inside[ip]:
        return a, b, float(trk['t'][ip])
    lo = ip
    while lo > 0 and inside[lo - 1]:
        lo -= 1
    hi = ip
    while hi < len(inside) - 1 and inside[hi + 1]:
        hi += 1
    return float(trk['t'][lo]), float(trk['t'][hi]), float(trk['t'][ip])


def carrington_rotation(t):
    """Carrington rotation number (int) at unix time t."""
    from sunpy.coordinates.sun import carrington_rotation_number
    return int(np.floor(float(carrington_rotation_number(pys.time_string(float(t))))))


def rotation_window(cr):
    """(t0, t1) unix times of a Carrington rotation."""
    from sunpy.coordinates.sun import carrington_rotation_time
    return (float(carrington_rotation_time(cr).unix), float(carrington_rotation_time(cr + 1).unix))


def rotations_in(t0, t1):
    """Carrington rotations overlapping [t0, t1]."""
    return list(range(carrington_rotation(t0), carrington_rotation(t1) + 1))
