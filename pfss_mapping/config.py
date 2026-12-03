# -*- coding: utf-8 -*-
"""Paths, constants, credentials and the psp_regions import facade.

Everything is evaluated at call time (no import-time side effects) so the
package imports cleanly without any environment configuration.
"""
import os
import re

# ---- physics / model constants -------------------------------------------
PFSS_RSS = 2.5                       # source-surface radius (R_sun)
PFSS_N_RHO = 35                      # radial grid points of the PFSS solve
RS_KM = 6.957e5                      # solar radius (km)
RS_M = 6.957e8                       # solar radius (m)
AU_KM = 1.495978707e8
# Sidereal rotation rate used by psp_regions.quiescent_map (25.38 d period).
OMEGA_DEG_PER_S = 360.0 / (25.38 * 86400.0)
L1_OFFSET_KM = 1.5e6                 # Sun-Earth L1 is ~1.5e6 km sunward of Earth

# Directory holding the per-encounter PFSS footpoint pickles written by
# psp_regions (override with PSP_FOOTPOINT_DIR).
FOOTPOINT_DIR = '~/Desktop/Quiescent Region Connectivity/pfss_outs/footpoints/'

_ENV_KEYS = ['PSP_FIELDS_ID', 'PSP_FIELDS_PW', 'PSP_SWEAP_ID_BERK',
             'PSP_SWEAP_PW_BERK', 'JSOC_EMAIL', 'SPEDAS_DATA_DIR', 'PSP_DATA_DIR']
_SECRET_KEYS = ['PSP_FIELDS_PW', 'PSP_SWEAP_PW_BERK', 'PSP_SWEAP_PW', 'PSP_FIELDS_ID',
                'PSP_SWEAP_ID_BERK', 'PSP_SWEAP_ID', 'JSOC_EMAIL',
                'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'OMLX_API_KEY']


def data_dir(*parts):
    """Input data root: SPEDAS_DATA_DIR (default ~/spedas_data)."""
    base = os.environ.get('SPEDAS_DATA_DIR') or os.path.join(os.path.expanduser('~'), 'spedas_data')
    return os.path.join(base, *parts) if parts else base


def output_dir(*parts):
    """Output root: PFSS_MAPPING_OUTPUT_DIR / PSP_WAVES_OUTPUT_DIR (default ~/Desktop)."""
    base = (os.environ.get('PFSS_MAPPING_OUTPUT_DIR') or os.environ.get('PSP_WAVES_OUTPUT_DIR')
            or os.path.join(os.path.expanduser('~'), 'Desktop'))
    return os.path.join(base, *parts) if parts else base


def footpoint_dir():
    return os.path.expanduser(os.environ.get('PSP_FOOTPOINT_DIR', FOOTPOINT_DIR))


def load_env():
    """Load PSP/JSOC settings from ~/.zshrc into os.environ when not already set.

    psp_regions reads its credentials at import time, so they must be in
    os.environ before it is imported. Values are never printed or logged.
    """
    try:
        with open(os.path.expanduser('~/.zshrc')) as f:
            text = f.read()
    except OSError:
        return
    for key in _ENV_KEYS:
        if os.environ.get(key):
            continue
        m = re.search(r"^\s*export\s+" + key + r"=(?:'([^']*)'|\"([^\"]*)\"|([^\s#]+))", text, re.M)
        if m:
            val = next((g for g in m.groups() if g is not None), None)
            if val is not None:
                os.environ[key] = val


def redact(msg):
    """Strip credential-looking values from a message before it is printed."""
    msg = str(msg)
    for key in _SECRET_KEYS:
        val = os.environ.get(key)
        if val and len(val) > 4 and val in msg:
            msg = msg.replace(val, '<redacted>')
    return msg


_PR = {}


def psp_regions_module(name):
    """Import psp_regions.<name> (e.g. 'utils', 'config'); None if unavailable.

    The psp_regions package imports its whole analysis stack and needs the
    PSP/JSOC credentials in os.environ, so failures degrade to the local
    fallbacks in this package (reported once).
    """
    if name in _PR:
        return _PR[name]
    load_env()
    try:
        import importlib
        mod = importlib.import_module('psp_regions.' + name)
    except Exception as e:                      # noqa: BLE001
        print('  (psp_regions.%s unavailable: %s; using local fallback)' % (name, redact(e)))
        mod = None
    _PR[name] = mod
    return mod
