# -*- coding: utf-8 -*-
"""PFSS models and spacecraft magnetic-connectivity mapping.

    import pfss_mapping as pm
    res = pm.predict_encounter(11)                       # PSP, SolO, SWFO-L1, IMAP
    res = pm.predict_rotation(2254, ['PSP', 'SolO'])
    res = pm.predict('IMAP', '2026-11-20', '2026-12-10', vsw=[350, 450])
    res.summary(); res.to_csv(...); res.plot_maps(); res.plot_globe()
    pm.pretty_pfss(11)                                   # pretty AIA / SUVI globe models

See README.md.
"""
from .mapping import (MappingResult, predict, predict_encounter, predict_rotation,  # noqa: F401
                      ballistic_source, DEFAULT_VSW, ALL_SPACECRAFT)
from .pretty import pretty_pfss                                                      # noqa: F401
from .ephemeris import get_track, SPACECRAFT                                         # noqa: F401
