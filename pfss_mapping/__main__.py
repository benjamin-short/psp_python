# -*- coding: utf-8 -*-
"""Command line: python -m pfss_mapping <encounter|rotation|track|models> ..."""
import argparse
import os

from . import config, mapping, plots, pretty


def _common(p):
    p.add_argument('--sc', nargs='+', default=list(mapping.ALL_SPACECRAFT),
                   help='spacecraft: PSP SolO SWFO-L1 IMAP (default all)')
    p.add_argument('--vsw', nargs='+', type=float, default=None,
                   help='speed scenario(s) in km/s (default 300 400 500)')
    p.add_argument('--rss', type=float, default=config.PFSS_RSS, help='source surface (R_sun)')
    p.add_argument('--cadence-hours', type=float, default=6.0)
    p.add_argument('--map-cadence-days', type=float, default=None)
    p.add_argument('--texture', default='aia', choices=['aia', 'suvi', 'none'])
    p.add_argument('--l1-proxy', action='store_true', help='Earth-L1 proxy where IMAP/SWFO have no ephemeris')
    p.add_argument('--no-download', action='store_true', help='do not fetch missing HMI frames from JSOC')
    p.add_argument('--out', default=None, help='output directory')
    p.add_argument('--globe', action='store_true', help='also write the interactive 3D globe')
    p.add_argument('--no-maps', action='store_true')


def _finish(res, a):
    out = a.out or plots._default_out(res)
    os.makedirs(out, exist_ok=True)
    csv = res.to_csv(os.path.join(out, plots.stem_of(res.meta) + '_footpoints.csv'))
    print(res.summary().to_string(index=False))
    print('table:', csv)
    if not a.no_maps:
        plots.plot_maps(res, texture=a.texture, out_dir=out)
    if a.globe:
        plots.plot_globe(res, texture=a.texture if a.texture != 'none' else 'aia', out_dir=out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='pfss_mapping', description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('encounter', help='predictions for PSP encounter(s)')
    e.add_argument('enc', type=int, nargs='+')
    e.add_argument('--rlim', type=float, default=55.0, help='PSP radius limit (R_sun); 0 = whole orbit')
    _common(e)
    r = sub.add_parser('rotation', help='predictions for Carrington rotation(s)')
    r.add_argument('cr', type=int, nargs='+')
    _common(r)
    t = sub.add_parser('track', help='one spacecraft (or several) over a chosen time range')
    t.add_argument('t0')
    t.add_argument('t1')
    _common(t)
    m = sub.add_parser('models', help='pretty AIA / SUVI PFSS globe models for encounter(s)')
    m.add_argument('enc', type=int, nargs='+')
    m.add_argument('--textures', nargs='+', default=['aia', 'suvi'], choices=['aia', 'suvi'])
    m.add_argument('--rss', type=float, default=config.PFSS_RSS)
    m.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    kw = dict(vsw=a.vsw, rss=a.rss, cadence_hours=a.cadence_hours, map_cadence_days=a.map_cadence_days,
              download=not a.no_download, l1_proxy=a.l1_proxy) if a.cmd != 'models' else {}
    if a.cmd == 'encounter':
        for enc in a.enc:
            _finish(mapping.predict_encounter(enc, a.sc, rlim=(a.rlim or None), **kw), a)
    elif a.cmd == 'rotation':
        for cr in a.cr:
            _finish(mapping.predict_rotation(cr, a.sc, **kw), a)
    elif a.cmd == 'track':
        _finish(mapping.predict(a.sc, a.t0, a.t1, **kw), a)
    else:
        for enc in a.enc:
            pretty.pretty_pfss(enc, out_dir=a.out, rss=a.rss, textures=tuple(a.textures))


if __name__ == '__main__':
    main()
