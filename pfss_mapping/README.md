# pfss_mapping — PFSS models and spacecraft magnetic-connectivity mapping

Pretty PFSS models for each PSP encounter, plus a tool that predicts where
**PSP**, **Solar Orbiter**, **SWFO-L1 / Solar-1** and **IMAP** are magnetically
connected to the solar surface — per encounter, per Carrington rotation, or
for a user-chosen mission and time range.

## Method

1. **Positions.** Spacecraft Carrington positions (r, lon, lat) come from JPL
   Horizons (`REF_PLANE='FRAME'`, equatorial ICRF), converted to the Carrington
   frame with sunpy. Validated against the SPDF PSP HG ephemeris (max 0.03° in
   longitude, 0.003° in latitude over 24 h).
2. **Ballistic projection** (psp_regions.quiescent_map convention). The plasma
   that reaches the spacecraft left the Sun at `t - (r_sc - r_ss) / V`; its
   launch point on the source surface is the Parker-spiral projection

       lon_ss = lon_sc - (Omega * sin(theta) / V) * (r_ss - r_sc)

   with Omega = 360° / 25.38 d, theta the colatitude and the latitude held
   fixed. PSP is inside `rlim` = 55 R_sun around perihelion by default for
   encounters.
3. **Magnetogram.** The HMI daily synoptic closest to the launch time (JSOC
   download when local frames are missing and `JSOC_EMAIL` is set; otherwise
   the newest earlier frame, flagged as `persistence` — in the Carrington
   frame PFSS is static, so persistence is the natural forecast).
4. **PFSS solve + trace.** The magnetogram is solved with sunkit_magex at the
   source surface (default 2.5 R_sun) and a field line is traced from the
   source-surface point down to the photosphere → footpoint, polarity (sign of
   Br on the solar surface) and expansion factor.

No in-situ speed exists for a prediction, so by default three speed scenarios
are run — 300 / 400 / 500 km/s (nominal 400) — and their footpoint spread is
the first-order uncertainty. A measured speed series (callable or array), a
number, or a dict keyed by spacecraft can be passed instead.

## Data requirements

* HMI daily synoptic frames in `$SPEDAS_DATA_DIR/sunpy/hmi/` (a local cache
  shipped with the repo's data setup; JSOC download is the fallback).
* AIA 193 synoptics (STEREO-SSC carrmaps) in
  `$SPEDAS_DATA_DIR/sunpy/AIA_synoptic/193/` for pretty models and maps.
* SUVI L2 thematic maps in `$SPEDAS_DATA_DIR/suvi/thmap/` (GOES-R, encounters
  8+) for SUVI-textured pretty models and maps.
* psp_regions footpoint pickles (`~/Desktop/Quiescent Region Connectivity/
  pfss_outs/footpoints/`, override with `PSP_FOOTPOINT_DIR`) — only needed
  for the *pretty* encounter models (`pretty_pfss`), not for mapping.
* psp_regions itself is optional (encounter windows, HMI header fix); local
  fallbacks are used when it cannot be imported.

## Python API

```python
import pfss_mapping as pm

res = pm.predict_encounter(11)                    # PSP, SolO, SWFO-L1, IMAP
res = pm.predict_rotation(2254, ['PSP', 'SolO'])
res = pm.predict('IMAP', '2026-11-20', '2026-12-10', vsw=[350, 450])

res.summary()        # per spacecraft / speed-scenario overview
res.to_csv(path)     # full long-format table
res.plot_maps(texture='aia')          # per-rotation Carrington maps (PNG)
res.plot_globe(texture='aia')         # interactive 3D globe (HTML)
res.plot_globe(texture='aia', global_lines=False)   # faster, tracks + connections only
```

Result statuses: `ok` (mapped), `unresolved` (PFSS could not trace the line),
`no_map` (no magnetogram), `no_ephemeris` (no Horizons coverage), `pending`
(never reached). Mapping rows carry the ephemeris source, speed, launch-time,
footpoint, polarity, expansion, map file/age/mode.

`pm.pretty_pfss(11)` builds the pretty AIA / SUVI globe models (interactive
HTML + PNG views + optional footpoint table) for an encounter.

## CLI

```bash
python -m pfss_mapping encounter 11 [--rlim 55] [--sc PSP IMAP] [--texture aia] [--globe]
python -m pfss_mapping rotation 2254 [--vsw 300 400 500] [--texture suvi]
python -m pfss_mapping track 2026-11-01 2026-11-15 --sc IMAP --l1-proxy
python -m pfss_mapping models 11 12 13
```

Outputs go to `$PFSS_MAPPING_OUTPUT_DIR` (or `~/Desktop/PFSS Mapping/`) and
`$PSP_WAVES_OUTPUT_DIR` (or `~/Desktop/PFSS Models/`).

## Limitations

* Horizons coverage: PSP 2018-08..2030; Solar Orbiter 2020-02..2030-11;
  SWFO-L1 and IMAP from 2025-09-24 to 2026-12-14. IMAP falls back to SWFO-L1
  (same orbit) where its own ephemeris is missing; for any remaining gap use
  `--l1-proxy` (Earth minus 1.5e6 km along the Sun-Earth line). Pre-launch
  times report `no_ephemeris`.
* PFSS is a static potential-field model: persistence/extrapolation beyond the
  nearest magnetogram is flagged, not corrected.
* Maps are per launch-time rotation; a long window yields one map per
  rotation.
