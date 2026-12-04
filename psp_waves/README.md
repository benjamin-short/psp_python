# psp_waves — wave and epoch-study tooling

Tools for finding, sorting and plotting waves in Parker Solar Probe data. This is the
"wave analysis" side of the repository: it is **not** the quiescent-region pipeline
(that is `psp_regions/`).

> **Status:** actively used, but not fully packaged — no tests, no CI, and much of the
> code is interactive (`plt.show()`). See the quirks section at the bottom before
> relying on any of it. Some modules do carry docstrings.

## What it does

| Module | What it does |
|---|---|
| `auto_plot.py` | `auto_plot(fd='2018-10-03', *, tf=None, fast=True, window_width=1200.0)` — render 20-minute windows of PSP data (FIELDS magnetic field, SPAN-i moments, AC/DC/SPC spectra, AIA/PFSS panel, ephemeris position, footpoints). `spec_plot(t0, tf)` — legacy AC-spectrum plot, kept for compatibility. |
| `epoch_study.py` | Per-encounter epoch plots: `mag_epoch`, `vel_epoch`, `spec_epoch`, `ion_epoch`, `elec_epoch`, `ion_epoch_2`, `ion_check`, `print_numbers`, `core_check`, `output_dates`. |
| `harmonic_wave.py` | `harm_wave_id(fd='2018-10-03', mode='csv')` — find harmonic waves in a day by thresholding a 2-D map (`islands()`), and write raw CSVs / island pictures / waveforms. Modes: `'csv'`, `'picture'`, `'waveforms'`, `'all'`, `'none'`. |
| `wave_sort.py` | Sort the waves found by `harm_wave_id` into "interesting" categories: `mylistdir`, `event_find`, `event_sort`, `wave_sort`. Requires OpenCV (`cv2`, imported lazily) and a display. |
| `wave_analysis.py` | `wave_2d_hist(arg='')` — 2-D histograms of `f/fce` vs. distance per encounter (`'sorted'` or raw). `py_archipelago(gap_len=120)` — merge waves separated by less than `gap_len` seconds into "archipelago" intervals. `wave_hist()` — duration histogram (interactive only; does **not** save a figure). |
| `distribution.py` | `distribution(trange)` — core-electron temperature/drift distributions from DFB spectra, FIELDS mag and SPAN-i moments. Interactive (`plt.show()`). |
| `davidtensor.py` | `david_rot_mat(B)`, `david_anis(B, tensor)`, `steven_anis(B, tensor)` — magnetic-field rotation and temperature-anisotropy math. Pure NumPy. **Duplicated** with `psp_regions/davidtensor.py`; the two are not drop-in equivalent for vector `B` (the `psp_regions` copy indexes a per-sample rotation matrix, this one is scalar-only) — mirror any fix into both, and keep that difference in mind. |
| `py_islands.py` | `islands(a, vmin=None)` — pure-NumPy port of Matt Fig's MATLAB ISLANDS routine (four-connected regions in a 2-D matrix). Not exported in `__init__.py`; used internally by `harmonic_wave`. |
| `burst_view.py` | `burst_view(folder='vlf_whistler')` — render per-burst multi-panel views from a sorted category folder. Not exported. |
| `config.py` | `output_path()` (rooted at `PSP_WAVES_OUTPUT_DIR`, default `~/Desktop`), `get_spedas_data_dir()` (default `~/spedas_data`), `get_local_data_dir()` (default `psp_data/`, relative — see note below), `enc_flt` / `per_flt` / `per_dist_lst` (encounter windows, perihelia, perihelion distances — encounters 1–24), `Rs_grps` (radial bin list, e.g. `[[50, 45], [45, 40], ...]`). |
| `legacy/` | Quarantined historical scripts (`island_test`, `mag_epoch`, `positroncheck`, `tensor_check`). **Not importable**: they run at module top level, use hardcoded `/Users/besh2109/...` paths, and some use stale `pyspedas.psp`-style imports. Never import this directory. |

`__init__.py` re-exports the public functions of `auto_plot`, `wave_sort`,
`harmonic_wave`, `wave_analysis`, `epoch_study`, `distribution` and `davidtensor`.

## Setup

- Python 3.13, `pyspedas` 2.x — see the top-level `README.md`.
- Environment variables:
  - `PSP_WAVES_OUTPUT_DIR` — root for generated outputs (default `~/Desktop`).
  - `PSP_DATA_DIR` / `SPEDAS_DATA_DIR` — input data cache (see path note below).
  - `PSP_FIELDS_ID` / `PSP_FIELDS_PW`, `PSP_SWEAP_ID_BERK` / `PSP_SWEAP_PW_BERK` — FIELDS / SWEAP server login (only `auto_plot` uses these). `auto_plot` also falls back to parsing `~/.zshrc` for these values; credentials are never printed or logged.
  - `JSOC_EMAIL` — only used by map tools.
- OpenCV for `wave_sort`/`event_find`: `pip install -e ".[waves]"`.

**Data-cache path note:** the two helpers in `config.py` resolve differently —
`get_local_data_dir()` returns `PSP_DATA_DIR` if set, else `$SPEDAS_DATA_DIR/psp`,
else the relative `psp_data/` (this is what `auto_plot` uses for FIELDS/SPAN-i/AC/DC/SPC);
`get_spedas_data_dir()` always returns `$SPEDAS_DATA_DIR` (default `~/spedas_data`).

## Usage

```python
import psp_waves

# 20-minute windows of data for a date range
psp_waves.auto_plot(fd='2018-10-03')

# harmonic-wave identification (CSV + pictures + waveforms)
psp_waves.harm_wave_id(fd='2018-10-03', mode='all')

# sort the waves into categories, then analyze them
psp_waves.wave_sort(arg='')
psp_waves.wave_2d_hist(arg='sorted')
```

Helper entry points are function calls, not CLI — there is no `__main__`.

## Outputs

All outputs are rooted at `PSP_WAVES_OUTPUT_DIR` (default `~/Desktop`):

| Producer | Path pattern |
|---|---|
| `auto_plot` | `psp_pictures/YYYY/MM/DD/psp_YYYYMMDDHHMM_plot.png` |
| `harmonic_wave` | `psp_islands/wave_data/enc_<N>_harmwave_raw.csv`; `psp_islands/YYYY/MM/DD/psp_*_isl.png`; `psp_islands/waveforms/YYYY/MM/DD/wave_*.png` |
| `wave_sort` | `interesting_waves/YYYY/MM/*.png`; `interesting_waves/sorted/<category>/`; `psp_islands/wave_data/sorted_csvs/harmwave_sorted_master.csv`; `.../Enc<N>/enc_<N>_harmwave_sorted.csv`; `.../unsorted_waves.csv` |
| `wave_analysis` | `psp_islands/wave_data/sorted_csvs/histograms/*.png` (sorted); `psp_islands/wave_data/histograms/*.png` (raw, `arg != 'sorted'`); `PSP_epoch/wave_dates/harmwave_master_arch.csv`; `PSP_epoch/wave_dates/enc_<N>_harmwave_arch.csv` |
| `burst_view` | `bursts/*.png` |
| `distribution` | `psp_core_temp/`; `psp_core_drift/` |
| `epoch_study` | `PSP_epoch/{mag_epoch,vel_epoch,spec_epoch,ion_epoch,elec_epoch,ion_epoch_2,...}/`; `PSP_epoch/wave_dates/random_dates/output_dates*.csv`; `psp_electrons/core_dists|temp_dists|anis_dists|cut_dists/*.png` |

Output directories are **not** auto-created by `epoch_study` (unlike `wave_analysis`/`auto_plot`) — create them first or expect `plt.savefig` failures.

## Known quirks

- **Interactive**: most functions call `plt.show()`; they need a display. `wave_sort` and `event_find` additionally need OpenCV (`cv2`).
- **`epoch_study.py` line 1** starts with a stray `9` before the shebang (`9#!/usr/bin/env python3`). Harmless when imported (a numeric expression followed by a comment); only direct execution loses the shebang.
- **Year-based encounter filters**: `no_enc_7` deletes all rows dated 2021 (not just encounter 7); `no_enc_1` deletes all 2018 rows.
- **`auto_plot` reads the local cache only** (`no_update=True`) — FIELDS mag and SPAN-i come from the cache, never downloaded; AC/DC/SPC are loaded from the local CDF cache (`_load_spec`/`_load_spc`); a missing cache directory prints a one-time note, while a directory that exists but has no matching files leaves the panel empty without a note.
- **`py_archipelago` skips the last encounter**: it sets `enc_num = len(per_flt) - 1` and loops `i <= enc_num`, so encounter 24 is never processed.
- **`wave_sort` / `event_find`** sort by comparing files/images, not by data; results depend on what is on disk.
- **`py_archipelago`** appends to its CSVs; repeated runs duplicate rows.
- **`wave_hist`** never saves a figure (its `plt.savefig` is commented out).
- **Hardcoded defaults**: footpoint dir `~/Desktop/Quiescent Region Connectivity/...`, PFSS source surface 2.5 R☉, v42 ephemeris filename.
- **No `__all__` / `__main__` / CLI** anywhere; everything is a function call.
- `legacy/` scripts are historical and unmaintained — do not import or run them.

For quiescent-region analysis (not wave studies), use `psp_regions/` instead — see its
`USERS_GUIDE.md`.
