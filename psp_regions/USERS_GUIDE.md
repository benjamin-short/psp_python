# psp_regions User's Guide

This guide describes the `psp_regions` package as of December 2026 (after the Parker-angle fix, the
encounter 25–28 extension, the proton-only SPI guard, and the `quiescent_analysis` repairs). It is
meant for a person who needs to run the code, understand what it produces, and know where it can
go wrong.

## 1. What the code does

`psp_regions` finds **quiescent solar wind** in Parker Solar Probe data and compares it with the
rest of the wind. A quiescent region is a stretch of time in which the magnetic field stays
aligned with a reference direction (the background field or the Parker spiral) with very little
deflection, as in the switchback-free "quiet" wind of Dewit et al. (2020).

The work has four stages, each reading the output of the one before it:

```
 1. SPAN quality flags     SPAN_checks.py          -> ~/Documents/SPAN Checks/
 2. Quiescent-region ID    quiescent_id.py         -> Enc_N_quiescent_flags.cdf + region_data/enc_N_regions_raw.csv
 3. Cross helicity         quiescent_turbulence2.py-> cross_heli_enc_N.h5
 4. Analysis and plots     quiescent_analysis.py   -> figures
```

Stage 2 is the scientific core. Stages 3 and 4 only need the small CSV file that stage 2
writes for each encounter (start time, end time, duration of each region). Nothing downstream reads
the large flag `.cdf` files, so those can be deleted once the CSVs exist.

## 2. Setup

### Environment

Python 3.13 with `pyspedas` 2.x, `numpy`, `pandas`, `scipy`, `matplotlib`, `astropy`, `h5py`,
`cdflib`. The environment used so far is `~/miniforge3/envs/noaa`.

### Credentials and paths (environment variables)

Set these in your shell profile. Never write them into repository files.

| Variable | Used for |
|---|---|
| `SPEDAS_DATA_DIR` | root of the local data cache (the package uses `$SPEDAS_DATA_DIR/psp`) |
| `PSP_DATA_DIR` | optional, overrides the data cache directly |
| `PSP_FIELDS_ID`, `PSP_FIELDS_PW` | FIELDS (magnetometer) server login |
| `PSP_SWEAP_ID_BERK`, `PSP_SWEAP_PW_BERK` | SWEAP (plasma) server login |
| `JSOC_EMAIL` | JSOC downloads (only the map tools use it) |
| `PSP_REGION_DATA_DIR` | folder of region CSVs the analysis tools read (see section 6) |
| `PSP_BRAZIL_DATA_DIR` | folder for the saved Brazil plot data (see section 7) |

### Data used

Only `mag_RTN_4_Sa_per_Cyc` is used for the magnetic field. Plasma comes from SPAN-i (`spi`)
and SPC (`spc`) level-3 moments, and positions from the full-mission ephemeris file
`spp_fld_l1_ephem_eclipj2000_..._v43.cdf` (version 43 covers to 2030; older versions stop in 2025).

Downloads are truncated by distance: only data inside the encounter's outer radius are loaded
(65 Rs for encounters 1–24, 55 Rs for 25 and later). Loads are local-first: the pipeline reads what
is already in the cache and only reaches for a server if a file is missing.

### Encounter timing

`config.py` holds `enc_flt` (encounter start and end times), `per_flt` (perihelion times) and
`per_dist_lst` (perihelion distance in Rs) for **encounters 1–42**. Encounters 25–42 were derived
from the v43 ephemeris at hourly cadence, so their times are good to about an hour. Encounter 25
starts where encounter 24 ends.

## 3. Directory map

| Location | Contents |
|---|---|
| `$SPEDAS_DATA_DIR/psp/` | downloaded mag, SPAN-i, SPC, and ephemeris files |
| `~/Documents/SPAN Checks/` | `SPAN_SPC_QTN_flags_enc_N.cdf` (quality flag used everywhere) |
| `~/Documents/SPAN Checks/FOV flags/` | `SPAN_ion_fov_flags_enc_N.cdf` |
| `~/Documents/Temperature Products/Ions v1/` | `enc_N_ion_thermal_products.cdf` (anisotropy, beta, position; encounters 1–22 only) |
| `~/Documents/BrazilPlots/` | `Brazil_data_<lo>_to_<hi>_Rs.cdf`, the saved input to `brazil_analysis` (see section 7) |
| `~/Desktop/Quiescent Region Connectivity/psp_regions_radial/` | **radial-reference regions, encounters 1–28 (current default)** |
| `.../psp_regions_parker_fixed/` | Parker-spiral-reference regions with the corrected sign, encounters 1–28 |
| `.../psp_regions_archive_2026-11-30/` | the original (pre-fix) results, encounters 1–25, CSVs only |
| `~/Desktop/Cross_Heli_Results/` | cross-helicity `.h5` files for the radial regions |
| `~/Desktop/Cross_Heli_Results_parker_fixed/` | the same for the Parker regions |
| `~/Desktop/Quiescent_Analysis_<set>/` | analysis figures, one folder per tool |

Each `region_data/` folder holds one `enc_N_regions_raw.csv` per encounter with the columns
`start dates`, `end dates`, `duration` (seconds).

## 4. Stage 1: SPAN quality flags (`SPAN_checks.py`)

SPAN-i has times when its field of view or electronics make the moments unreliable. A saved flag
per encounter marks them, and the pipeline uses it to choose between SPAN-i and SPC velocity. Only `SPAN_qual_flag` matters; the SPC
flag stored in the same file is never used.

```python
from psp_regions.SPAN_checks import SPAN_SPC_QTN, SPAN_FOV
SPAN_SPC_QTN(enc=26, enc_radius=55, store=True)   # writes SPAN_SPC_QTN_flags_enc_26.cdf
SPAN_FOV(enc=26, enc_radius=55, store=True)       # writes SPAN_ion_fov_flags_enc_26.cdf
```

Flags exist for encounters 1–28. You only need to run this again for a new encounter.

## 5. Stage 2: quiescent-region identification (`quiescent_id.py`)

### How it works

For each encounter the code loads the field and radial velocity, then for every field sample:

1. Builds a **reference direction**: the radial direction (`reference='radial'`) or the Parker
   spiral at the spacecraft's position and radial speed (`reference='parker'`).
2. Computes the angle α between the measured field and that direction, and
   `z = (1 − cos α) / 2`. A value of z near 0 or 1 means the field is parallel or antiparallel to
   the reference.
3. Marks a sample quiet if `z < z_edge` or `z > 1 − z_edge` (`z_edge = 0.05` is the standard
   cut, about 26° from the reference).
4. Uses the saved SPAN quality flag to decide, interval by interval, whether the radial velocity
   comes from SPAN-i (flag good) or SPC (flag bad). The analysis tools in stage 4 additionally use
   the flag to cut bad SPAN-i times out of their data.
5. Groups quiet samples into regions. `analysis='all'` runs three methods (`time`, `long`, and
   `rand`, a random-binning method that repeats `runs` random binnings with `bincount` bins) and
   `thresh` (0.95) is the fraction threshold applied to them. With `full_run=True` the result is
   written to CSV by `quiescent_id_thresh`. The grouping details live in `quiescent_id.py`;
   this guide does not restate them.

### Choosing the reference

| `reference` | Meaning | When to use |
|---|---|---|
| `'radial'` | compare with r̂ | reproduces the archive; this is the default region set |
| `'parker'` | compare with the Parker spiral (corrected) | physically correct direction |

Close to the Sun the two nearly agree, because the spiral angle is small (about 5° at 14 Rs and
10° at 51 Rs). Pooled over encounters, within 35 Rs the two region sets overlap at a Jaccard
index of about 0.65, and both give similar total quiescent time. The **archive matches the radial
set** (Jaccard 0.93 within 35 Rs) because the original code's "Parker" reference collapsed to the
radial direction. See the history in section 11.

### Running it

Use the helper script (one process per encounter, 3 workers):

```
python psp_regions/scripts/run_quiescent_id.py radial  "~/Desktop/Quiescent Region Connectivity/psp_regions_radial/"
python psp_regions/scripts/run_quiescent_id.py parker  "~/Desktop/Quiescent Region Connectivity/psp_regions_parker_fixed/" 25,26
```

Or call it directly:

```python
from psp_regions.quiescent_id import run_quiescent_id_parallel
run_quiescent_id_parallel(enc=[25, 26, 27, 28], max_workers=3, analysis='all', runs=300,
                          bincount=999, full_run=True, reference='radial', z_edge=0.05,
                          output_dir='/path/to/outdir/', enc_radius=55)
```

Important options: `runs` (random draws, 300 for the published runs), `bincount` (999; the code
default of 499 is **not** what the archive used), `enc_radius` (outer radius of the data window),
`vel_smooth_hours` (optional rolling mean of the radial speed; Parker reference only),
`output_dir` (must be given, otherwise results go to the old `psp_regions/` folder).

**Memory:** each worker peaks around 6 GB and can spike to about 14 GB. Three workers is the
tested setting on a 51 GB machine.

**SPC gaps:** some SPC days are not on the server (encounter 25 Sep 13–16, 26 Dec 11–13,
27 Mar 10–12, 28 Jun 6–8). The code falls back to SPAN-i velocity on those days.

## 6. Stage 3: cross helicity (`quiescent_turbulence2.py`)

The normalized cross helicity σ_c measures how Alfvénic the fluctuations are
(σ_c = (E⁺ − E⁻)/(E⁺ + E⁻) from the Elsässer fields; σ_r is the residual energy). The code
cuts the data into τ = 30 minute windows, computes σ_c inside each quiescent window, and in a
matched random set of non-quiescent windows of the same length.

```python
from psp_regions.quiescent_turbulence2 import norm_cross_heli2, run_norm_cross_heli_parallel
norm_cross_heli2(enc=24, rlim=65, tau=30)                        # one encounter
run_norm_cross_heli_parallel(enc=list(range(1, 25)), max_workers=8, tau=30, rlim=65)
```

Region CSVs are read from `CONFIG['region_data_dir']`, which you set with `PSP_REGION_DATA_DIR`
(default: the radial folder). Results go to `~/Desktop/Cross_Heli_Results/cross_heli_enc_N.h5`.
To keep region sets apart, use `scripts/run_cross_heli.py`, which sends output to its own folder:

```
python psp_regions/scripts/run_cross_heli.py ".../psp_regions_parker_fixed/region_data" ~/Desktop/Cross_Heli_Results_parker_fixed 1,2,3
```

To make the histogram figure:

```python
from psp_regions.turbulence_utils import plot_cross_heli_histograms
plot_cross_heli_histograms([f'~/Desktop/Cross_Heli_Results/cross_heli_enc_{i}.h5' for i in range(1, 25)],
                           rlims=[35, 25, 15], save_figs=True, fig_dir='./figures/', show=False)
```

Reference result for encounters 1–24 inside 35 Rs: quiescent mean σ_c ≈ 0.68, non-quiescent
≈ 0.64 (medians 0.77 and 0.73) for the radial regions, and 0.67 and 0.65 for the Parker regions.

**Proton-only loading.** The SPI load goes through `_load_spi_protons`, which checks every file
name returned by pyspedas and rejects alpha-particle (`sf0a`) files. Without it, a failed server
lookup makes pyspedas search the whole cache by file name and silently load alpha files on days
where both exist, which gives σ_c near 0.1. If a substitution happens you will see
`WARNING: replaced non-proton ...` in the log.

Encounters 1–3 have very little valid proton velocity, so their results are sparse or NaN.

**Run time.** With the data already local, encounter 19 takes about 30 s end to end (measured with
`cProfile`). About 21 s of that is `_load_spi_protons` waiting on SPDF file-list lookups; the rolling
medians take about 1 s in total and the window sampling about 0.03 s. Run times therefore depend
mostly on the network, not on the analysis.
Encounters 25–28 use `rlim=55`.

## 7. Stage 4: analysis and plots (`quiescent_analysis.py`)

These are the older, long plotting routines. They read the region CSVs and several saved
products. They were written before encounters 19+ and were repaired in December 2026 (section 11).

| Function | Produces | Needs |
|---|---|---|
| `t_r_plot` | solar wind speed vs radius, quiescent vs non-quiescent | region CSVs, SPAN flags |
| `quiescent_volume` | quiescent fraction vs distance with exponential fit | region CSVs |
| `brazil(plot='encs')` | one Brazil plot (anisotropy vs β∥p) per encounter | thermal products |
| `brazil(plot='all')` | combined Brazil scatter, quiescent only, ICME interval removed | thermal products |
| `brazil(plot='radial')` | Brazil plot split by radial bin; also **writes the saved Brazil data** | thermal products |
| `brazil_analysis` | the three-bin contour panels, and the **peaks-vs-distance plot** | saved Brazil data |
| `brazil_all_radial` | all data, quiescent and non-quiescent, colored by radial distance, with the ICME wake | thermal products |
| `quiescent_histograms(dtype=...)` | histograms of `ion_anis`, `ion_beta_par`, `ion_dens`, `bulk_vel`, `ion_temp` by radial bin | thermal products or SPAN-i |
| `alf_hist` | Alfvénicity histograms | saved Brazil data |
| `dura_r_plot` | nothing; it is an unfinished stub that ends at a `breakpoint()` | region CSVs |

### The peaks plot and the ICME wake

`brazil_analysis` fits the contour peak of each radial bin (8–15, 15–25, 25–35 Rs) for quiescent and
non-quiescent data, and draws the peaks joined by lines with half-maximum error bars. A purple
marker labeled **"Enc 13 ICME Wake"** is drawn at fixed coordinates (β∥p = 0.00214, 𝓡 = 0.507).
These values are typed into the code, not computed from the data. The wake window used elsewhere
is 2022-09-06 15:25 to 2022-09-07 12:25.

### Saved Brazil data: read this before running `brazil(plot='radial')`

`brazil(plot='radial')` **writes** `Brazil_data_<lo>_to_<hi>_Rs.cdf` (about 400 MB in total), and
`brazil_analysis` and `alf_hist` **read** it. By default the folder is `~/Documents/BrazilPlots/`.
It is shared by every region set, so a second run overwrites the first, and two runs at the same
time corrupt the files. Set `PSP_BRAZIL_DATA_DIR` to a separate folder for each region set:

```
export PSP_BRAZIL_DATA_DIR=~/Desktop/Quiescent_Analysis_radial/brazil_data/
```

### Running the plots

`scripts/run_quiescent_analysis.py` runs one tool for one region set and saves every figure
(instead of calling `plt.show()`):

```
python psp_regions/scripts/run_quiescent_analysis.py radial quiescent_histograms 1,2,...,24 dtype=bulk_vel
python psp_regions/scripts/run_quiescent_analysis.py radial brazil 1,2,...,24 plot=radial
python psp_regions/scripts/run_quiescent_analysis.py radial brazil_analysis 1
python psp_regions/scripts/run_quiescent_analysis.py parker_fixed brazil_all_radial 1,2,...,24
```

Arguments are: region set (`radial` or `parker_fixed`), function name, encounter list, then any
`name=value` options. It selects the region CSV folder, gives each set its own Brazil-data folder,
and writes figures to `~/Desktop/Quiescent_Analysis_<set>/<function>[_options]/`. It also turns
off the leftover `breakpoint()` calls (`PYTHONBREAKPOINT=0`) and works around a `pyspedas` 2.x
incompatibility with older saved `.cdf` variables (missing `overplots_mpl`).

### Speed

The SPAN cuts in `quiescent_histograms` and `brazil_analysis` use `points_in_intervals`, one sorted
search over all points. The saved SPAN flags contain over 265,000 good intervals, so the earlier
per-interval loop was very slow. On encounters 20–22, `quiescent_histograms` takes about 9 s and
`brazil_analysis` about 9 s, down from 70 s and 342 s, with byte-identical figures. `alf_hist` still
uses the old loop (see open items).

### Limits to know about

* Thermal products exist for encounters 1–22 only. Brazil plots and thermal histograms skip 23–24
  with a warning (instead of silently reusing the previous encounter's data, which an earlier
  version did).
* An encounter with no valid data inside any quiescent region is skipped with a warning.
* `enc='all'` in several functions still means encounters 1–18 or so. Always pass a list.
* Encounters 25–28 are not covered by these older tools.
* Several functions still contain `breakpoint()` calls meant for interactive debugging.

## 8. Choosing a region set

| Want | Use |
|---|---|
| to match earlier published or archived results | `psp_regions_radial` |
| the physically correct Parker spiral | `psp_regions_parker_fixed` |
| to see whether a result depends on the reference | run both and compare |

The default for the analysis tools is the radial set. Change it by setting
`PSP_REGION_DATA_DIR` before importing the package, for example
`export PSP_REGION_DATA_DIR="$HOME/Desktop/Quiescent Region Connectivity/psp_regions_parker_fixed/region_data/"`.

## 9. Configuration reference (`config.py`)

| Key | Default | Meaning |
|---|---|---|
| `local_data_dir` | `$SPEDAS_DATA_DIR/psp` | data cache |
| `region_data_dir` | radial `region_data/` | where analysis tools read CSVs (`PSP_REGION_DATA_DIR`) |
| `brazil_data_dir` | `~/Documents/BrazilPlots/` | saved Brazil data (`PSP_BRAZIL_DATA_DIR`) |
| `enc_flt`, `per_flt`, `per_dist_lst` | encounters 1–42 | encounter windows, perihelion times, perihelion distances |

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `FileNotFoundError ... Enc_N_quiescent_flags.cdf` | the output folder does not exist; `run_quiescent_id.py` creates it |
| `IndexError: list index out of range` in an analysis tool | no region CSVs found; check `PSP_REGION_DATA_DIR` ends with `region_data/` and contains `*_raw.csv` |
| σ_c about 0.1 and σ_r about −0.95 in cross helicity | alpha (`sf0a`) files were loaded; use the current `_load_spi_protons` and check the log |
| `array and time must have the same length` | mixed SPI products for one encounter; same cause as above |
| analysis tool stops at a `(Pdb)` prompt | a leftover `breakpoint()`; run with `PYTHONBREAKPOINT=0` |
| `KeyError: 'overplots_mpl'` | an old saved `.cdf` restored under `pyspedas` 2.x; `run_quiescent_analysis.py` works around it |
| `Brazil_data_*.cdf is not a CDF file` | two runs wrote the same files; restore from backup and use `PSP_BRAZIL_DATA_DIR` |
| `No local files found` for SPC | those days are missing on the server; the code falls back to SPAN-i |
| memory pressure | lower `max_workers` for quiescent-region identification (3 is the tested value) |

## 11. History of the main changes

* **Parker angle (two bugs).** The original reference used the sine of latitude (about 0.05)
  instead of the sine of colatitude (about 1), so the "Parker" angle was under 1° and the
  reference was effectively radial. A first fix used the right factor but the wrong sign for the
  tangential component, giving the mirror-image spiral. The current code uses
  `bt_park = −sin(γ)`. Parker-reference runs made before this fix are invalid.
* **Speed.** The pipeline is parallel over encounters, closest-index matching uses
  `np.searchsorted`, and per-load memory is released after each load.
* **Encounters 25–42** were added to `config.py`; 25–28 have been run.
* **Cross helicity** previously loaded alpha-particle files when a server lookup failed; it now
  accepts proton files only.
* **Performance (December 2026).** `utils.rolling_median_time` now uses pandas time-based windows
  (same results, no longer quadratic in the number of samples; time need not be sorted), and the
  SPAN interval cuts use `points_in_intervals`. Results were checked against the earlier code.
* **`quiescent_analysis`** had path, numpy 2, and matplotlib 3.10 incompatibilities, hard-coded
  SPAN encounter ranges (1–18) that dropped data from later encounters, a default data type that
  never selected a data branch, and a missing-file case that silently reused the previous
  encounter's data. All were fixed, and `brazil_all_radial` was added.

## 12. Known open items

* `Brazil_data_*_Rs.cdf` in `~/Documents/BrazilPlots/` was corrupted on 2 December 2026 by two
  runs writing at once. Restore from Time Machine; the code now supports separate folders.
* Thermal products for encounters 23–24 do not exist; generating them (`t_anis_beta`, not rerun
  since the refactor) would let those encounters join the Brazil plots.
* `dura_r_plot` is incomplete.
* `alf_hist` appends the whole time array to its output on every matching SPAN interval, so the
  time arrays it builds look wrong. It was left unchanged (and still uses the slow loop) until its
  intended output is confirmed.
* Most of the cross-helicity run time is SPDF file-list lookups. A local-first proton load that
  falls back to the existing proton-only repair would remove it; not implemented.
* Directly calling the analysis functions in a plain session can hit the `pyspedas` 2.x
  `overplots_mpl` error; `scripts/run_quiescent_analysis.py` works around it.
* The ICME wake marker values in `brazil_analysis` are hard-coded.
