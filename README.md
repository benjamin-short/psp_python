# psp_python

Parker Solar Probe (PSP) data download, view, and analysis code.

This repository is organized into packages (plus one legacy directory):

| Package | What it does | Docs |
|---|---|---|
| `psp_regions/` | Quiescent solar-wind region identification, cross helicity, and analysis plots | [psp_regions/USERS_GUIDE.md](psp_regions/USERS_GUIDE.md) |
| `pfss_mapping/` | PFSS models and spacecraft magnetic-connectivity mapping (PSP, Solar Orbiter, SWFO-L1/Solar-1, IMAP) | [pfss_mapping/README.md](pfss_mapping/README.md) |
| `psp_waves/` | Wave/epoch-study tooling (spectra, harmonic analysis, distributions) | [psp_waves/README.md](psp_waves/README.md) |
| `adapt/` | Legacy GONG/ADAPT magnetogram loader — **not packaged, broken under pyspedas 2.x** (`pyspedas.analysis.time_clip` is gone). Kept for reference only. | — |

## Requirements

- Python 3.13 (the tested/reference environment; see `psp_regions/USERS_GUIDE.md`)
- `pyspedas` 2.x (plus the other packages listed in `pyproject.toml`)

The `noaa` conda/miniforge environment (`~/miniforge3/envs/noaa`) is the reference
environment used so far.

## Setup

```bash
conda create -n noaa python=3.13   # or use an existing 3.13 env
conda activate noaa
pip install -e .                   # from the repository root
```

This installs the packages in editable mode along with their dependencies. For
`psp_waves`' wave-sorting helpers (`wave_sort`/`event_find`), install the optional
`waves` extra for OpenCV: `pip install -e ".[waves]"`. For lint tooling: `pip install -e ".[dev]"`.

`parkersolarwind` (used by `psp_regions`) is not on PyPI — install it from its
source repository (`pip install git+https://github.com/STBadman/ParkerSolarWind.git`).

### Environment variables

Never write credentials into repository files; set them in your shell profile or
conda env (`conda env config vars set 'PSP_FIELDS_ID'='...'`).

| Variable | Used for |
|---|---|
| `SPEDAS_DATA_DIR` | root of the local data cache (`$SPEDAS_DATA_DIR/psp`) |
| `PSP_DATA_DIR` | optional override for the data cache |
| `PSP_FIELDS_ID`, `PSP_FIELDS_PW` | FIELDS (magnetometer) server login |
| `PSP_SWEAP_ID_BERK`, `PSP_SWEAP_PW_BERK` | SWEAP (plasma) server login |
| `JSOC_EMAIL` | JSOC downloads (map tools); read at import time by `psp_regions` |
| `PSP_WAVES_OUTPUT_DIR` | `psp_waves` outputs (default `~/Desktop`) |
| `PSP_REGION_DATA_DIR` | folder of region CSVs read by `psp_regions` analysis tools |
| `PSP_BRAZIL_DATA_DIR` | folder for the saved Brazil plot data (default `~/Documents/BrazilPlots/`) |
| `PSP_FOOTPOINT_DIR` | folder of per-encounter PFSS footpoint pickles (`pfss_mapping`) |
| `PFSS_MAPPING_OUTPUT_DIR` | `pfss_mapping` outputs (default `~/Desktop`) |

**Required at import time:** `psp_regions` reads `PSP_FIELDS_ID`/`PSP_FIELDS_PW`,
`PSP_SWEAP_ID_BERK`/`PSP_SWEAP_PW_BERK` and `JSOC_EMAIL` at module import and raises
`KeyError` if any is missing. pyspedas itself falls back to the public SPDF server
when credentials are absent, but the package will not import without them.

## Quickstart

```python
import pyspedas
import pyspedas.projects.psp as psp
from pyspedas import tplot

fields_vars = psp.fields(trange=['2018-11-5', '2018-11-5/06:00'], datatype='mag_rtn', level='l2')
tplot('psp_fld_l2_mag_RTN')
```

More examples: https://pyspedas.readthedocs.io/en/latest/psp.html

## Using this repository

- **Quiescent regions**: see [psp_regions/USERS_GUIDE.md](psp_regions/USERS_GUIDE.md) — SPAN flags → region ID → cross helicity → analysis plots. Helper scripts live in `psp_regions/scripts/` and are only importable/runnable from the repository root (editable install), not from a built wheel. Encounter windows/perihelia/distances are defined for encounters 1–42 in `psp_regions/config.py`; the current radial region CSVs cover encounters 1–28.
- **PFSS models and spacecraft connectivity**: see [pfss_mapping/README.md](pfss_mapping/README.md) — `python -m pfss_mapping encounter 11` or `import pfss_mapping as pm`.
- **Wave / epoch studies**: see [psp_waves/README.md](psp_waves/README.md).

The repository no longer ships its own `psp` folder: data loading comes from the
installed pyspedas package (`pyspedas.projects.psp`).
