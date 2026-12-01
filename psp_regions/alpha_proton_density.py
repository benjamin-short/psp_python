"""
Alpha abundance vs proton density for PSP SPAN-I encounters.
Mirrors the encounter-loop / HDF5 / parallel pattern of `norm_cross_heli2`,
but only loads proton (sf00) and alpha (sf0a) L3 moments, pairs them on a
common time base, and writes per-encounter files for later 2-D histograms.
"""
from __future__ import annotations
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import astropy.constants as const
import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pyspedas as pys
import pandas as pd
from .config import CONFIG
from . import utils
from .turbulence_utils import parse_encounter_spec, save_cross_heli_results_h5, plot_alfvenicity_comparison
import pyspedas.projects.psp as psp

# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------
DEFAULT_SAVE_DIR = Path("~/Desktop/results/alpha_proton").expanduser()
DEFAULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# SPAN-I L3 moments are *partial* FOV moments. Keep a generous but finite
# abundance window so leaked protons / empty alpha bins do not dominate.
ABUNDANCE_MAX = 0.25  # n_alpha / n_proton

VALID_SELECTIONS = ("all", "quiescent", "non-quiescent")


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_quiescent_regions(enc: int) -> pd.DataFrame:
    """Load the quiescent region CSV for a given encounter."""
    base = Path(CONFIG.get('region_data_dir', '~/Desktop/Quiescent Region Connectivity/psp_regions/region_data/')).expanduser()
    csv_path = base / f'enc_{enc}_regions_raw.csv'
    return pd.read_csv(csv_path)


def normalize_selection(selection: str) -> str:
    """Map aliases onto one of: 'all', 'quiescent', 'non-quiescent'."""
    key = str(selection).strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "all": "all",
        "everything": "all",
        "full": "all",
        "quiescent": "quiescent",
        "quiet": "quiescent",
        "q": "quiescent",
        "non-quiescent": "non-quiescent",
        "nonquiescent": "non-quiescent",
        "nq": "non-quiescent",
    }
    if key not in aliases:
        raise ValueError(
            f"selection must be one of {VALID_SELECTIONS} (got {selection!r})"
        )
    return aliases[key]


def selection_tag(selection: str) -> str:
    """Filename-safe tag for the interval selection."""
    return {
        "all": "all",
        "quiescent": "quiescent",
        "non-quiescent": "nonquiescent",
    }[normalize_selection(selection)]


def _get_tplot(names: Sequence[str]):
    """Return the first existing pytplot variable from a list of candidates."""
    available = set(pys.tplot_names()) if hasattr(pys, "tplot_names") else None
    last_err = None
    for name in names:
        try:
            if available is not None and name not in available:
                continue
            return pys.get_data(name)
        except Exception as exc:
            last_err = exc
    raise KeyError(
        f"None of the tplot variables {list(names)} could be loaded"
        + (f" ({last_err})" if last_err else "")
    )


def _finite_positive(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    return np.isfinite(arr) & (arr > 0.0)


def load_spi_pair(
    t0: str,
    tf: str,
    last_version: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load proton (sf00) and alpha (sf0a) L3 moments for [t0, tf].
    Returns
    -------
    t_p, n_p, n_a_on_p, r_s
        Proton times (unix seconds), proton density [cm^-3], alpha density
        interpolated onto the proton time base [cm^-3], heliocentric distance
        in solar radii.
    """
    # Suffixes keep the two DENS variables from colliding in pytplot.
    psp.spi(
        trange=[t0, tf],
        level="L3",
        datatype="spi_sf00_l3_mom",
        last_version=last_version,
        time_clip=True,
        suffix="_p", no_update=True)
    psp.spi(
        trange=[t0, tf],
        level="L3",
        datatype="spi_sf0a_l3_mom",
        last_version=last_version,
        time_clip=True,
        suffix="_a", no_update=True)
    dens_p = _get_tplot(["psp_spi_DENS_p", "psp_spi_DENS"])
    t_p = np.asarray(dens_p[0], dtype=float)
    n_p = np.asarray(dens_p[1], dtype=float)
    dens_a = _get_tplot(["psp_spi_DENS_a"])
    t_a = np.asarray(dens_a[0], dtype=float)
    n_a = np.asarray(dens_a[1], dtype=float)
    # SUN_DIST lives on the proton product in your existing pipeline.
    try:
        pos = _get_tplot(["psp_spi_SUN_DIST_p", "psp_spi_SUN_DIST"])
        r_km = np.asarray(pos[1], dtype=float)
        r_s = r_km / const.R_sun.to(u.km).value
        if r_s.shape[0] != t_p.shape[0]:
            r_s = np.interp(t_p, np.asarray(pos[0], dtype=float), r_s)
    except KeyError:
        r_s = np.full_like(t_p, np.nan)
    # Alpha cadence is often coarser (esp. early encounters). Pair on protons.
    n_a_on_p = np.interp(t_p, t_a, n_a, left=np.nan, right=np.nan)
    return t_p, n_p, n_a_on_p, r_s


def pair_valid_samples(
    t: np.ndarray,
    n_p: np.ndarray,
    n_a: np.ndarray,
    r_s: np.ndarray,
    rlim: Optional[float] = 35.0,
    abundance_max: float = ABUNDANCE_MAX,
) -> Dict[str, np.ndarray]:
    """Apply basic quality cuts and return aligned arrays ready to save."""
    valid = _finite_positive(n_p) & _finite_positive(n_a) & np.isfinite(t)
    if rlim is not None:
        valid &= np.isfinite(r_s) & (r_s <= rlim)
    abundance = np.full_like(n_p, np.nan, dtype=float)
    abundance[valid] = n_a[valid] / n_p[valid]
    valid &= np.isfinite(abundance) & (abundance > 0.0) & (abundance <= abundance_max)
    return {
        "time": t[valid],
        "n_p": n_p[valid],
        "n_a": n_a[valid],
        "abundance": abundance[valid],
        "r_s": r_s[valid],
    }


def quiescent_interval_mask(t: np.ndarray, enc: int) -> np.ndarray:
    """True where t falls inside a tabulated quiescent interval."""
    q_df = load_quiescent_regions(enc)
    q_starts = pys.time_float(q_df["start dates"].to_numpy())
    q_ends = pys.time_float(q_df["end dates"].to_numpy())
    mask = np.zeros(t.shape[0], dtype=bool)
    for start, end in zip(q_starts, q_ends):
        mask |= (t >= start) & (t <= end)
    return mask


def apply_selection_mask(
    t: np.ndarray,
    enc: int,
    selection: str = "all",
) -> np.ndarray:
    """
    Keep times according to selection:
      'all'            – every timestamp
      'quiescent'      – only tabulated quiet intervals
      'non-quiescent'  – everything except those quiet intervals
    """
    selection = normalize_selection(selection)
    if selection == "all":
        return np.ones(t.shape[0], dtype=bool)
    q_mask = quiescent_interval_mask(t, enc)
    if selection == "quiescent":
        return q_mask
    return ~q_mask


# ---------------------------------------------------------------------------
# HDF5 I/O  (same "one file per encounter" idea as the cross-helicity saver)
# ---------------------------------------------------------------------------
def alpha_proton_h5_path(
    enc: int,
    rlim: Optional[float] = 35.0,
    selection: str = "all",
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
) -> Path:
    tag_r = f"rlim{int(rlim)}" if rlim is not None else "rall"
    tag_q = selection_tag(selection)
    return Path(save_dir) / f"enc{enc:02d}_alpha_proton_{tag_r}_{tag_q}.h5"


def save_alpha_proton_results_h5(
    enc: int,
    data: Dict[str, np.ndarray],
    trange: Optional[List[str]] = None,
    rlim: Optional[float] = 35.0,
    selection: str = "all",
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
) -> Path:
    selection = normalize_selection(selection)
    path = alpha_proton_h5_path(enc, rlim=rlim, selection=selection, save_dir=save_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["encounter"] = int(enc)
        f.attrs["rlim"] = -1.0 if rlim is None else float(rlim)
        f.attrs["selection"] = selection
        f.attrs["n_samples"] = int(data["n_p"].size)
        if trange is not None:
            f.attrs["t0"] = str(trange[0])
            f.attrs["tf"] = str(trange[1])
        for key in ("time", "n_p", "n_a", "abundance", "r_s"):
            f.create_dataset(key, data=np.asarray(data[key]), compression="gzip")
        f["n_p"].attrs["units"] = "cm^-3"
        f["n_a"].attrs["units"] = "cm^-3"
        f["abundance"].attrs["description"] = "n_alpha / n_proton"
        f["r_s"].attrs["units"] = "R_sun"
        f["time"].attrs["units"] = "unix seconds"
    print(f"  saved {data['n_p'].size} samples -> {path}")
    return path


def load_alpha_proton_results_h5(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    path = Path(path)
    with h5py.File(path, "r") as f:
        out = {key: f[key][()] for key in f.keys()}
        out["attrs"] = dict(f.attrs)
    return out


def load_many_encounters(
    enc: Any = "all",
    rlim: Optional[float] = 35.0,
    selection: str = "all",
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
) -> Dict[str, np.ndarray]:
    """Stack saved encounter files into one set of arrays for a histogram."""
    enc_list, _ = parse_encounter_spec(enc)
    chunks: Dict[str, List[np.ndarray]] = {
        "time": [],
        "n_p": [],
        "n_a": [],
        "abundance": [],
        "r_s": [],
        "enc": [],
    }
    missing = []
    for i in enc_list:
        path = alpha_proton_h5_path(i, rlim=rlim, selection=selection, save_dir=save_dir)
        if not path.exists():
            missing.append(i)
            continue
        data = load_alpha_proton_results_h5(path)
        for key in ("time", "n_p", "n_a", "abundance", "r_s"):
            chunks[key].append(np.asarray(data[key]))
        chunks["enc"].append(np.full(data["n_p"].shape[0], i, dtype=int))
    if missing:
        print(f"Missing saved files for encounters: {missing}")
    if not chunks["n_p"]:
        raise FileNotFoundError("No saved alpha/proton files found for the requested encounters.")
    return {key: np.concatenate(vals) for key, vals in chunks.items()}


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def alpha_proton_densities(
    enc: Any = "all",
    trange: Optional[List[str]] = None,
    rlim: float = 35,
    save: bool = True,
    selection: str = "all",
    plot: bool = False,
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
    last_version: bool = True,
) -> None:
    """
    Pair SPAN-I proton and alpha densities for one or more encounters and
    optionally write per-encounter HDF5 files.
    Parameters
    ----------
    enc : 'all', list, or single int
        Encounter specification, same convention as `norm_cross_heli2`.
    trange : optional [t0, tf]
        If given, overrides `utils.encounter_dates` and forces a single encounter.
    rlim : float
        Keep samples with r <= rlim (solar radii).
    save : bool
        Write one HDF5 file per encounter.
    selection : {'all', 'quiescent', 'non-quiescent'}
        Which times to keep.
    plot : bool
        Draw a 2-D histogram of n_a vs n_p for each encounter as it runs.
    """
    selection = normalize_selection(selection)
    enc_list, _ = parse_encounter_spec(enc)
    if trange is not None:
        t0, tf = trange
        enc_list = [utils.encounter_check(t0)]
    for i in enc_list:
        print(f"Encounter {i}  [{selection}]")
        if trange is None:
            t0, tf = utils.encounter_dates(i, rlim=rlim)
        print(t0, tf)
        t_p, n_p, n_a, r_s = load_spi_pair(t0, tf, last_version=last_version)
        keep = apply_selection_mask(t_p, i, selection=selection)
        paired = pair_valid_samples(
            t_p[keep],
            n_p[keep],
            n_a[keep],
            r_s[keep],
            rlim=rlim,
        )
        print(
            f"  {paired['n_p'].size} valid paired samples "
            f"(median A_He = {np.nanmedian(paired['abundance'])*100:.2f}%)"
        )
        if save:
            save_alpha_proton_results_h5(
                enc=i,
                data=paired,
                trange=trange,
                rlim=rlim,
                selection=selection,
                save_dir=save_dir,
            )
        if plot and paired["n_p"].size:
            plot_na_vs_np(
                paired["n_p"],
                paired["n_a"],
                title=rf"Encounter {i} ({selection}): $n_\alpha$ vs $n_p$",
            )

def plot_na_vs_np(
    n_p: np.ndarray,
    n_a: np.ndarray,
    title: str = r"$\alpha$ abundance vs proton density",
    bins: int = 800,
    ax: Optional[plt.Axes] = None,
    norm: str = "probability",   # "counts", "max", "density", "probability", "column", "log"
) -> plt.Axes:
    """2-D histogram of n_alpha versus n_proton."""
    x = np.asarray(n_p, dtype=float)
    y = np.asarray(n_a, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(7.5, 6.0))

    hist_range = [[0, 20], [0, 0.25]]

    # Always build the raw count histogram first
    H_counts, xedges, yedges = np.histogram2d(x, y, bins=bins, range=hist_range)

    # --- mode of the (raw) histogram ---
    if H_counts.size and H_counts.max() > 0:
        i_max, j_max = np.unravel_index(np.argmax(H_counts), H_counts.shape)
        n_p_mode = 0.5 * (xedges[i_max] + xedges[i_max + 1])
        n_a_mode = 0.5 * (yedges[j_max] + yedges[j_max + 1])
        mode_counts = H_counts[i_max, j_max]
        print(
            f"[mode] peak bin counts = {mode_counts:.0f}  "
            f"at n_p ≈ {n_p_mode:.4g}, n_a ≈ {n_a_mode:.4g}  "
            f"(A_He ≈ {n_a_mode / n_p_mode:.4g})"
        )
    else:
        print("[mode] histogram is empty")

    # Display array (normalized as requested)
    H = H_counts.astype(float)

    if norm == "max":
        peak = H.max()
        if peak > 0:
            H = H / peak
        cbar_label = r"counts / max"
        pcm = ax.pcolormesh(
            xedges, yedges, H.T,
            cmap="plasma", shading="auto",
            vmin=0.0, vmax=1.0,
        )
        h = (H, xedges, yedges, pcm)

    elif norm == "density":
        # PDF: ∬ H dx dy = 1
        dx = np.diff(xedges)
        dy = np.diff(yedges)
        area = np.outer(dx, dy)
        total = H.sum()
        if total > 0:
            H = H / (total * area)
        cbar_label = r"probability density"
        pcm = ax.pcolormesh(xedges, yedges, H.T, cmap="plasma", shading="auto")
        h = (H, xedges, yedges, pcm)

    elif norm == "probability":
        total = H.sum()
        if total > 0:
            H = H / total
        cbar_label = "fraction of samples"
        pcm = ax.pcolormesh(xedges, yedges, H.T, cmap="plasma", shading="auto")
        h = (H, xedges, yedges, pcm)

    elif norm == "column":
        col_sum = H.sum(axis=1, keepdims=True)
        H = np.divide(H, col_sum, out=np.zeros_like(H), where=col_sum > 0)
        H[H == 0] = np.nan
        cbar_label = r"$P(n_\alpha \mid n_p)$"
        pcm = ax.pcolormesh(xedges, yedges, H.T, cmap="plasma", shading="auto")
        h = (H, xedges, yedges, pcm)
    
    elif norm == "column_max":
        col_max = H.max(axis=1, keepdims=True)
        H = np.divide(H, col_max, out=np.zeros_like(H), where=col_max > 0)
        H[H == 0] = np.nan
        cbar_label = r"counts / max$(n_p)$"
        pcm = ax.pcolormesh(xedges, yedges, H.T, cmap="plasma", shading="auto")
        h = (H, xedges, yedges, pcm)

    elif norm == "log":
        H[H == 0] = np.nan
        pcm = ax.pcolormesh(
            xedges, yedges, H.T,
            cmap="plasma", shading="auto",
            norm=mcolors.LogNorm(),
        )
        h = (H, xedges, yedges, pcm)
        cbar_label = "counts"

    else:  # "counts"
        pcm = ax.pcolormesh(xedges, yedges, H.T, cmap="plasma", shading="auto")
        h = (H, xedges, yedges, pcm)
        cbar_label = "counts"

    cb = plt.colorbar(h[3], ax=ax, pad=0.02)
    cb.set_label(cbar_label)
    ax.set_xlabel(r"$n_p$", fontsize=14)
    ax.set_ylabel(r"$n_\alpha$", fontsize=14)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 0.25)

    n_p_line = np.linspace(0, 20, 200)
    ax.plot(
        n_p_line, 0.015 * n_p_line,
        color="white", lw=1.8, ls="--",
        label=r"$n_\alpha / n_p = 0.015$",
    )
    ax.plot(
        n_p_line, 0.045 * n_p_line,
        color="white", lw=1.8, ls="-",
        label=r"$n_\alpha / n_p = 0.045$",
    )
    ax.legend(loc="upper right", fontsize=11, framealpha=0.8)

    if created:
        plt.tight_layout()
        plt.show()
    return ax


def plot_saved_encounters(
    enc: Any = "all",
    rlim: float = 35,
    selection: str = "all",
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
    bins: int = 80,
    norm: str = 'probability'
) -> None:
    """Read the saved HDF5 files back and make one combined 2-D histogram."""
    selection = normalize_selection(selection)
    stacked = load_many_encounters(
        enc=enc, rlim=rlim, selection=selection, save_dir=save_dir
    )
    enc_list, _ = parse_encounter_spec(enc)
    title = (
        rf"$n_\alpha$ vs $n_p$  |  enc {enc_list[0]}–{enc_list[-1]}"
        rf"  |  $r \leq {rlim}\,R_\odot$"
        rf"  |  {selection}"
    )

    r_s = stacked['r_s'] * u.R_sun
    r_AU = r_s.to(u.au).value

    n_p_scale = stacked["n_p"] * r_AU**2
    n_a_scale = stacked["n_a"] * r_AU**2

    plot_na_vs_np(n_p_scale, n_a_scale, title=title, bins=bins, norm=norm)


# ---------------------------------------------------------------------------
# Parallel driver (same structure as run_norm_cross_heli_parallel)
# ---------------------------------------------------------------------------
def _run_single_encounter(enc_num: int, kwargs: dict) -> None:
    alpha_proton_densities(enc=enc_num, trange=None, save=True, **kwargs)


def run_alpha_proton_parallel(
    enc: Any = "all",
    max_workers: int = 8,
    verbose: bool = True,
    **kwargs,
) -> Dict[int, str]:
    """
    Run `alpha_proton_densities` in parallel. Each encounter writes its own .h5.
    """
    enc_list, _ = parse_encounter_spec(enc)
    if verbose:
        print(
            f"Running alpha_proton_densities on {len(enc_list)} encounters "
            f"using up to {max_workers} workers..."
        )
    results: Dict[int, str] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_enc = {
            executor.submit(_run_single_encounter, i, kwargs): i
            for i in enc_list
        }
        for future in as_completed(future_to_enc):
            enc_num = future_to_enc[future]
            try:
                future.result()
                results[enc_num] = "success"
                if verbose:
                    print(f"  ✓ Encounter {enc_num} completed successfully")
            except Exception as e:
                error_msg = f"{type(e).__name__}: {str(e)}"
                results[enc_num] = error_msg
                if verbose:
                    print(f"  ✗ Encounter {enc_num} failed: {error_msg}")
                    traceback.print_exc()
    if verbose:
        n_success = sum(1 for v in results.values() if v == "success")
        print(f"\nFinished: {n_success}/{len(enc_list)} encounters succeeded.")
    return results


if __name__ == "__main__":
    # Three separate runs, three file tags:
    #   encXX_alpha_proton_rlim35_all.h5
    #   encXX_alpha_proton_rlim35_quiescent.h5
    #   encXX_alpha_proton_rlim35_nonquiescent.h5

    # run_alpha_proton_parallel(
    #     enc="all",
    #     max_workers=5,
    #     rlim=35,
    #     selection="non-quiescent",
    #     plot=False,
    # )
    
    # run_alpha_proton_parallel(
    #     enc="all",
    #     max_workers=5,
    #     rlim=35,
    #     selection="non-quiescent",
    #     plot=False,
    # )
    
    print("okay!")
