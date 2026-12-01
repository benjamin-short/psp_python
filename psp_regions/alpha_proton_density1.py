from __future__ import annotations

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import astropy.constants as const
import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pyspedas as pys
import pyspedas.projects.psp as psp
import pandas as pd

from .config import CONFIG
from . import utils
from .turbulence_utils import parse_encounter_spec, save_cross_heli_results_h5, plot_alfvenicity_comparison



# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------

DEFAULT_SAVE_DIR = Path("~/Desktop/results/alpha_proton").expanduser()
DEFAULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# SPAN-I L3 moments are *partial* FOV moments. Keep a generous but finite
# abundance window so leaked protons / empty alpha bins do not dominate.
ABUNDANCE_MAX = 0.25  # n_alpha / n_proton


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_quiescent_regions(enc: int) -> pd.DataFrame:
    """Load the quiescent region CSV for a given encounter."""
    base = Path(CONFIG.get('region_data_dir', '~/Desktop/Quiescent Region Connectivity/psp_regions/region_data/')).expanduser()
    csv_path = base / f'enc_{enc}_regions_raw.csv'
    return pd.read_csv(csv_path)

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


def apply_quiescent_mask(
    t: np.ndarray,
    enc: int,
    quiescent: bool,
) -> np.ndarray:
    """
    Optional quiescent-only mask using the same region tables as
    `norm_cross_heli2`. If quiescent is False, all times are kept.
    """
    if not quiescent:
        return np.ones(t.shape[0], dtype=bool)

    q_df = load_quiescent_regions(enc)
    q_starts = pys.time_float(q_df["start dates"].to_numpy())
    q_ends = pys.time_float(q_df["end dates"].to_numpy())
    mask = np.zeros(t.shape[0], dtype=bool)
    for start, end in zip(q_starts, q_ends):
        mask |= (t >= start) & (t <= end)
    return mask


# ---------------------------------------------------------------------------
# HDF5 I/O  (same "one file per encounter" idea as the cross-helicity saver)
# ---------------------------------------------------------------------------

def alpha_proton_h5_path(
    enc: int,
    rlim: Optional[float] = 35.0,
    quiescent: bool = False,
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
) -> Path:
    tag_r = f"rlim{int(rlim)}" if rlim is not None else "rall"
    tag_q = "quiescent" if quiescent else "all"
    return Path(save_dir) / f"enc{enc:02d}_alpha_proton_{tag_r}_{tag_q}.h5"


def save_alpha_proton_results_h5(
    enc: int,
    data: Dict[str, np.ndarray],
    trange: Optional[List[str]] = None,
    rlim: Optional[float] = 35.0,
    quiescent: bool = False,
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
) -> Path:
    path = alpha_proton_h5_path(enc, rlim=rlim, quiescent=quiescent, save_dir=save_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as f:
        f.attrs["encounter"] = int(enc)
        f.attrs["rlim"] = -1.0 if rlim is None else float(rlim)
        f.attrs["quiescent"] = bool(quiescent)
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
    quiescent: bool = False,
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
        path = alpha_proton_h5_path(i, rlim=rlim, quiescent=quiescent, save_dir=save_dir)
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
    quiescent: bool = False,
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
    quiescent : bool
        If True, keep only samples inside your quiescent-region tables.
    plot : bool
        Draw a 2-D histogram of abundance vs n_p for each encounter as it runs.
    """
    enc_list, _ = parse_encounter_spec(enc)
    if trange is not None:
        t0, tf = trange
        enc_list = [utils.encounter_check(t0)]

    for i in enc_list:
        print(f"Encounter {i}")
        if trange is None:
            t0, tf = utils.encounter_dates(i, rlim=rlim)
        print(t0, tf)

        t_p, n_p, n_a, r_s = load_spi_pair(t0, tf, last_version=last_version)
        q_mask = apply_quiescent_mask(t_p, i, quiescent=quiescent)
        paired = pair_valid_samples(
            t_p[q_mask],
            n_p[q_mask],
            n_a[q_mask],
            r_s[q_mask],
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
                quiescent=quiescent,
                save_dir=save_dir,
            )

        if plot and paired["n_p"].size:
            plot_na_vs_np(
                paired["n_p"],
                paired["n_a"],
                title=rf"Encounter {i}: $n_\alpha/n_p$ vs $n_p$",
            )


def plot_na_vs_np(
    n_p: np.ndarray,
    abundance: np.ndarray,
    title: str = r"$\alpha$ abundance vs proton density",
    bins: int = 800,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """2-D histogram of n_alpha versus n_proton."""
    x = np.asarray(n_p, dtype=float)
    y = np.asarray(abundance, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(7.5, 6.0))

    h = ax.hist2d(
        x,
        y,
        bins=bins,
        cmap="plasma",
        cmin=1,
        range=[[0,20],[0,0.25]]
    )
    cb = plt.colorbar(h[3], ax=ax, pad=0.02)
    cb.set_label("counts")
    ax.set_xlabel(r"$n_p$", fontsize=14)
    ax.set_ylabel(r"$n_\alpha$", fontsize=14)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.25)
    
    ax.set_xlim(0,20)
    ax.set_ylim(0,0.25)
    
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
    
    if created:
        plt.tight_layout()
        plt.show()
    return ax


def plot_saved_encounters(
    enc: Any = "all",
    rlim: float = 35,
    quiescent: bool = False,
    save_dir: Union[str, Path] = DEFAULT_SAVE_DIR,
    bins: int = 80,
) -> None:
    """Read the saved HDF5 files back and make one combined 2-D histogram."""
    stacked = load_many_encounters(
        enc=enc, rlim=rlim, quiescent=quiescent, save_dir=save_dir
    )

    enc_list, _ = parse_encounter_spec(enc)
    title = (
        rf"$n_\alpha$ vs $n_p$  |  enc {enc_list[0]}–{enc_list[-1]}"
        rf"  |  $r \leq {rlim}\,R_\odot$"
        + ("  |  quiescent" if quiescent else "")
    )
    
    r_s = stacked['r_s']*u.R_sun
    r_AU = r_s.to(u.au).value
    
    n_p_scale = stacked["n_p"]*r_AU**2
    n_a_scale = stacked["n_a"]*r_AU**2
    
    plot_na_vs_np(n_p_scale, n_a_scale, title=title, bins=bins)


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
    # Example:
    #   python alpha_proton_density.py
    # Then later:
    #   plot_saved_encounters(enc='all', rlim=35)
    run_alpha_proton_parallel(
        enc="all",
        max_workers=3,
        rlim=35,
        quiescent=True,
        plot=False,
    )
    print("okay!")
