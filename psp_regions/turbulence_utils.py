from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as const
from scipy.stats import chisquare
from datetime import datetime
import utils as utils

import h5py
import json

def parse_encounter_spec(enc: Any) -> Tuple[List[int], str]:
    """Normalize encounter specification and return (list_of_encs, title_modifier)."""
    if enc == 'all':
        return list(range(1, 24)), 'for All Encounters'
    elif enc == 'no 13':
        encs = list(range(1, 13)) + list(range(14, 24))
        return encs, 'for All Encounters, no 13'
    elif enc == 'no 1':
        return list(range(2, 25)), 'for All Encounters, no 1'
    elif enc == 'ervin2024':
        return list(range(4, 13)) + list(range(14, 15)), 'for Encounters {enc[0]} thru {enc[-1]}'
    elif isinstance(enc, (int, str)):
        e = int(enc)
        return [e], f'for Encounter {e}'
    else:
        return list(enc), f'for Encounters {enc[0]} thru {enc[-1]}'

def save_cross_heli_results_h5(
    enc: Optional[int],
    trange: Optional[List[str]],
    q_cross_heli: List[float],
    q_residual: List[float],
    q_rs: List[float],
    q_t_scale: List[float],
    non_q_cross_heli: List[float],
    non_q_residual: List[float],
    nq_rs: List[float],
    save_dir: str = "~/Desktop/Cross_Heli_Results/",
    filename_prefix: str = "cross_heli",
    header: Optional[Dict[str, Any]] = None,
    tau: float = 30,
    rlim: float = 35,
) -> Path:
    
    """
    Save cross helicity results to HDF5 with a rich JSON header for provenance.
    """
    save_dir = Path(save_dir).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)

    # === Filename logic ===
    if trange is not None:
        t0_clean = trange[0].replace("/", "_").replace(":", "-")
        tf_clean = trange[1].replace("/", "_").replace(":", "-")
        base_name = f"{filename_prefix}_trange_{t0_clean}_to_{tf_clean}"
        run_name = f"trange_{t0_clean}"
    else:
        base_name = f"{filename_prefix}_enc_{enc}"
        run_name = f"enc_{enc}"

    filepath = save_dir / f"{base_name}.h5"
    # breakpoint()
    # === Build default header ===
    default_header = {
        "created": datetime.now().isoformat(),
        "enc": enc,
        "trange": trange,
        "parameters": {
            "tau": tau.value,
            "rlim": rlim,
            "quiescent_mode": True,
        },
        "n_quiescent_samples": len(q_cross_heli),
        "n_non_quiescent_samples": len(non_q_cross_heli),
        "description": "Normalized cross helicity (σ_c) and residual energy in quiescent vs non-quiescent solar wind intervals from PSP data.",
        "code_version": "psp_regions v0.2 (refactored July 2026)",
        "author": "Benjamin Short",
    }

    if header:
        default_header.update(header)  # allow user to override/add fields

    with h5py.File(filepath, "w") as f:
        grp = f.create_group(run_name)

        # Store data arrays
        grp.create_dataset("q_cross_heli", data=np.array(q_cross_heli, dtype=float), compression="gzip")
        grp.create_dataset("q_residual",   data=np.array(q_residual, dtype=float),   compression="gzip")
        grp.create_dataset("q_rs",         data=np.array(q_rs, dtype=float),         compression="gzip")
        grp.create_dataset("q_t_scale",    data=np.array(q_t_scale, dtype=float),    compression="gzip")
        grp.create_dataset("non_q_cross_heli", data=np.array(non_q_cross_heli, dtype=float), compression="gzip")
        grp.create_dataset("non_q_residual",   data=np.array(non_q_residual, dtype=float),   compression="gzip")
        grp.create_dataset("nq_rs",            data=np.array(nq_rs, dtype=float),            compression="gzip")

        # === Store header as JSON string (very flexible) ===
        grp.attrs["header"] = json.dumps(default_header, indent=2)

        # Also store a few key values as native HDF5 attributes for quick access
        grp.attrs["enc"] = enc if enc is not None else -1
        grp.attrs["created"] = default_header["created"]
        grp.attrs["n_quiescent"] = len(q_cross_heli)

    print(f"Saved HDF5 with header → {filepath}")
    return filepath

def load_cross_heli_results_h5(filepath: str) -> Dict[str, Any]:
    """Load HDF5 file and return data + parsed header as a dictionary."""
    filepath = Path(filepath)
    with h5py.File(filepath, "r") as f:
        run_name = list(f.keys())[0]
        grp = f[run_name]

        data = {key: grp[key][:] for key in grp.keys()}

        # Parse header
        if "header" in grp.attrs:
            data["header"] = json.loads(grp.attrs["header"])
        else:
            data["header"] = {}

        # Also expose top-level attributes
        data["attrs"] = {k: v for k, v in grp.attrs.items() if k != "header"}

    return data

def plot_cross_heli_histograms(
    h5_paths: Union[str, Path, List[Union[str, Path]]],
    rlims: List[int] = [35, 25, 15],
    bins: Optional[np.ndarray] = None,
    use_abs: bool = False,
    save_figs: bool = False,
    fig_dir: str = "./figures/",
    show: bool = True,
    title_suffix: str = ""
) -> dict:
    """
    Load cross-helicity results from saved .h5 files and generate the full set of
    radial-binned histograms + statistical tests.

    Parameters
    ----------
    h5_paths : str, Path, or list of them
        Path(s) to .h5 file(s) created by save_cross_heli_results_h5().
        Can be a single file, list of files, or a directory (will glob *.h5).
    rlims : list of int
        Radial distance limits (in Rs) to make separate histogram panels for.
    use_abs : bool
        If True, plot |σ_c| instead of signed σ_c.
    save_figs : bool
        If True, save figures to fig_dir instead of (or in addition to) showing.
    fig_dir : str
        Directory to save figures into.
    show : bool
        Whether to call plt.show().
    title_suffix : str
        Extra text to append to figure titles (useful when comparing runs).

    Returns
    -------
    dict with keys: 'q_cross', 'non_q_cross', 'q_rs', 'nq_rs', 'stats'
    """

    if isinstance(h5_paths, (list, tuple)):
        h5_paths = [Path(p).expanduser() for p in h5_paths]
    elif isinstance(h5_paths, (str, Path)):
        p = Path(h5_paths).expanduser()
        if p.is_dir():
            h5_paths = list(p.glob("*.h5"))
        else:
            h5_paths = [p]
    else:
        raise TypeError("h5_paths must be a path, list of paths, or directory")

    if len(h5_paths) == 0:
        raise FileNotFoundError("No .h5 files found in the provided path(s).")

    q_cross_all, non_q_cross_all = [], []
    q_residual_all, non_q_residual_all = [], []
    q_rs_all, nq_rs_all = [], []

    for p in h5_paths:
        p = Path(p)
        with h5py.File(p, "r") as f:
            run_name = list(f.keys())[0]
            grp = f[run_name]

            q_cross_all.append(grp["q_cross_heli"][:])
            non_q_cross_all.append(grp["non_q_cross_heli"][:])
            q_residual_all.append(grp["q_residual"][:])
            non_q_residual_all.append(grp["non_q_residual"][:])
            q_rs_all.append(grp["q_rs"][:])
            nq_rs_all.append(grp["nq_rs"][:])

    q_cross = np.concatenate(q_cross_all)
    non_q_cross = np.concatenate(non_q_cross_all)
    q_res = np.concatenate(q_residual_all)
    non_q_res = np.concatenate(non_q_residual_all)
    q_rs = np.concatenate(q_rs_all)
    nq_rs = np.concatenate(nq_rs_all)

    if use_abs:
        q_cross = np.abs(q_cross)
        non_q_cross = np.abs(non_q_cross)
        xlabel = r"$|\sigma_c|$"
    else:
        xlabel = r"$\sigma_c$"

    if bins is None:
        bins = np.linspace(-1, 1, 60) if not use_abs else np.linspace(0, 1, 30)

    # === Prepare output container ===
    results = {
        "q_cross": q_cross,
        "non_q_cross": non_q_cross,
        "q_res": q_res,
        "non_q_res": non_q_res,
        "q_rs": q_rs,
        "nq_rs": nq_rs,
        "stats": {}
    }

    print(f"Loaded {len(q_cross)} quiescent and {len(non_q_cross)} non-quiescent samples "
          f"from {len(h5_paths)} file(s)")
    

    for j, rs_lim in enumerate(rlims):
        # rs_lim = 35
        q_mask = q_rs < rs_lim
        nq_mask = nq_rs < rs_lim
    
        q_data = q_cross[q_mask]
        nq_data = non_q_cross[nq_mask]
        
        q_mean = np.round(np.nanmean(q_data),3)
        q_median = np.round(np.nanmedian(q_data),3)
        q_std = np.round(np.nanstd(q_data),3)
        
        nq_mean = np.round(np.nanmean(nq_data),3)
        nq_median = np.round(np.nanmedian(nq_data),3)
        nq_std = np.round(np.nanstd(nq_data),3)
        
        print()
        print(f"========={rs_lim} Rs==========")
        print(f"Average quiescent $\sigma_c$ {q_mean}±{q_std}, average non-quiescent $\sigma_c$ {nq_mean}±{nq_std}.")
        print(f"Median quiescent $\sigma_c$ {q_median}, median non-quiescent $\sigma_c$ {nq_median}.")
    
    # === Figure 1: 3-panel radial binned histograms ===
    fig1, axs_arr = plt.subplots(3, 1, figsize=(25, 30), sharex=True)

    hist2_0 = None

    for j, rs_lim in enumerate(rlims):
        ax = axs_arr[j]

        q_mask = q_rs < rs_lim
        nq_mask = nq_rs < rs_lim

        q_data = q_cross[q_mask]
        nq_data = non_q_cross[nq_mask]

        q_res_data = q_res[q_mask]
        nq_res_data = non_q_res[nq_mask]

        num_q = np.sum(~np.isnan(q_data))
        num_nq = np.sum(~np.isnan(nq_data))

        hist1, _ = np.histogram(nq_data, bins=bins)
        hist2, _ = np.histogram(q_data, bins=bins)

        if j == 0:
            hist2_0 = np.array(hist2)

        hist1_norm = hist1 / np.sum(hist1) if np.sum(hist1) > 0 else hist1
        hist2_norm = hist2 / np.sum(hist2) if np.sum(hist2) > 0 else hist2

        error1 = np.sqrt(hist1) / np.sum(hist1) if np.sum(hist1) > 0 else np.zeros_like(hist1)
        error2 = np.sqrt(hist2) / np.sum(hist2) if np.sum(hist2) > 0 else np.zeros_like(hist2)

        ax.bar(bins[:-1], hist1_norm, width=np.diff(bins), align='center',
               alpha=0.5, label='Non-Quiescent Solar Wind', edgecolor='black')
        ax.bar(bins[:-1], hist2_norm, width=np.diff(bins), align='center',
               alpha=0.5, label='Quiescent Solar Wind', edgecolor='black')
        ax.errorbar(bins[:-1], hist1_norm, yerr=error1, fmt='none', color='k', capsize=3)
        ax.errorbar(bins[:-1], hist2_norm, yerr=error2, fmt='none', color='k', capsize=3)

        ax.tick_params(axis='both', which='major', labelsize=34)
        if j == 0:
            ax.set_title(f"Normalized Cross Helicity Histograms{title_suffix}", fontsize=38)
            ax.legend(fontsize=30, loc='upper right', markerscale=5)

        ax.set_ylabel('Normalized Counts', fontsize=38)
        if j == 2:
            ax.set_xlabel(xlabel, fontsize=38)

        ax.set_ylim(0, 0.26)
        ax.text(-1.07 if not use_abs else 0.02, 0.14, f'Quiescent τ: {num_q}', fontsize=35)
        ax.text(-1.07 if not use_abs else 0.02, 0.125, f'Non-quiescent τ: {num_nq}', fontsize=35)
        ax.text(-1.07 if not use_abs else 0.02, 0.10, f'Radial Distance: <{rs_lim} $R_\\odot$', fontsize=35)


        results["stats"][f"rlim_{rs_lim}"] = {
            "n_quiescent": num_q,
            "n_non_quiescent": num_nq
        }

    fig1.subplots_adjust(hspace=0.03)
    if save_figs:
        Path(fig_dir).mkdir(parents=True, exist_ok=True)
        fig1.savefig(Path(fig_dir) / f"cross_heli_histograms{title_suffix.replace(' ', '_')}.png", dpi=150, bbox_inches='tight')
    if show:
        plt.show()


    # # === Figure 2: Alfvenicity Distribution (<35 Rs) ===
    # fig2, ax = plt.subplots(1, 1, figsize=(25, 25))
    # circle = plt.Circle((0,0),radius=1.0,fill=False, color='black', ls='--',linewidth=1)
    
    # q_mask = q_rs < 35
    # nq_mask = nq_rs < 35

    # q_data = q_cross[q_mask]
    # nq_data = non_q_cross[nq_mask]

    # q_res_data = q_res[q_mask]
    # nq_res_data = non_q_res[nq_mask]

    # num_q = np.sum(~np.isnan(q_data))
    # num_nq = np.sum(~np.isnan(nq_data))
    
    # ax.add_patch(circle)
    
    # ax.scatter(nq_data, nq_res_data, alpha=0.5,label='<35 $R_\\odot$ distribution', edgecolor='black', color='tab:blue')
    # ax.scatter(q_data, q_res_data, alpha=0.5,label='<35 $R_\\odot$ distribution', edgecolor='black', color='tab:orange')
    
    
    
    
    
    # ax.set_ylim(-1,1)
    # ax.set_xlim(-1,1)


    # if save_figs:
    #     fig2.savefig(Path(fig_dir) / f"stat_test_null{title_suffix.replace(' ', '_')}.png", dpi=150, bbox_inches='tight')
    # if show:
    #     plt.show()

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    
    q_mask = q_rs < 35
    nq_mask = nq_rs < 35
    
    q_data = q_cross[q_mask]
    q_res_data = q_res[q_mask]
    
    nq_data = non_q_cross[nq_mask]
    nq_res_data = non_q_res[nq_mask]
    
    # Remove NaNs
    q_valid = ~np.isnan(q_data) & ~np.isnan(q_res_data)
    nq_valid = ~np.isnan(nq_data) & ~np.isnan(nq_res_data)
    
    # Non-Q histogram
    h1 = ax1.hist2d(
        nq_data[nq_valid],
        nq_res_data[nq_valid],
        bins=50,
        range=[[-1, 1], [-1, 1]],
        cmap='Blues'
    )
    
    # Q histogram
    h2 = ax2.hist2d(
        q_data[q_valid],
        q_res_data[q_valid],
        bins=50,
        range=[[-1, 1], [-1, 1]],
        cmap='Oranges'
    )
    
    
    for ax in (ax1, ax2):
        ax.tick_params(axis='both', labelsize=18)
        ax.set_xlabel('$\sigma_c$',fontsize=22)
        ax.axvline(0.7, color='grey', linestyle='--', linewidth=1)
        ax.axvline(-0.7, color='grey', linestyle='--', linewidth=1)
    
    ax1.set_ylabel('$\sigma_r$',fontsize=22)
    ax1.set_title('Non-Quiescent',fontsize=22)
    ax2.set_title('Quiescent',fontsize=22)
    
    for ax in (ax1, ax2):
        circle = plt.Circle(
            (0, 0), 1.0,
            fill=False,
            color='black',
            ls='--'
        )
        ax.add_patch(circle)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)


    return results

def plot_alfvenicity_comparison(
    dens_t: np.ndarray,
    Br_d: Any,
    B_mag_d: Any,
    V_fluc: Any,
    B_va_fluc: Any,
    Br_sign_vec: Any,
    win: float = 1200,           # default = 20 minutes in seconds
    title: str = "Comparison of Alfvénicity Metrics\nErvin 2024 (20-min avg) vs Shi 2022"
) -> None:
    """
    Generate the 3-panel diagnostic plot comparing different Alfvénicity metrics
    (Ervin 2024 style vs Shi 2022) for a single time range.
    
    This replaces the long inline diagnostic code inside norm_cross_heli2.
    """

    # Recompute z+, z- (in case they weren't passed)
    z_plus, z_min = utils.calc_elsasser_variables(V_fluc, B_va_fluc, Br_sign_vec)

    z_dot = np.sum(z_plus * z_min, axis=1)

    z_plus_abs = np.sqrt(np.abs(np.sum(z_plus**2, axis=1)))
    z_min_abs  = np.sqrt(np.abs(np.sum(z_min**2, axis=1)))

    E_plus_raw = z_plus_abs**2
    E_min_raw  = z_min_abs**2

    cross_numerator_raw = E_plus_raw - E_min_raw
    cross_denom_raw     = E_plus_raw + E_min_raw

    vdotb_raw = np.sum(V_fluc * B_va_fluc, axis=1)

    V_fluc_mag     = np.linalg.norm(V_fluc, axis=1)
    B_va_fluc_mag  = np.linalg.norm(B_va_fluc, axis=1)

    rho_vb_cont = np.abs(cross_numerator_raw / 4) / (V_fluc_mag * B_va_fluc_mag)

    time_dt = pd.to_datetime(dens_t, unit='s')

    # --- Window averages (Ervin 2024 style - 20 min non-overlapping) ---
    E_plus_av = utils.compute_window_averages(E_plus_raw, dens_t, win, unit='s')
    E_min_av  = utils.compute_window_averages(E_min_raw,  dens_t, win, unit='s')

    time_av = time_dt[E_plus_av['center_indices'].astype(int)]

    cross_numerator_av = E_plus_av['averages'] - E_min_av['averages']
    cross_denom_av     = E_plus_av['averages'] + E_min_av['averages']
    sigma_c_av = cross_numerator_av / cross_denom_av

    # Chen/Shi style ρ_VB (20-min sliding average, no overlap)
    vdotb_av     = utils.sliding_average_time(vdotb_raw.value, dens_t, win, overlap_percentage=0, unit='s')
    V_B_mag_av   = utils.sliding_average_time(V_fluc_mag.value * B_va_fluc_mag.value, dens_t, win, overlap_percentage=0, unit='s')
    rho_vb_av    = np.abs(vdotb_av['averages'] / V_B_mag_av['averages'])

    # --- Continuous versions ---
    sigma_c = np.abs(-cross_numerator_raw / cross_denom_raw)

    # ============================================================
    # PLOTTING
    # ============================================================
    fig, axs = plt.subplots(3, 1, figsize=(18, 14), sharex=True)
    fig.suptitle(title, fontsize=16, fontweight='bold')

    # Panel 0: Magnetic field
    axs[0].plot(time_dt, Br_d, label=r'$B_r$', color='tab:blue', lw=1)
    axs[0].plot(time_dt, B_mag_d, label=r'$|B|$', color='black', lw=1)
    axs[0].set_ylabel('Magnetic Field', fontsize=22)
    axs[0].legend(loc='upper right', fontsize=16)
    axs[0].grid(True, alpha=0.3)

    # Panel 1: Cross helicity (Ervin 2024)
    axs[1].plot(time_dt, sigma_c,
                label=r'Continuous $\sigma_c$ (diagnostic)',
                color='tab:purple', lw=0.8, alpha=0.7)
    axs[1].plot(time_av, sigma_c_av,
                label=r'Ervin 2024: 20-min avg on $E^\pm$   $\sigma_C = \frac{\langle E^+ \rangle - \langle E^- \rangle}{\langle E^+ \rangle + \langle E^- \rangle}$',
                color='tab:red', marker='^', markersize=4, lw=1.5)
    axs[1].set_ylabel(r'Cross Helicity $\sigma_C$', fontsize=22)
    axs[1].set_ylim(0, 1.05)
    axs[1].legend(loc='lower right', fontsize=14)
    axs[1].grid(True, alpha=0.3)
    axs[1].axhline(0, color='gray', linestyle='--', lw=0.8)

    # Panel 2: ρ_VB (Chen/Shi style)
    axs[2].plot(time_dt, rho_vb_cont,
                label=r'Continuous $\rho_{VB}$ (diagnostic)',
                color='tab:orange', lw=0.8, alpha=0.7)
    axs[2].plot(time_av, rho_vb_av,
                label=r'Chen Shi: $\rho_{VB} = \frac{\langle \mathbf{v}\cdot\mathbf{b} \rangle}{\langle |v| |b| \rangle}$ (20-min avg)',
                color='tab:blue', marker='^', markersize=4, lw=1.5)
    axs[2].set_ylabel(r'Alfvénicity $\rho_{VB}$', fontsize=22)
    axs[2].set_ylim(0, 1.05)
    axs[2].legend(loc='lower right', fontsize=14)
    axs[2].grid(True, alpha=0.3)

    # Final formatting
    axs[2].set_xlabel('Time', fontsize=22)
    for ax in axs:
        ax.tick_params(axis='x', rotation=30, labelsize=16)
        ax.tick_params(axis='y', labelsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


if __name__=='__main__':
    
    results = plot_cross_heli_histograms(
    "~/Desktop/Cross_Heli_Results/medians/",           # it will find all *.h5 files
    rlims=[35, 25, 15],
    title_suffix=" - All Encounters"
)