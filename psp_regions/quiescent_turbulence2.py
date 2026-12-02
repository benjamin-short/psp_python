#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 13:32:38 2026

@author: besh2109
"""

import glob
import os
import re
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.constants as const

import pyspedas.projects.psp as psp
import pyspedas as pys

from .config import CONFIG
from . import utils
from .turbulence_utils import parse_encounter_spec, save_cross_heli_results_h5, plot_alfvenicity_comparison

# from .config import CONFIG
# import psp_regions.utils as utils
# from psp_regions.turbulence_utils import parse_encounter_spec, save_cross_heli_results_h5

from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

# =============================================================================
# CREDENTIALS & CONSTANTS
# =============================================================================
fields_id = os.environ['PSP_FIELDS_ID']
fields_pass = os.environ['PSP_FIELDS_PW']
sweap_id = os.environ['PSP_SWEAP_ID_BERK']
sweap_pass = os.environ['PSP_SWEAP_PW_BERK']
jsoc_email = os.environ.get('JSOC_EMAIL')

Rs_km = 6.957e5  # solar radius in km
Rs_m = Rs_km * 1000
w_sun = 2 * np.pi / (25.38 * 86400)  # solar angular frequency

ICME13_START = pys.time_float('2022-09-06/15:25')
ICME13_END = pys.time_float('2022-09-07/12:25')


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

_PROTON_SPI = re.compile(r'psp_swp_spi_sf0[01]', re.IGNORECASE)


def _load_spi_protons(t0: str, tf: str, retries: int = 3, wait: float = 10.0) -> None:
    """Load SPAN-i L3 proton moments for [t0, tf] into tplot, proton files only.

    pyspedas resolves the file list through the SPDF index; when that request
    fails (common with many parallel workers) it silently falls back to a
    filename search of the whole local tree, which can return alpha (sf0a)
    files for the same dates. The returned list is checked here. Any
    non-proton file is retried, then replaced by the local proton file for
    that date; if none exists the load raises instead of using the wrong data.
    """
    for attempt in range(retries + 1):
        files = psp.spi(trange=[t0, tf], level='L3', datatype='spi_sf00_l3_mom',
                        last_version=True, downloadonly=True)
        bad = [f for f in files if not _PROTON_SPI.search(os.path.basename(f))]
        if not bad:
            break
        if attempt < retries:
            time.sleep(wait)

    if bad:
        good = [f for f in files if f not in bad]
        spi_root = os.path.join(CONFIG['local_data_dir'], 'sweap', 'spi')
        for f in bad:
            day = re.search(r'_(\d{8})_v', os.path.basename(f))
            cands = []
            if day:
                cands = sorted(glob.glob(os.path.join(
                    spi_root, '**', f'psp_swp_spi_sf0[01]*_{day.group(1)}_v*.cdf'), recursive=True))
            if not cands:
                raise RuntimeError(f'No proton SPI file for {os.path.basename(f)} '
                                   f'(pyspedas returned a non-proton file)')
            print(f'WARNING: replaced non-proton {os.path.basename(f)} with {cands[-1]}')
            good.append(cands[-1])
        files = good

    tvars = pys.cdf_to_tplot(sorted(files), prefix='psp_spi_')
    for name in tvars:
        pys.time_clip(name, t0, tf, suffix='')


def load_quiescent_regions(enc: int) -> pd.DataFrame:
    """Load the quiescent region CSV for a given encounter."""
    base = Path(CONFIG.get('region_data_dir', '~/Desktop/Quiescent Region Connectivity/psp_regions/region_data/')).expanduser()
    csv_path = base / f'enc_{enc}_regions_raw.csv'
    return pd.read_csv(csv_path)


def filter_icme(time_arr: np.ndarray, *arrays: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Remove Encounter 13 ICME period from time array and any corresponding data arrays."""
    mask = ~((time_arr > ICME13_START) & (time_arr < ICME13_END))
    return (time_arr[mask],) + tuple(arr[mask] for arr in arrays)


def sample_matched_nonquiescent_windows(
    time_arr: np.ndarray,
    excluded_times: np.ndarray,
    durations: np.ndarray,
    n_repeats: int = 5,
    max_attempts: int = 15
) -> List[Tuple[float, float]]:
    """
    Sample random non-quiescent intervals of the same durations as the quiescent ones.
    Uses a smart fallback (group_zeros) when pure random sampling struggles.
    Returns list of (start_time, end_time) pairs.
    """
    cut_times_set = set(excluded_times)
    samples = []

    for _ in range(n_repeats):
        for dur in durations:
            found = False
            for attempt in range(max_attempts):
                start = np.random.choice(time_arr)
                end = start + dur
                candidate_times = time_arr[(time_arr >= start) & (time_arr < end)]
                if len(candidate_times) == 0 or any(t in cut_times_set for t in candidate_times):
                    continue
                samples.append((start, end))
                cut_times_set.update(candidate_times)
                found = True
                break

            if not found:
                # Fallback: find long enough gaps using group_zeros
                zeros = np.zeros_like(time_arr, dtype=float)
                del_idx = np.where(np.isin(time_arr, list(cut_times_set)))[0]
                zeros[del_idx] = 1
                groups = np.array(utils.group_zeros(zeros))
                lengths = np.array([np.diff(g) for g in groups])
                long_enough = np.where(lengths > dur)[0]
                if len(long_enough) > 0:
                    chosen_group = groups[np.random.choice(long_enough)]
                    start = chosen_group[0]
                    end = start + dur
                    samples.append((start, end))
                    cut_times_set.update(time_arr[(time_arr >= start) & (time_arr < end)])
    return samples

def get_all_quiescent_times(dens_t: np.ndarray, 
                            q_starts: np.ndarray, 
                            q_ends: np.ndarray) -> np.ndarray:
    """
    Return all time points in dens_t that fall inside any of the 
    original full quiescent regions (not the chopped tau pieces).
    """
    excluded = []
    for start, end in zip(q_starts, q_ends):
        mask = (dens_t >= start) & (dens_t < end)
        excluded.extend(dens_t[mask])
    return np.array(excluded)

def compute_local_normalized_cross_helicity(
    v_local: np.ndarray,
    b_local: np.ndarray,
    br_sign: Optional[float] = None
) -> Tuple[float, float]:
    """
    Compute normalized cross helicity σ_c inside a small window using Elsasser variables.

    σ_c = (E⁺ - E⁻) / (E⁺ + E⁻)
        where E⁺ = < |z⁺|² >,  E⁻ = < |z⁻|² >

    This is equivalent to the direct 2<v·b> / (<v²>+<b²>) form but uses the
    same z⁺/z⁻ convention as the rest of your code.

    Parameters
    ----------
    v_fluc : (N, 3) array
        Velocity fluctuations in the window (RTN, km/s)
    b_va_fluc : (N, 3) array
        Magnetic fluctuations in Alfvén units (km/s)
    br_sign : float, optional
        Sign of Br in this window (+1 or -1). If None, computed from the data.
        This is important for the definition of z⁺ vs z⁻.

    Returns
    -------
    float
        σ_c in [-1, +1]. Returns np.nan if window is empty or degenerate.
    """
    if len(v_local) == 0 or len(b_local) == 0:
        return np.nan, np.nan

    # Compute Elsasser variables for this window using your existing utility
    z_plus, z_min = utils.calc_elsasser_variables(v_local, b_local, -br_sign)
    
    z_dot = np.nanmean(np.sum(z_plus * z_min, axis=1)) # numerator for residual energy

    # Compute energies (same convention as your diagnostic block)
    E_plus = np.nanmean(np.sum(z_plus**2, axis=1))
    E_min  = np.nanmean(np.sum(z_min**2, axis=1))

    denom = E_plus + E_min
    if denom == 0 or np.isnan(denom):
        return np.nan, np.nan

    sigma_c = (E_plus - E_min) / denom
    sigma_r = (2*z_dot) / denom

    # Some codes take absolute value or flip sign depending on outward/inward convention.
    # Your final histograms go from -1 to +1, so we return the signed value.
    # breakpoint()
    return float(sigma_c), float(sigma_r)


# =============================================================================
# MAIN FUNCTIONS (refactored)
# =============================================================================

def delb_b2(enc: Any = 'all', enc_radius: float = 65, save: bool = False) -> None:
    """
    Compare δB/|B| distributions between quiescent and non-quiescent solar wind.
    """
    print('Calculating ∂B/B ...')
    enc_list, title_mod = parse_encounter_spec(enc)

    # Load full-mission ephemeris once
    hpos_path = Path(CONFIG['local_data_dir']) / 'fields/l1/ephem_eclipj2000/full_mission/'
    pys.cdf_to_tplot(str(hpos_path / 'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf'))
    hpos = pys.get_data('position')
    hpos_time_arr, hpos_data_arr = hpos[0], hpos[1]

    q_dB_B, q_rs = [], []
    non_q_dB_B, nq_rs = [], []

    for i in enc_list:
        print(f"Processing Encounter {i}...")
        q_df = load_quiescent_regions(i)
        q_starts = q_df['start dates'].to_numpy()
        q_ends = q_df['end dates'].to_numpy()
        q_duras = q_df['duration'].to_numpy()

        q_start_flt = np.array(pys.time_float(q_starts))
        q_end_flt = np.array(pys.time_float(q_ends))

        t0, tf = utils.encounter_dates(i, rlim=enc_radius)  # or use your own logic
        psp.spi(trange=[t0, tf], level='L3', datatype='spi_sf00', username=sweap_id,
                password=sweap_pass, last_version=True, no_update=True)
        pos_data = pys.get_data('psp_spi_SUN_DIST')
        pos_rs = pos_data[1] / Rs_km

        psp.fields(trange=[t0, tf], level='l2', datatype='mag_RTN_4_Sa_per_Cyc',
                   username=fields_id, password=fields_pass, last_version=True, no_update=True)
        mag = pys.get_data('psp_fld_l2_mag_RTN_4_Sa_per_Cyc')
        mag_time, mag_data = mag[0], mag[1]

        mag_time, Br, Bt, Bn = filter_icme(mag_time, mag_data[:, 0], mag_data[:, 1], mag_data[:, 2])

        # Quiescent intervals
        for j in range(len(q_starts)):
            mask = (mag_time > q_start_flt[j]) & (mag_time < q_end_flt[j])
            if not np.any(mask):
                continue
            Br_q, Bt_q, Bn_q = Br[mask], Bt[mask], Bn[mask]
            delta = np.sqrt(np.nanmean((Br_q - np.nanmean(Br_q))**2 +
                                       (Bt_q - np.nanmean(Bt_q))**2 +
                                       (Bn_q - np.nanmean(Bn_q))**2))
            Bmag_mean = np.nanmean(np.sqrt(Br_q**2 + Bt_q**2 + Bn_q**2))
            q_dB_B.append(delta / Bmag_mean)

            pos_mask = (pos_data[0] > q_start_flt[j]) & (pos_data[0] < q_end_flt[j])
            q_rs.append(np.nanmean(pos_rs[pos_mask]) if np.any(pos_mask) else np.nan)

        # Non-quiescent sampling (now using helper)
        non_q_samples = sample_matched_nonquiescent_windows(
            mag_time, np.concatenate([q_start_flt, q_end_flt]), q_duras, n_repeats=2
        )
        for start, end in non_q_samples:
            mask = (mag_time > start) & (mag_time < end)
            if not np.any(mask):
                continue
            Br_nq, Bt_nq, Bn_nq = Br[mask], Bt[mask], Bn[mask]
            delta = np.sqrt(np.nanmean((Br_nq - np.nanmean(Br_nq))**2 +
                                       (Bt_nq - np.nanmean(Bt_nq))**2 +
                                       (Bn_nq - np.nanmean(Bn_nq))**2))
            Bmag_mean = np.nanmean(np.sqrt(Br_nq**2 + Bt_nq**2 + Bn_nq**2))
            non_q_dB_B.append(delta / Bmag_mean)

            pos_mask = (pos_data[0] > start) & (pos_data[0] < end)
            nq_rs.append(np.nanmean(pos_rs[pos_mask]) if np.any(pos_mask) else np.nan)

    # Plotting (kept similar to original for now)
    fig, ax = plt.subplots(figsize=(12, 7))
    bins = np.linspace(0, 0.8, 30)
    h1, _ = np.histogram(non_q_dB_B, bins=bins)
    h2, _ = np.histogram(q_dB_B, bins=bins)

    ax.bar(bins[:-1], h1, width=np.diff(bins), alpha=0.5, label='Non-Quiescent', edgecolor='black')
    ax.bar(bins[:-1], h2, width=np.diff(bins), alpha=0.5, label='Quiescent', edgecolor='black')
    ax.errorbar(bins[:-1], h1, yerr=np.sqrt(h1), fmt='none', color='k', capsize=3)
    ax.errorbar(bins[:-1], h2, yerr=np.sqrt(h2), fmt='none', color='k', capsize=3)

    ax.set_title(f"δB/|B| Histograms {title_mod}", fontsize=16)
    ax.set_xlabel('δB/|B|', fontsize=14)
    ax.set_ylabel('Counts', fontsize=14)
    ax.legend(fontsize=12)
    ax.text(0.45, 0.85, f'Quiescent: {np.nanmean(q_dB_B):.2f} ± {np.nanstd(q_dB_B):.2f}',
            transform=ax.transAxes, fontsize=12)
    ax.text(0.45, 0.80, f'Non-Quiescent: {np.nanmean(non_q_dB_B):.2f} ± {np.nanstd(non_q_dB_B):.2f}',
            transform=ax.transAxes, fontsize=12)
    plt.tight_layout()
    plt.show()


def norm_cross_heli2(
    enc: Any = 'all',
    trange: Optional[List[str]] = None,
    rlim: float = 35,
    tau: float = 30,
    tau_unit: str = 'min',
    save: bool = True,
    quiescent: bool = True,
    general: bool = False,
    diagnostics: bool = False
) -> None:
    
    """
    Analyze normalized cross helicity (Alfvénicity) in quiescent vs non-quiescent solar wind.
    """
    enc_list, title_mod = parse_encounter_spec(enc)

    if trange is not None:
        t0, tf = trange
        enc_list = [utils.encounter_check(t0)]

    unit = {'s': u.s, 'min': u.min, 'hour': u.hr, 'day': u.day}.get(tau_unit, u.min)
    tau = tau * unit
    tau_sec = tau.to(u.s).value

    q_cross_heli, q_residual, q_rs, q_t_scale = [], [], [], []
    non_q_cross_heli, non_q_residual, nq_rs = [], [], []

    for i in enc_list:
        print(f"Encounter {i}")
        if trange is None:
            t0, tf = utils.encounter_dates(i, rlim=rlim)
        print(t0, tf)

        # --- Load data (same as before but cleaner) ---
        _load_spi_protons(t0, tf)
        dens_t = pys.get_data('psp_spi_DENS')[0]
        dens = pys.get_data('psp_spi_DENS')[1]
        
        pos = pys.get_data('psp_spi_SUN_DIST')[1]
        pos_rs = pos / const.R_sun.to(u.km).value

        vel = pys.get_data('psp_spi_VEL_RTN_SUN')[1]
        Vr, Vt, Vn = vel[:, 0], vel[:, 1], vel[:, 2]
        V_vec = np.vstack([Vr, Vt, Vn]).T

        # Detrend with rolling median
        Vr_fluc = Vr - utils.rolling_median_time(Vr, dens_t, 60*60, unit='s')
        Vt_fluc = Vt - utils.rolling_median_time(Vt, dens_t, 60*60, unit='s')
        Vn_fluc = Vn - utils.rolling_median_time(Vn, dens_t, 60*60, unit='s')
        V_fluc = np.vstack([Vr_fluc, Vt_fluc, Vn_fluc]).T * (u.km/u.s)

        psp.fields(trange=[t0, tf], level='l2', datatype='mag_RTN_4_Sa_per_Cyc',
                   username=fields_id, password=fields_pass, last_version=True, time_clip=True, no_update=True)
        
        mag_data = pys.get_data('psp_fld_l2_mag_RTN_4_Sa_per_Cyc')
        mag_t = mag_data.times
        mag = mag_data.y
        Br, Bt, Bn = mag[:, 0], mag[:, 1], mag[:, 2]
        # mag_t, Br, Bt, Bn = filter_icme(mag_t, mag[:, 0], mag[:, 1], mag[:, 2])

        # Interp B to density time base
        Br_d = np.interp(dens_t, mag_t, Br) * u.nT
        Bt_d = np.interp(dens_t, mag_t, Bt) * u.nT
        Bn_d = np.interp(dens_t, mag_t, Bn) * u.nT
        
        B_mag_d = np.sqrt(Br_d**2+Bt_d**2+Bn_d**2)

        rho = (const.m_p * dens / (u.cm**3)).to(u.kg / u.m**3)

        Br_fluc = Br_d - utils.rolling_median_time(Br_d.value, dens_t, 60*60, unit='s') * u.nT
        Bt_fluc = Bt_d - utils.rolling_median_time(Bt_d.value, dens_t, 60*60, unit='s') * u.nT
        Bn_fluc = Bn_d - utils.rolling_median_time(Bn_d.value, dens_t, 60*60, unit='s') * u.nT
        B_fluc = np.vstack([Br_fluc.value, Bt_fluc.value, Bn_fluc.value]).T * u.nT
        rho_stack = np.vstack([rho.value, rho.value, rho.value]).T * (u.kg / u.m**3)

        B_va_fluc = (B_fluc.to(u.T) / np.sqrt(const.mu0 * rho_stack)).to(u.km / u.s)
        # B_va_fluc_vec = np.vstack([B_va[:, 0].value, B_va[:, 1].value, B_va[:, 2].value]).T

        # Elsasser variables (only needed for trange diagnostic)
        Br_sign = np.sign(utils.rolling_median_time(Br_d.value, dens_t, 60*60, unit='s'))
        Br_sign_vec = np.vstack([Br_sign, Br_sign, Br_sign]).T
        z_plus, z_min = utils.calc_elsasser_variables(V_fluc, B_va_fluc, Br_sign_vec)


        # === Segment 4: trange diagnostic plot (kept mostly as-is, just cleaner) ===
        if diagnostics:
            
            plot_alfvenicity_comparison(
                dens_t=dens_t,
                Br_d=Br_d,
                B_mag_d=B_mag_d,
                V_fluc=V_fluc,
                B_va_fluc=B_va_fluc,
                Br_sign_vec=-Br_sign_vec,
                win=20*60 #20 minute windows
            )
            
        # === Segment 5: quiescent statistical mode (now fixed & readable) ===
        if quiescent:
            q_df = load_quiescent_regions(i)
            q_duras = q_df['duration'].to_numpy() * u.s

            q_duras_tau = (q_duras / tau_sec).value
            valid = q_duras_tau >= 1
            q_tau_starts, q_tau_ends = [], []
            for start, dura in zip(q_df['start dates'].to_numpy()[valid], q_duras[valid]):
                n_chunks = int(np.floor(dura / tau_sec).value)
                t0_flt = pys.time_float(start)
                for k in range(n_chunks):
                    q_tau_starts.append(t0_flt + k * tau_sec)
                    q_tau_ends.append(t0_flt + (k + 1) * tau_sec)

            # Quiescent tau windows
            for start, end in zip(q_tau_starts, q_tau_ends):
                mask = (dens_t > start) & (dens_t < end)
                if not np.any(mask):
                    continue
                v_chunk = V_fluc[mask]
                b_chunk = B_va_fluc[mask]
                b_sign_chunk = Br_sign_vec[mask]
                sigma_c,sigma_r = compute_local_normalized_cross_helicity(v_chunk, b_chunk,b_sign_chunk)
                q_cross_heli.append(sigma_c)
                q_residual.append(sigma_r)
                q_t_scale.append(tau_sec)
                q_rs.append(np.nanmean(pos_rs[mask]))

            # Non-quiescent matched sampling                    time_arr, excluded times,                    durations
            # non_q_samples = sample_matched_nonquiescent_windows(dens_t, np.array(q_tau_starts + q_tau_ends), np.full(len(q_tau_starts), tau_sec))
            q_starts = pys.time_float(q_df['start dates'].to_numpy())
            q_ends = pys.time_float(q_df['end dates'].to_numpy())
            
            excluded_quiescent_times = get_all_quiescent_times(dens_t, q_starts, q_ends)
            non_q_samples = sample_matched_nonquiescent_windows(dens_t, excluded_quiescent_times, np.full(len(q_tau_starts), tau_sec))
            for start, end in non_q_samples:
                mask = (dens_t > start) & (dens_t < end)
                if not np.any(mask):
                    continue
                v_chunk = V_fluc[mask]
                b_chunk = B_va_fluc[mask]
                b_sign_chunk = Br_sign_vec[mask]
                sigma_c,sigma_r = compute_local_normalized_cross_helicity(v_chunk, b_chunk,b_sign_chunk)
                non_q_cross_heli.append(sigma_c)
                non_q_residual.append(sigma_r)
                nq_rs.append(np.nanmean(pos_rs[mask]))

        # === Segment 6: general sliding-window mode (kept for compatibility) ===
        if general:
            print(f"Running general continuous mode for Encounter {i}")
            
            breakpoint()
            
            window = 20*60 #20 minute windows
            # Load original quiescent region boundaries
            q_df = load_quiescent_regions(i)
            q_starts_flt = pys.time_float(q_df['start dates'].to_numpy())
            q_ends_flt = pys.time_float(q_df['end dates'].to_numpy())
            
            # Recompute z+, z- (in case they weren't passed)
            z_plus, z_min = utils.calc_elsasser_variables(V_fluc, B_va_fluc, -Br_sign_vec)

            z_dot = np.sum(z_plus * z_min, axis=1)

            z_plus_abs = np.sqrt(np.abs(np.sum(z_plus**2, axis=1)))
            z_min_abs  = np.sqrt(np.abs(np.sum(z_min**2, axis=1)))

            E_plus_raw = z_plus_abs**2
            E_min_raw  = z_min_abs**2
            
            cross_num = E_plus_raw - E_min_raw
            cross_denom = E_plus_raw + E_min_raw
            sigma_c_raw = cross_num/cross_denom
            sigma_r_raw = 2*z_dot/cross_denom
            
            # --- Window averages (20 min non-overlapping) ---
            E_plus_av = utils.compute_window_averages(E_plus_raw, dens_t, window, unit='s')
            E_min_av  = utils.compute_window_averages(E_min_raw,  dens_t, window, unit='s')
            z_dot_av = utils.compute_window_averages(z_dot, dens_t, window, unit='s')
            
            time_dt = pd.to_datetime(dens_t, unit='s')
            time_av = time_dt[E_plus_av['center_indices'].astype(int)]
            dens_t_av = dens_t[E_plus_av['center_indices'].astype(int)]
            
            cross_numerator_av = E_plus_av['averages'] - E_min_av['averages']
            cross_denom_av     = E_plus_av['averages'] + E_min_av['averages']
            sigma_c_av = cross_numerator_av / cross_denom_av
            sigma_r_av = 2*z_dot_av['averages']/cross_denom_av
            
            fig, axs = plt.subplots(2, 1, figsize=(18, 8), sharex=True)

            # Panel 0: Magnetic field
            axs[0].plot(time_dt, Br_d, label=r'$B_r$', color='tab:blue', lw=1)
            axs[0].plot(time_dt, B_mag_d, label=r'$|B|$', color='black', lw=1)
            axs[0].set_ylabel('Magnetic Field', fontsize=22)
            axs[0].legend(loc='upper right', fontsize=16)
            axs[0].grid(True, alpha=0.3)

            # Panel 1: Cross helicity (Ervin 2024)
            axs[1].plot(time_av, sigma_c_av,
                        label=r'Ervin 2024: 20-min avg on $E^\pm$   $\sigma_C = \frac{\langle E^+ \rangle - \langle E^- \rangle}{\langle E^+ \rangle + \langle E^- \rangle}$',
                        color='tab:red', marker='^', markersize=4, lw=1.5)
            axs[1].set_ylabel(r'Cross Helicity $\sigma_C$', fontsize=22)
            axs[1].set_ylim(0, 1.05)
            axs[1].legend(loc='lower right', fontsize=14)
            axs[1].grid(True, alpha=0.3)
            axs[1].axhline(0, color='gray', linestyle='--', lw=0.8)
            
            # Final formatting
            axs[1].set_xlabel('Time', fontsize=22)
            for ax in axs:
                ax.tick_params(axis='x', rotation=30, labelsize=16)
                ax.tick_params(axis='y', labelsize=16)

            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()
            
            
            
            fig2, ax = plt.subplots(1, 1, figsize=(10, 10))
            circle = plt.Circle((0,0),radius=1.0,fill=False, color='black', ls='--',linewidth=1)

            
            ax.add_patch(circle)
            ax.scatter(sigma_c_av, sigma_r_av, alpha=0.5,label='<15 $R_\\odot$ distribution', edgecolor='black', color='tab:orange')
            
            ax.set_ylim(-1,1)
            ax.set_xlim(-1,1)
            
            plt.show()

            fig3, ax = plt.subplots(1, 1, figsize=(10, 10))
            circle = plt.Circle((0,0),radius=1.0,fill=False, color='black', ls='--',linewidth=1)

            
            ax.add_patch(circle)
            ax.scatter(sigma_c_raw, sigma_r_raw, alpha=0.5,label='<15 $R_\\odot$ distribution', edgecolor='black', color='tab:orange')
            
            ax.set_ylim(-1,1)
            ax.set_xlim(-1,1)
            
            plt.show()

        
        
        if save:
            
            save_cross_heli_results_h5(
                enc=i,
                trange=trange,
                q_cross_heli=q_cross_heli,
                q_residual=q_residual,
                q_rs=q_rs,
                q_t_scale=q_t_scale,
                non_q_cross_heli=non_q_cross_heli,
                non_q_residual=non_q_residual,
                nq_rs=nq_rs,
                tau=tau,
                rlim=rlim
            )
            
    return

def run_norm_cross_heli_parallel(
    enc: Any = 'all',
    max_workers: int = 12,
    verbose: bool = True,
    **kwargs
) -> Dict[int, str]:
    """
    Run norm_cross_heli2 in parallel across multiple CPU cores.
    Each encounter is processed in its own process and saves its own .h5 file.

    Parameters
    ----------
    enc : 'all', list, or single int
        Encounters to process.
    max_workers : int
        Number of parallel processes (recommend 4–8 depending on machine and RAM).
    verbose : bool
        Print progress and errors.
    **kwargs
        All other arguments passed to norm_cross_heli2
        (e.g. tau=30, win=3600, rlim=35, quiescent=True, diagnostics=False, etc.)

    Returns
    -------
    dict mapping encounter number -> status ("success" or error message)
    """
    enc_list, _ = parse_encounter_spec(enc)

    if verbose:
        print(f"Running norm_cross_heli2 on {len(enc_list)} encounters "
              f"using up to {max_workers} workers...")

    results = {}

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


def _run_single_encounter(enc_num: int, kwargs: dict):
    """
    Internal helper that runs norm_cross_heli2 for a single encounter.
    This is what gets submitted to the process pool.
    """
    # Force single-encounter mode and ensure saving is on
    norm_cross_heli2(
        enc=enc_num,
        trange=None,
        save=True,
        **kwargs
    )

if __name__ == "__main__":
    # Example usage
    # delb_b(enc='no 1', enc_radius=65)
    # norm_cross_heli2(enc='all', quiescent=True, general=False, tau=30)
    # ['2022-02-23','2022-03-03']
    # norm_cross_heli2(trange=['2026-06-08/12','2026-06-08/16'], quiescent=False, general=True,rlim=55,diagnostics=True)
    results = run_norm_cross_heli_parallel(enc='no 13',max_workers=12,tau=30,rlim=55,quiescent=True,diagnostics=False,verbose=True)
    # pass