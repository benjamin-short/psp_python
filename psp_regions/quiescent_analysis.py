#!/usr/bin/env pyshon3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 16 15:43:33 2022

@author: besh2109
"""

import os
import pyspedas.projects.psp as psp
import pyspedas as pys
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from matplotlib import gridspec
import time
from findpeaks import findpeaks
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
from .config import CONFIG
from .config import enc_flt
from .config import per_flt
from .config import per_dist_lst
from .davidtensor import david_rot_mat
from .davidtensor import david_anis
from .davidtensor import steven_anis
from numpy.linalg import inv
import matplotlib.patches as mpatch
import re
import pandas as pd
import glob
import matplotlib as mpl
from lmfit.models import SkewedGaussianModel
from pathlib import Path
import psp_regions.utils as utils



Rs = 6.957e5 #solar radius in km
Rs_in_m = Rs*10**3
w = 2*np.pi/(25.38*86400) # angular frequency of the sun in radians/sec

mp = 1.67262192*(10**(-27)) # mass of proton in kg

JtoeV = 6.242*(10**18) # one joule equals 6.242*10^18 eV

Rs_to_AU = 0.00465047 # 1 Rs = 0.00465047 AU

fields_id = os.environ['PSP_FIELDS_ID']
fields_pass = os.environ['PSP_FIELDS_PW']

# sweap_id = os.environ['PSP_SWEAP_ID']
# sweap_pass = os.environ['PSP_SWEAP_PW']

sweap_id = os.environ['PSP_SWEAP_ID_BERK']
sweap_pass = os.environ['PSP_SWEAP_PW_BERK']

jsoc_email = os.environ['JSOC_EMAIL']

def calculate_quartiles(hist, bins):
    # Calculate cumulative distribution function (CDF)
    cdf = np.nancumsum(hist)
    # print(1)
    # Normalize CDF to range [0, 1]
    cdf_normalized = cdf / cdf[-1]
    # print(2)
    # Calculate quartiles
    q0 = np.interp(0, cdf_normalized, bins)
    q1 = np.interp(0.25, cdf_normalized, bins)
    q2 = np.interp(0.5, cdf_normalized, bins)
    q3 = np.interp(0.75, cdf_normalized, bins)
    q4 = np.interp(0.95, cdf_normalized, bins)
    # print(3)

    return q0, q1, q2, q3, q4

def sliding_median(array, window_size):
    # Pad the array to handle edge cases
    padded_array = np.pad(array, (window_size//2, window_size//2), mode='edge')

    # Create a 2D array of shape (len(array), window_size)
    rolling_window = np.lib.stride_tricks.sliding_window_view(padded_array, window_shape=(window_size,))

    # Compute the median along the window axis
    medians = np.nanmedian(rolling_window, axis=1)
    
    # Determine if the number of NaNs exceeds half the window size
    num_nans = np.sum(np.isnan(rolling_window), axis=1)
    too_many_nans = num_nans > 3*window_size / 4
    
    # Set medians to np.nan where there are too many NaNs
    medians[too_many_nans] = np.nan
    
    return medians

def group_zeros(array):
    
    # Example array of 1s and 0s
    # array = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    
    # Initialize variables to track group boundaries
    group_started = False
    start_index = None
    end_index = None
    
    # List to store the start and end indices of groups of 0s
    groups = []
    
    # Iterate through the array
    for i, value in enumerate(array):
        if value == 0:
            if not group_started:
                # Start of a new group
                start_index = i
                group_started = True
            end_index = i
        elif group_started:
            # End of the current group
            groups.append((start_index, end_index))
            group_started = False
    
    # If the last group continued to the end of the array, add it
    if group_started:
        groups.append((start_index, end_index))
    
    # Print the start and end indices of groups of 0s
    # for start, end in groups:
    #     print(f"Group of 0s: Start Index {start}, End Index {end}")
    
    return groups

def good_span_times_all(max_enc=60):
    """(start, end) time pairs where the saved SPAN quality flag is good (< 2).

    Reads every SPAN_SPC_QTN_flags_enc_N.cdf that exists in ~/Documents/SPAN Checks/
    (encounters 1..max_enc) rather than a fixed encounter range, so newer
    encounters are not silently cut as bad SPAN data.
    """
    span_dir = str(Path('~/Documents/SPAN Checks/').expanduser()) + '/'
    good_times = []
    for enc_num in range(1, max_enc+1):
        flag_file = span_dir+'SPAN_SPC_QTN_flags_enc_'+str(enc_num)+'.cdf'
        if not os.path.isfile(flag_file):
            continue
        pys.tplot_restore(flag_file)
        qtn_flag_data = pys.get_data('SPAN_qual_flag')
        qtn_flag_time = qtn_flag_data[0]
        qtn_flag = qtn_flag_data[1]
        for edge in group_zeros(qtn_flag<2):
            good_times.append((qtn_flag_time[edge[0]], qtn_flag_time[edge[1]]))
        pys.del_data()
    return good_times

def encs_with_thermal_products(enc):
    """Keep only the encounters that have a saved ion thermal products file.

    A failed tplot_restore leaves the previous encounter's variables in memory,
    so a missing file would otherwise silently plot the wrong encounter's data.
    """
    prod_dir = str(Path('~/Documents/Temperature Products/Ions v1/').expanduser()) + '/'
    keep = [e for e in enc if os.path.isfile(prod_dir+'enc_'+str(e)+'_ion_thermal_products.cdf')]
    missing = [e for e in enc if e not in keep]
    if missing:
        print('WARNING: no ion thermal products for encounter(s) '+str(missing)+'; skipping them.')
    if not keep:
        raise FileNotFoundError('No ion thermal products found for encounters '+str(list(enc)))
    return keep

def brazil_text():
    
    brazil_list = ['            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░▒▒░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒  ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░      ░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒            ░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░                    ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒        ▒▒██████▒▒      ░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒        ██████████████        ░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░      ▒▒██████████████████▓▓░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒        ▒▒██████████████████████▓▓░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░          ██████████████████████████▓▓░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒              ░░░░░░░░    ▒▒██████████████░░░░░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒                ██▓▓██████████▒▒░░░░░░██████████░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒                    ████████████████████▓▓░░░░▓▓████  ░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒░░                  ████████▓▓██████████████▓▓░░  ▓▓░░░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒                ████████████████████████████▒▒  ░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒            ▓▓████████████████████████████▒▒░░░░░░░░░░░░  ▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒            ████████████████████████▓▓▓▓░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒        ▒▒████████████████▓▓██████░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░      ▓▓████████████████▓▓██░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░    ░░██████████████░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░  ▒▒  ░░░░░░░░  ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░░░░░░░  ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ',\
                   '            ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒          ']
                                                                                                          
    return brazil_list
                                                                                                          
def sort_list(list1, list2):
 
    zipped_pairs = zip(list2, list1)
 
    z = [x for _, x in sorted(zipped_pairs)]
 
    return z

def delete_contour(CS,r):
    # matplotlib >= 3.10 removed CS.collections; the ContourSet is itself the collection
    levels = CS.collections if hasattr(CS, 'collections') else [CS]
    for level in levels:
        
        # breakpoint()
        
        for kp,path in reversed(list(enumerate(level.get_paths()))):
            # go in reversed order due to deletions!
    
            # include test for "smallness" of your choice here:
            # I'm using a simple estimation for the diameter based on the
            #    x and y diameter...
            verts = path.vertices # (N,2)-shape array of contour line coordinates
            if len(verts) == 0: # empty contour level (no data at that density) has nothing to delete
                continue
            diameter = np.max(verts.max(axis=0) - verts.min(axis=0))
            
            
            # help(path)
            # breakpoint()
    
            if diameter>5: # threshold to be refined for your actual dimensions!
                del(level.get_paths()[kp])  # no remove() for Path objects:(
                             
def t_r_plot(enc='all',enc_radius=67,atype='v'): 
    
    #SOON TO COME: 'estrahl'
    
    ptypes = ['ptemp','panis','ptpar','ptper','pdens']
    etypes = ['etemp','eanis','edrift']
    qtntypes = ['qtndens','qtntemp']
    vtypes = ['v']
    
    
    #----------------------Organizing CSVs for in Data-------------------------#
    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    # csv_names = os.listdir(csv_path)
    # csv_names.remove('.DS_Store')
    
    csv_names = glob.glob(csv_path+'*_raw.csv')
    
    enc_tag = []
    for i in csv_names:
        
        a = re.findall(r'\d+',i[25:])
        enc_tag.append(int(a[0]))
    
    csv_names = sort_list(csv_names,enc_tag)
    enc_tag = sort_list(enc_tag,enc_tag)
    
    # filelist = []
    # for j in csv_names:
    #     j = csv_path+j
    #     filelist.append(j)
    
    filelist = csv_names
    
    # breakpoint()
    
    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        enc = list(range(1,20))
        
    if enc == 'no 13':
        enc = list(range(1,13))
        
    if enc == 'no 1':
        enc = list(range(2,14)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        
    if type(enc) is int:
        enc = [enc]
        
    # breakpoint()
    
    enc_lst_str = enc[0]

    filelist_new = [filelist[i-enc_lst_str] for i in enc]
    
    #--------------------------Reading in Quiescent Data---------------------------#
    
    df_list = [pd.read_csv(file) for file in filelist_new]
    
    df = pd.concat(df_list)
    
    q_starts = df['start dates'].to_numpy()
    q_ends = df['end dates'].to_numpy()
    q_duras = df['duration'].to_numpy()
    
    q_start_flt = pys.time_float(q_starts)
    q_end_flt = pys.time_float(q_ends)
    
    #--------------------------Start importing PSP Data-----------------------------#
    
    hpos_path = CONFIG['local_data_dir']+'/fields/l1/ephem_eclipj2000/full_mission/'
    pys.cdf_to_tplot(hpos_path+'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf')
    hpos = pys.get_data('position')
    
    hpos_time_arr = hpos[0]
    hpos_data_arr = hpos[1]
    
    shape_arr = []
    datafull = np.array([])
    Rfull = np.array([])
    Rtfull = np.array([])
    Rt_AU = np.array([])
    timefull = np.array([])
    
    for i in enc:
        
        # print(i)
        
        enc_ind = (i-1)
        
        enc_ends = enc_flt[enc_ind]
        
        enc_str = pys.time_string(enc_ends[0])
        enc_end = pys.time_string(enc_ends[1])
        
        
        # if i == 7:
        #     enc_str ='2021-01-13/04:48:00'
        #     enc_end ='2021-01-18/00:00:00'
        #     enc_ends[0] = pys.time_float('2021-01-13/04:48:00')
        #     enc_ends[1] = pys.time_float('2021-01-18/00:00:00')
            
        
        hpos_where = np.where((hpos_time_arr>enc_ends[0])&(hpos_time_arr<enc_ends[1]))
        hpos_where = hpos_where[0]
        
        hpos_time = hpos_time_arr[hpos_where]
        
        hposx_data = hpos_data_arr[hpos_where,0]
        hposy_data = hpos_data_arr[hpos_where,1]
        hposz_data = hpos_data_arr[hpos_where,2]
        
        R = (np.sqrt(hposx_data**2+hposy_data**2+hposz_data**2)-Rs)/Rs
        
        R_where = np.where(R<enc_radius)
        R_where = R_where[0]
        
        time_select = hpos_time[R_where]
        # t0p = pys.time_string(time_select[0],fmt='%Y%m%d_%H%M%S')
        # tfp = pys.time_string(time_select[-1],fmt='%Y%m%d_%H%M%S')
        
        t0 = pys.time_string(time_select[0])
        tf = pys.time_string(time_select[-1])
        
        # if i in [1]: #choose encounters for which to use SPC instead of SPAN. In this case, the first orbit family: Enc 1-3

        #     psp.spc(trange=[t0,tf], level='L3', no_update=True)
        #     vel_data = pys.get_data('vp_fit_RTN')
        
        if atype in ptypes:
            
            
            # if i in [1]: #choose encounters for which to use SPC instead of SPAN. In this case, the first orbit family: Enc 1-3

            #     psp.spc(trange=[t0,tf], level='L3', no_update=True)
            #     vel_data = pys.get_data('vp_fit_RTN')
            
            # breakpoint()
            
            psp.spi(trange=[t0,tf],level='L3',datatype='spi_sf00',username=sweap_id,password=sweap_pass,last_version=True, no_update=True)
            psp.spc(trange=[t0,tf],level='L3',username=sweap_id,password=sweap_pass,last_version=True, no_update=True)
            # vel_data = pys.get_data('VEL_RTN_SUN')
            
            if atype in ['panis','ptpar','ptper']:
                tens_data = pys.get_data('psp_spi_T_TENSOR_INST')
                
                tens_time_arr = tens_data[0]
                tens_data_arr = tens_data[1]
                
                Txx = tens_data_arr[:,0]
                Tyy = tens_data_arr[:,1] # SUSPECT TENSOR TERM??
                Tzz = tens_data_arr[:,2]
                Txy = tens_data_arr[:,3]
                Txz = tens_data_arr[:,4]
                Tyz = tens_data_arr[:,5]
                
                tens = np.array([[Txx,Txy,Txz],[Txy,Tyy,Tyz],[Txz,Tyz,Tzz]])
                
                mag_data = pys.get_data('psp_spi_MAGF_INST')
                
                mag_time_arr = mag_data[0]
                mag_data_arr = mag_data[1]
                
                Bx = mag_data_arr[:,0]
                By = mag_data_arr[:,1]
                Bz = mag_data_arr[:,2]
                
                t_per = []
                t_par = []
                anis_me = []
                anis_st = []
                for m in range(len(Bx)):
                    Bx_tmp = Bx[m]
                    By_tmp = By[m]
                    Bz_tmp = Bz[m]
                    tens_tmp = tens[:,:,m]
                    rot_mat_tmp = david_rot_mat([Bx_tmp,By_tmp,Bz_tmp])
                    rot_inv_tmp = inv(rot_mat_tmp)
                    
                    tmp_tens = np.matmul(rot_mat_tmp,tens_tmp) #first calculation of T' = R T R^-1
                    tens_fin = np.matmul(tmp_tens,rot_inv_tmp)
                    
                    # breakpoint()
                    
                    T_perp_tmp = np.array(tens_fin[1,1]+tens_fin[2,2])/2
                    T_par_tmp = np.array(tens_fin[0,0])
                    
                    
                    anis_me_tmp = T_perp_tmp/T_par_tmp 
                    # anis_da = david_anis([Bx_tmp,By_tmp,Bz_tmp],tens_tmp) #steven and I agree on the number, David does not.
                    anis_st_tmp = steven_anis([Bx_tmp,By_tmp,Bz_tmp],tens_tmp)
                    
                    
                    t_per.append(T_perp_tmp)
                    t_par.append(T_par_tmp)
                    anis_me.append(anis_me_tmp)
                    anis_st.append(anis_st_tmp)
                    
                    
                t_per = np.array(t_per)
                t_par = np.array(t_par)
                anis_me = np.array(anis_me)
                anis_st = np.array(anis_st)
                
                if atype == 'ptper':
                    time_arr = tens_time_arr
                    data_arr = t_per
                elif atype == 'ptpar':
                    time_arr = tens_time_arr
                    data_arr = t_par
                else:
                    time_arr = tens_time_arr
                    data_arr = anis_me
                # data_arr = anis_st
                
            elif atype=='ptemp':
               
                # temp_data = pys.get_data('psp_spi_TEMP')
                # 
                # time_arr = temp_data[0]
                # data_arr = temp_data[1]
                
                # breakpoint()
                
                
                temp_data_spi = pys.get_data('psp_spi_TEMP')
                temp_time_arr_spi = temp_data_spi[0]
                temp_data_arr_spi = temp_data_spi[1]

                med_res = np.nanmedian(np.diff(temp_time_arr_spi))
                
                # breakpoint()
                temp_data_spc = pys.get_data('psp_spc_wp_fit')
                
                if temp_data_spc == None:
                    temp_data_spc = pys.get_data('spp_spc_wp_fit')
                
                temp_time_arr_spc = temp_data_spc[0]
                temp_data_arr_spc = temp_data_spc[1]
                
                temp_spc_ev = (1/2)*(10**6)*JtoeV*mp*temp_data_arr_spc**2 # should return the temperature of the protons in eV
                
                # breakpoint()
                
                spc_temp_clean = sliding_median(temp_spc_ev,275) #about one minute long windows at max cadence
# 
                interpolating_func = interp1d(temp_time_arr_spc, spc_temp_clean, kind='linear', fill_value='extrapolate')
            
                # Create a new array of time values with fixed cadence
                spc_time_down = np.arange(temp_time_arr_spc[0], temp_time_arr_spc[-1], med_res)
            
                # Interpolate arr_two to the new time values
                spc_temp_down = interpolating_func(spc_time_down)
                
                #--------------------------------------------------------------------#
                
                span_check_savename = 'SPAN_SPC_QTN_flags'+'_enc_'+str(i)+'.cdf'
                span_check_savepath = str(Path('~/Documents/SPAN Checks/').expanduser()) + '/'
                
                pys.tplot_restore(span_check_savepath+span_check_savename)
            
                SPAN_QTN_flag = pys.get_data('SPAN_qual_flag')
                SPAN_flag_time = SPAN_QTN_flag[0]
                SPAN_flag = SPAN_QTN_flag[1]
                
                # SPC_QTN_flag = pys.get_data('SPC_qual_flag')
                # SPC_flag_time = SPC_QTN_flag[0]
                # SPC_flag = SPC_QTN_flag[1]
                
                flag_zero_group = group_zeros(SPAN_flag)
                
                bad_span_times = []
                temp_time_construct = np.array([],dtype=float)
                temp_data_construct = np.array([],dtype=float)
                
                # breakpoint()
                bins = np.array([])
                for i in range(len(flag_zero_group)):
                    
                    t0s = SPAN_flag_time[flag_zero_group[i][0]]
                    tfs = SPAN_flag_time[flag_zero_group[i][1]]
                    # edge_times.append((t0,tf))
                    bins = np.append(bins,np.array([t0s,tfs]))
                    # bad_span_times.append((t0s,tfs))
                good_bad = 0 #loop through times when quality flag is good and when its bad. start with bad.
                # bad = 0
                for i in range(1,len(bins)):
                    

                    if i==1:
                        t0i = 10
                        tfi = bins[i]
                    elif i==len(bins)-1:
                        # tf0 = bins[i]
                        tfi = np.inf  
                    else:
                        t0i = bins[i-1]
                        tfi = bins[i]
                        
                    if good_bad == 0:
                        
                        spc_where = np.where((spc_time_down>t0i)&(spc_time_down<tfi))
                        spc_where = spc_where[0]
                        
                        temp_time_construct = np.append(temp_time_construct,spc_time_down[spc_where])
                        temp_data_construct = np.append(temp_data_construct,spc_temp_down[spc_where])
                        
                        good_bad = 1 #alternate between good and bad times. Should start with bad.
                        # breakpoint()
                    elif good_bad ==1:
                        
                        spi_where = np.where((temp_time_arr_spi>t0i)&(temp_time_arr_spi<tfi))
                        spi_where = spi_where[0]
                        
                        temp_time_construct = np.append(temp_time_construct,temp_time_arr_spi[spi_where])
                        temp_data_construct = np.append(temp_data_construct,temp_data_arr_spi[spi_where])
                        
                        good_bad = 0
                
                #find all the places where SPC has missing data and full back in with SPAN-I because we have no choice
                nanwhere = np.where(np.isnan(temp_data_construct))
                nanwhere = nanwhere[0]
                nan_bool = 1-np.isnan(temp_data_construct)*1
                
                nan_groups = group_zeros(nan_bool)
                nan_times = temp_time_construct[nan_groups]
                
                for i in range(len(nan_times)):
                    nan_t0 = nan_times[i,0]
                    nan_tf = nan_times[i,1]
                    
                    temp_where = np.where((temp_time_construct>nan_t0)&(temp_time_construct<nan_tf))
                    temp_where = temp_where[0]

                    spi_nan_where = np.where((temp_time_arr_spi>nan_t0)&(temp_time_arr_spi<nan_tf))
                    spi_nan_where = spi_nan_where[0]
                    
                    spc_nan_where = np.where((spc_time_down>nan_t0)&(spc_time_down<nan_tf))
                    spc_nan_where = spc_nan_where[0]
                    
                    temp_time_construct = np.delete(temp_time_construct,temp_where)
                    temp_data_construct = np.delete(temp_data_construct,temp_where)
                    
                    temp_time_construct = np.append(temp_time_construct,temp_time_arr_spi[spi_nan_where])
                    temp_data_construct = np.append(temp_data_construct,temp_data_arr_spi[spi_nan_where])
                
                sorted_indices = np.argsort(temp_time_construct)
                
                temp_time_construct = temp_time_construct[sorted_indices]
                temp_data_construct = temp_data_construct[sorted_indices]
                
                # breakpoint()
                # vel_r_data_construct[nanwhere] = spi_vr[nanwhere]
                
                time_arr = temp_time_construct
                data_arr = temp_data_construct
                
            else:
                dens_data = pys.get_data('psp_spi_DENS')
                
                time_arr = dens_data[0]
                data_arr = dens_data[1]
            
        elif atype in etypes:
            # psp.spe(trange=[t0,tf],level='L3',datatype='spi_sf00', no_update=True)
            
            temp_path = str(Path('~/Documents/psp_electrons/').expanduser()) + '/'
            temp_file = 'coret_e1toe8.tplot'
            
            drift_path = str(Path('~/Documents/psp_electrons/').expanduser()) + '/'
            drift_file = 'coredrift_e1toe8.tplot'
            
            pys.tplot_restore(temp_path+temp_file)
            pys.tplot_restore(drift_path+drift_file)
            
            tper_data = pys.get_data('coretperp')
            tpar_data = pys.get_data('coretpar')
            drift_data = pys.get_data('coredrift')
     
            tper_time_arr = tper_data[0]
            tper_data_arr = tper_data[1]
            
            tpar_time_arr = tpar_data[0]
            tpar_data_arr = tpar_data[1]
            
            drift_time_arr = drift_data[0]
            drift_data_arr = drift_data[1]
            
            if atype == 'eanis':
                time_arr = tper_time_arr
                data_arr = tper_data_arr/tpar_data_arr
            elif atype == 'edrift':
                time_arr = drift_time_arr
                data_arr = drift_data_arr
            else:
                time_arr = tper_time_arr
                data_arr = 2*tper_data_arr+tpar_data_arr
                
        
        elif atype in qtntypes:
            psp.fields(trange=[t0,tf],datatype='sqtn_rfs_V1V2',level='l3',last_version=True, no_update=True)
            
            dens_data = pys.get_data('electron_density')
            temp_data = pys.get_data('electron_core_temperature')
            
            dens_time_arr = dens_data[0]
            dens_data_arr = dens_data[1]
            
            temp_time_arr = temp_data[0]
            temp_data_arr = temp_data[1]
            
            if atype == 'qtndens':
                time_arr = dens_time_arr
                data_arr = dens_data_arr
            else:
                time_arr = temp_time_arr
                data_arr = temp_data_arr
        
        else:
            
            if i in [1]:

                psp.spc(trange=[t0,tf], level='L3',username=sweap_id,password=sweap_pass,last_version=True, no_update=True)
                vel_data = pys.get_data('psp_spc_vp_fit_RTN')
                
                vel_time_arr = vel_data[0]
                vel_data_arr = vel_data[1]
                
                v_r_data = vel_data_arr[:,0]
                v_t_data = vel_data_arr[:,1]
                v_n_data = vel_data_arr[:,2]
                
                V_mag = np.sqrt(v_r_data**2+v_t_data**2+v_n_data**2)
                
                spc_v_clean = sliding_median(V_mag,275) #about one minute long windows at max cadence
    
                interpolating_func = interp1d(vel_time_arr, spc_v_clean, kind='linear', fill_value='extrapolate')
            
                # Create a new array of time values with fixed cadence
                spc_time_down = np.arange(vel_time_arr[0], vel_time_arr[-1], 6)
            
                # Interpolate arr_two to the new time values
                spc_v_down = interpolating_func(spc_time_down)
                
                time_arr = spc_time_down
                data_arr = spc_v_down
                
            else:
                
                psp.spi(trange=[t0,tf],level='L3',datatype='spi_sf00',username=sweap_id,password=sweap_pass,last_version=True, no_update=True)
                vel_data_spi = pys.get_data('psp_spi_VEL_RTN_SUN')
                vel_time_arr_spi = vel_data_spi[0]
                vel_data_arr_spi = vel_data_spi[1]
                
                # spi_vr = vel_data_arr_spi[:,0]
                
                spi_r_data = vel_data_arr_spi[:,0]
                spi_t_data = vel_data_arr_spi[:,1]
                spi_n_data = vel_data_arr_spi[:,2]
                
                V_mag_spi = np.sqrt(spi_r_data**2+spi_t_data**2+spi_n_data**2)
                
                psp.spc(trange=[t0,tf], level='L3',username=sweap_id,password=sweap_pass,last_version=True, no_update=True)
                vel_data_spc = pys.get_data('psp_spc_vp_fit_RTN')
                vel_time_arr_spc = vel_data_spc[0]
                vel_data_arr_spc = vel_data_spc[1]
                
                # spc_vr = vel_data_arr_spc[:,0]
                
                spc_r_data = vel_data_arr_spc[:,0]
                spc_t_data = vel_data_arr_spc[:,1]
                spc_n_data = vel_data_arr_spc[:,2]
                
                V_mag_spc = np.sqrt(spc_r_data**2+spc_t_data**2+spc_n_data**2)
            
                spc_v_clean = sliding_median(V_mag_spc,275) #about one minute long windows at max cadence
    
                interpolating_func = interp1d(vel_time_arr_spc, spc_v_clean, kind='linear', fill_value='extrapolate')
            
                # Create a new array of time values with fixed cadence
                spc_time_down = np.arange(vel_time_arr_spc[0], vel_time_arr_spc[-1], 6)
            
                # Interpolate arr_two to the new time values
                spc_v_down = interpolating_func(spc_time_down)
        
                #--------------------------------------------------------------------#
                
                span_check_savename = 'SPAN_SPC_QTN_flags'+'_enc_'+str(i)+'.cdf'
                span_check_savepath = str(Path('~/Documents/SPAN Checks/').expanduser()) + '/'
                
                pys.tplot_restore(span_check_savepath+span_check_savename)
            
                SPAN_QTN_flag = pys.get_data('SPAN_qual_flag')
                SPAN_flag_time = SPAN_QTN_flag[0]
                SPAN_flag = SPAN_QTN_flag[1]
                
                # SPC_QTN_flag = pys.get_data('SPC_qual_flag')
                # SPC_flag_time = SPC_QTN_flag[0]
                # SPC_flag = SPC_QTN_flag[1]
                
                flag_zero_group = group_zeros(SPAN_flag)
                
                bad_span_times = []
                vel_time_construct = np.array([],dtype=float)
                vel_mag_data_construct = np.array([],dtype=float)
                
                # breakpoint()
                bins = np.array([])
                for i in range(len(flag_zero_group)):
                    
                    t0s = SPAN_flag_time[flag_zero_group[i][0]]
                    tfs = SPAN_flag_time[flag_zero_group[i][1]]
                    # edge_times.append((t0,tf))
                    bins = np.append(bins,np.array([t0s,tfs]))
                    # bad_span_times.append((t0s,tfs))
                good_bad = 0 #loop through times when quality flag is good and when its bad. start with bad.
                # bad = 0
                for i in range(1,len(bins)):
                    

                    if i==1:
                        t0i = 10
                        tfi = bins[i]
                    elif i==len(bins)-1:
                        # tf0 = bins[i]
                        tfi = np.inf  
                    else:
                        t0i = bins[i-1]
                        tfi = bins[i]
                        
                    if good_bad == 0:
                        
                        spc_where = np.where((spc_time_down>t0i)&(spc_time_down<tfi))
                        spc_where = spc_where[0]
                        
                        vel_time_construct = np.append(vel_time_construct,spc_time_down[spc_where])
                        vel_mag_data_construct = np.append(vel_mag_data_construct,spc_v_down[spc_where])
                        
                        good_bad = 1 #alternate between good and bad times. Should start with bad.
                        # breakpoint()
                    elif good_bad ==1:
                        
                        spi_where = np.where((vel_time_arr_spi>t0i)&(vel_time_arr_spi<tfi))
                        spi_where = spi_where[0]
                        
                        vel_time_construct = np.append(vel_time_construct,vel_time_arr_spi[spi_where])
                        vel_mag_data_construct = np.append(vel_mag_data_construct,V_mag_spi[spi_where])
                        
                        good_bad = 0
                        
                
                time_arr = vel_time_construct
                data_arr = vel_mag_data_construct
            
            # # breakpoint()
            # if i in [1]: #choose encounters for which to use SPC instead of SPAN. In this case, the first orbit family: Enc 1-3

            #     psp.spc(trange=[t0,tf], level='L3',last_version=True,username=sweap_id,password=sweap_pass, no_update=True)
            #     vel_data = pys.get_data('psp_spc_vp_fit_RTN')
            
            # else:
            #     psp.spi(trange=[t0,tf],level='L3',datatype='spi_sf00',last_version=True,username=sweap_id,password=sweap_pass, no_update=True)
            #     vel_data = pys.get_data('psp_spi_VEL_RTN_SUN')
            
            
            # vel_time_arr = vel_data[0]
            # vel_data_arr = vel_data[1]
            
            # vr = vel_data_arr[:,0]
            # vt = vel_data_arr[:,1]
            # vn = vel_data_arr[:,2]
            
            # V = np.sqrt(vr**2+vt**2+vn**2)
            
            # time_arr = vel_time_arr
            # data_arr = V
            
        
        # vr = vel_data_arr[:,0]
        # vt = vel_data_arr[:,1]
        # vn = vel_data_arr[:,2]
        
        # V = np.sqrt(vr**2+vt**2+vn**2)
        
        # T = data_arr
        
        shape_arr.append(time_arr.shape)
        
        psp.fields(trange=[t0,tf], datatype='ephem_spp_hg', level='l1',last_version=True,username=fields_id,password=fields_pass, no_update=True)
        pos_data = pys.get_data('position') #retrieve PSP position data from tplot variable
        
        
        pos_time_arr = pos_data[0]
        pos_data_arr = pos_data[1]
        
        # pos_time_arr = pos_time_arr[0:len(pos_time_arr)]
        
        x = pos_data_arr[:,0]
        y = pos_data_arr[:,1]
        z = pos_data_arr[:,2]
        
        R = (np.sqrt(x**2+y**2+z**2)-Rs)/Rs #parker spiral source height
        R_true = np.sqrt(x**2+y**2+z**2)/Rs #height from center of sun
        

        R_xp = pos_time_arr
        R_x = time_arr
        R_i = np.interp(R_x,R_xp,R)
        

        Rt_xp = pos_time_arr
        R_x = time_arr
        Rt_i = np.interp(R_x,Rt_xp,R_true)
        
        Rtfull = np.append(Rtfull,Rt_i)
        
        Rt_AU = np.append(Rt_AU,Rt_i*Rs_to_AU)

        datafull = np.append(datafull,data_arr)
        Rfull = np.append(Rfull,R_i)
        timefull = np.append(timefull,time_arr)
        
        
        # if 'dens' in atype:
        #     datafull = datafull*(Rt_AU**2)
        
        # breakpoint()
        
    # print(shape_arr)
    where_ap = np.array([],dtype='int64')
    # R_averages = []
    for k in range(len(q_starts)):
        ap = np.where((timefull>q_start_flt[k])&(timefull<=q_end_flt[k]))
        ap = ap[0]
        where_ap = np.append(where_ap,ap)
        # R_tmp = Rfull[ap]
        # R_avg = np.nanmean(R_tmp)
        # R_averages.append(R_avg)
        
    R_to_hist = np.delete(Rfull,where_ap)
    data_to_hist = np.delete(datafull,where_ap)
    # breakpoint()
    if atype in ptypes:

        if atype == 'panis': #stop laughing
            part_title = 'Proton Temperature Anisotropy'r' ($\frac{T\perp}{T_{||}}$)'
            drange = (0,4)
            
        elif atype == 'ptper':
            part_title = 'Proton Temperature Perpendicular (eV)'
            drange = (0,400)
        elif atype == 'ptpar':
            part_title = 'Proton Temperature Parallel (eV)'
            drange = (0,400)
        elif atype == 'ptemp':
            part_title = 'Proton Temperature (eV)'
            drange = (0,400)
        else:
            part_title = 'Proton Density'
            drange = (0,800)
        
        title_lab = 'Ti'
        
    elif atype in etypes:
        
        if atype == 'eanis':
            part_title = 'Electron Temperature Anisotropy'r' ($\frac{T\perp}{T_{||}}$)'
            drange = (0.5,1.25)
            
        elif atype == 'edrift':
            part_title = 'Electron Core Drift (km/s)'
            drange = (0,100)
        else:
            part_title = 'Electron Temperature (eV)'
            drange = (50,250)
            
        title_lab = 'Te'
    
    
    elif atype in qtntypes:
        if atype == 'qtndens':
            part_title = 'QTN Electron Density'
            drange = (0,800)
        else:
            part_title = 'QTN Electron Core Temperature (eV)'
            drange = (50,250)
    
        title_lab = 'QTN'
    
    else:
        
        part_title = 'Plasma Bulk Velocity Magnitude (km/s)'
        # drange = (50,1000)
        drange = (50,900)
        title_lab = '|Vsw|'
        
        
    if len(enc)>1:
        title = title_lab+' vs R, Enc '+str(enc[0])+' thru '+str(enc[-1])
        enc_lab=''
    else:
        title = title_lab+' vs R, Enc '+str(enc[0])
        enc_lab = ' '+str(enc[0])
    
    breakpoint()
    
    #----------------------------save data vs r-----------------------------#
    if atype=='ptemp':
        savepath = str(Path('~/Documents/Temperature Products/Ions vs R v0/').expanduser()) + '/'
        savename = 'psp_swp_T_vs_R.cdf'
        
        tplot_radial_full = Rfull
        
        tplot_span_temp_full = datafull
        
        tplot_radial_q = Rfull[where_ap]
        
        tplot_span_temp_q = datafull[where_ap]
    
        pys.store_data("SPAN_temp_full", data={'x':tplot_radial_full, 'y':tplot_span_temp_full})
        pys.store_data("SPAN_temp_q", data={'x':tplot_radial_q, 'y':tplot_span_temp_q})
    
        cdf_var_list = ["SPAN_temp_full","SPAN_temp_q"]
        
        pys.tplot_save(cdf_var_list,savepath+savename) #saves the quality flags to a .cdf file
    
    #--------------------------------------#
    
    fig = plt.figure(figsize=(20,9)) 
    axs = fig.add_subplot(111)
    bincount = 25
    
    #--------------histogram for non quiescent regions----------------------#
    
    hist2d,xedge,yedge = np.histogram2d(datafull,Rfull, bins=bincount,range=[drange,[10, enc_radius]])
    # hist2d,xedge,yedge = np.histogram2d(R_to_hist,data_to_hist, bins=40,range=[[10, 50], drange])
    
    hist2d[hist2d<60]=np.nan
    
    histo = np.transpose(hist2d)
    
    xcenters = (xedge[:-1] + xedge[1:]) / 2
    ycenters = (yedge[:-1] + yedge[1:]) / 2
    
    q0_arr = np.array([])
    q1_arr = np.array([])
    q2_arr = np.array([])
    q3_arr = np.array([])
    q4_arr = np.array([])
    for ksj in range(len(histo)):
        
        q0,q1,q2,q3,q4 = calculate_quartiles(histo[ksj,:],xcenters)
        # plt.plot([q1,q2,q3])
        # plt.show()
        
        q0_arr = np.append(q0_arr,q0)
        q1_arr = np.append(q1_arr,q1)
        q2_arr = np.append(q2_arr,q2)
        q3_arr = np.append(q3_arr,q3)
        q4_arr = np.append(q4_arr,q4)
    
    # axs.fill_between(ycenters,q0_arr,q1_arr,color='tab:blue',alpha=0.5,zorder=3)
    o1 = axs.fill_between(ycenters,q1_arr,q3_arr,color='tab:blue',label='Non-Quiescent Velocity Span',alpha=0.85,zorder=3)
    # axs.fill_between(ycenters,q3_arr,q4_arr,color='tab:blue',alpha=0.5,zorder=3)
    # axs.plot(ycenters,q0_arr,color='grey',zorder=4)
    # axs.plot(ycenters,q1_arr,color='black',zorder=4,linewidth=0.75)
    # axs.plot(ycenters,q3_arr,color='black',zorder=4,linewidth=0.75)
    
    o3 = axs.plot(ycenters,q1_arr,color='black',zorder=4,linewidth=1.25, label='1st & 3rd Quartiles')
    o4 = axs.plot(ycenters,q2_arr,color='black',linestyle='dotted',zorder=4,linewidth=3,label='Velocity Median') #median value
    axs.plot(ycenters,q3_arr,color='black',zorder=4,linewidth=1.25)
    
    adiabatic = 1500*ycenters**(-4/3) 
    
    # axs.plot(ycenters,adiabatic,color='red',linestyle='dashed',linewidth=2,zorder=5)
    # axs.plot(ycenters,q4_arr,color='grey',zorder=4)
    
    #--------------histogram for quiescent regions----------------------#
    
    hist2d,xedge,yedge = np.histogram2d(datafull[where_ap],Rfull[where_ap], bins=bincount,range=[drange,[10, enc_radius]])
    # hist2d,xedge,yedge = np.histogram2d(R_to_hist,data_to_hist, bins=40,range=[[10, 50], drange])
    
    hist2d[hist2d<60]=np.nan
    
    histo = np.transpose(hist2d)
    
    xcenters = (xedge[:-1] + xedge[1:]) / 2
    ycenters = (yedge[:-1] + yedge[1:]) / 2
    
    q0_arr = np.array([])
    q1_arr = np.array([])
    q2_arr = np.array([])
    q3_arr = np.array([])
    q4_arr = np.array([])
    for ksj in range(len(histo)):
        
        q0,q1,q2,q3,q4 = calculate_quartiles(histo[ksj,:],xcenters)
        # plt.plot([q1,q2,q3])
        # plt.show()
        
        q0_arr = np.append(q0_arr,q0)
        q1_arr = np.append(q1_arr,q1)
        q2_arr = np.append(q2_arr,q2)
        q3_arr = np.append(q3_arr,q3)
        q4_arr = np.append(q4_arr,q4)

    # axs.fill_between(ycenters,q0_arr,q1_arr,color='tab:orange',alpha=0.5,zorder=4)
    o2 = axs.fill_between(ycenters,q1_arr,q3_arr,color='tab:orange',label='Quiescent Velocity Span',alpha=0.60,zorder=4)
    # axs.fill_between(ycenters,q3_arr,q4_arr,color='tab:orange',alpha=0.5,zorder=3)
    # axs.plot(ycenters,q0_arr,color='grey',zorder=5)
    axs.plot(ycenters,q1_arr,color='black',zorder=5,linewidth=1.25)
    axs.plot(ycenters,q2_arr,color='black',linestyle='dotted',zorder=5,linewidth=3) #median
    axs.plot(ycenters,q3_arr,color='black',zorder=5,linewidth=1.25)
    # axs.plot(ycenters,q4_arr,color='grey',zorder=5)
    
    #--------------finish plotting---------------#

    # X, Y = np.meshgrid(ycenters, xcenters)
    
    # axs.scatter(Rfull,datafull,s=1,color='steelblue',marker=",",label='Full Mission Data',zorder=1,alpha=0.25)
    # axs.scatter(Rfull[where_ap],datafull[where_ap],s=1,color='sandybrown',marker=",",label='Quiescent Regions',zorder=2,alpha=0.25)
    
    # axs.set_title(title,fontsize=36)
    axs.set_title('$V_{sw}$ vs R for Encounters 1 through 18',fontsize=36)
    # axs.set_ylabel(part_title,fontsize=24)
    axs.set_ylabel('Solar Wind Bulk Velocity (km/s)',fontsize=24)
    # axs.set_ylabel('Solar Wind Proton Core Temperature (eV)',fontsize=24)
    axs.set_xlabel('Radial Position of PSP ($R_{\odot}$)',fontsize=24)
    axs.tick_params(axis='both', which='major', labelsize=24)
    # if 'dens' not in atype:
    # axs.set_ylim(drange)
    axs.set_ylim(75,425)
    # axs.set_ylim(0,120)
    # axs.set_xlim(15,55)
    axs.set_xlim(10,65)
    
    handles, labels = plt.gca().get_legend_handles_labels()
    order = [0,3,2,1]
    lgnd = axs.legend([handles[idx] for idx in order],[labels[idx] for idx in order],fontsize=16,loc='upper right',markerscale=10)
    
    # lgnd = axs.legend(handles=[o1,o2,o3,o4],fontsize=16,loc='upper right',markerscale=10)
    # lgnd.legend_handles[0].set_sizes = [10]
    # lgnd.legend_handles[1].set_sizes = [10]
    # lgnd.legend_handles[0]._legmarker.set_markersize(10)
    
    plt.show()
    
def t_anis_beta(enc='all',enc_radius=40):
    
    mu = 4*np.pi*1e-7 #mu naught
    eVtoJ = 1.60218*1e-19 #eV to J
    mp = 1.6726 * 1e-27 #kg
    #kb = 1.380649*10e-23 #boltzmann constant, J/K

    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        enc = list(range(1,19))
        
        title_mod = 'for All Encounters'
        
    if enc == 'no 13':
        enc = list(range(2,13))
        enc.append(14)
        enc.append(15)
        title_mod = 'for All Encounters, no 1 or 13'
        
    if enc == 'no 1':
        enc = list(range(2,15)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        title_mod = 'for All Encounters, no 1'
        
    if type(enc) is int:
        enc = [enc]
        title_mod = 'for Encounter '+str(enc[0])
    
    else:
        title_mod = 'for Encounters '+str(enc[0])+' thru '+str(enc[-1])
    
    # filelist_new = [filelist[i-1] for i in enc]
    
    # #--------------------------Reading in Quiescent Data---------------------------#
    
    # df_list = [pd.read_csv(file) for file in filelist_new]
    
    # df = pd.concat(df_list)
    
    # q_starts = df['start dates'].to_numpy()
    # q_ends = df['end dates'].to_numpy()
    # q_duras = df['duration'].to_numpy()
    
    # q_start_flt = np.array(pys.time_float(q_starts))
    # q_end_flt = np.array(pys.time_float(q_ends))
    
    # # long_check = np.where(q_duras > 3600)
    # # q_start_flt = q_start_flt[long_check]
    # # q_end_flt = q_end_flt[long_check]

    
    #--------------------------Start importing PSP Data-----------------------------#
    
    hpos_path = CONFIG['local_data_dir']+'/fields/l1/ephem_eclipj2000/full_mission/'
    pys.cdf_to_tplot(hpos_path+'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf')
    hpos = pys.get_data('position')
    
    hpos_time_arr = hpos[0]
    hpos_data_arr = hpos[1]
    
    anis_ben_full = np.array([])
    q_anis_ben_full = np.array([])
    non_q_anis_ben_full = np.array([])
    
    beta_par_full = np.array([])
    q_beta_par_full = np.array([])
    non_q_beta_par_full = np.array([])
    
    
    for i in enc:
        
        # print(i)
        
        enc_ind = (i-1)
        
        enc_ends = enc_flt[enc_ind]
        
        enc_str = pys.time_string(enc_ends[0])
        enc_end = pys.time_string(enc_ends[1])
        
        
        # if i == 7:
        #     enc_str ='2021-01-13/04:48:00'
        #     enc_end ='2021-01-18/00:00:00'
        #     enc_ends[0] = pys.time_float('2021-01-13/04:48:00')
        #     enc_ends[1] = pys.time_float('2021-01-18/00:00:00')
            
        
        hpos_where = np.where((hpos_time_arr>enc_ends[0])&(hpos_time_arr<enc_ends[1]))
        hpos_where = hpos_where[0]
        
        hpos_time = hpos_time_arr[hpos_where]
        
        hposx_data = hpos_data_arr[hpos_where,0]
        hposy_data = hpos_data_arr[hpos_where,1]
        hposz_data = hpos_data_arr[hpos_where,2]
        
        R = (np.sqrt(hposx_data**2+hposy_data**2+hposz_data**2)-Rs)/Rs
        
        if type(enc_radius) == int or type(enc_radius) == float:
            
            R_where = np.where(R<enc_radius)
            R_where = R_where[0]
            
            radius_mod = '<'+str(enc_radius)
        
        elif type(enc_radius) == list and len(enc_radius)!=1: #broken for now. Effectively still only uses the outer bound.
            R_where = np.where((R>enc_radius[0]) & (R<enc_radius[1]))
            R_where = R_where[0]
            radius_mod = str(enc_radius[0])+' - '+str(enc_radius[1])
            
        elif type(enc_radius) == list and len(enc_radius)==1:
            R_where = np.where(R<enc_radius[0])
            R_where = R_where[0]
            radius_mod = '<'+str(enc_radius[0])
        
        time_select = hpos_time[R_where]
        # t0p = pys.time_string(time_select[0],fmt='%Y%m%d_%H%M%S')
        # tfp = pys.time_string(time_select[-1],fmt='%Y%m%d_%H%M%S')
        
        t0 = pys.time_string(time_select[0])
        tf = pys.time_string(time_select[-1])
        
        psp.spi(trange=[t0,tf],level='L3',datatype='spi_sf00',last_version=True,username=sweap_id,password=sweap_pass, no_update=True)
        
        # temp_data = pys.get_data('psp_spi_TEMP')
        # temp_time_arr = temp_data[0]
        # temp_data_arr = temp_data[1]
        
        # breakpoint()
        
        pos_data = pys.get_data('psp_spi_SUN_DIST')
        pos_time_arr = pos_data[0]
        pos_data_arr = pos_data[1]
        
        pos_data_arr = pos_data_arr/Rs # convert to solar radii
        
        dens_data = pys.get_data('psp_spi_DENS')
        dens_time_arr = dens_data[0]
        dens_data_arr = dens_data[1]
        
        density = dens_data_arr*1e6 #1/m^3 rather than 1/cm^3
        
        mag_data = pys.get_data('psp_spi_MAGF_INST')
        mag_time_arr = mag_data[0]
        mag_data_arr = mag_data[1]
        
        Bx = mag_data_arr[:,0]
        By = mag_data_arr[:,1]
        Bz = mag_data_arr[:,2]
        
        B = np.sqrt(Bx**2+By**2+Bz**2)*1e-9 #convert to T instead of nT
        
        tens_data = pys.get_data('psp_spi_T_TENSOR_INST')
        tens_time_arr = tens_data[0]
        tens_data_arr = tens_data[1]
        
        
        Txx = tens_data_arr[:,0]
        Tyy = tens_data_arr[:,1]
        Tzz = tens_data_arr[:,2]
        Txy = tens_data_arr[:,3]
        Txz = tens_data_arr[:,4]
        Tyz = tens_data_arr[:,5]
        
        tensor = np.array([[Txx,Txy,Txz],[Txy,Tyy,Tyz],[Txz,Tyz,Tzz]])

        tens_fa = []
        anis_steve = []
        anis_ben = []
        beta_par = []
        beta_perp = []
        alf_vel = []
        t_perp = []
        t_par = []
        # beta_tot = []
        for j in range(len(Bx)):
            rot_mat = david_rot_mat([Bx[j],By[j],Bz[j]])

            rot_inv = inv(rot_mat)
            tmp_tens = np.matmul(rot_mat,tensor[:,:,j]) #first calculation of T' = R T R^-1
            tens_fin = np.matmul(tmp_tens,rot_inv)
            
            tens_fa.append(tens_fin) #temperature tensor rotated to FA coords.
            
            T_perp_tmp = np.array(tens_fin[1,1]+tens_fin[2,2])/2
            T_par_tmp = np.array(tens_fin[0,0])
            T_anis = T_perp_tmp/T_par_tmp
            
            t_perp.append(T_perp_tmp)
            t_par.append(T_par_tmp)
            
            # temp_J = temp_data_arr*eVtoJ
            temp_par_J = T_par_tmp*eVtoJ
            temp_perp_J = T_perp_tmp*eVtoJ
            
            beta_par_tmp = 2*mu*density[j]*temp_par_J/B[j]**2
            beta_perp_tmp = 2*mu*density[j]*temp_perp_J/B[j]**2
            
            alf_vel_tmp = B[j]/np.sqrt(mu*mp*density[j]) #m/s
            alf_vel_tmp = alf_vel_tmp*1e-3 #km/s
            alf_vel.append(alf_vel_tmp)
            
            # beta_tot_tmp =2*mu*density[j]*temp_J/b_mag[j]**2
            
            beta_par.append(beta_par_tmp)
            beta_perp.append(beta_perp_tmp)
            # beta_tot.append(beta_tot_tmp)
            
            anis_ben.append(T_anis)
       
            # anis_da = david_anis([Bx,By,Bz],tens_val_tmp)
            
            anis_da = steven_anis([Bx[j],By[j],Bz[j]],tensor[:,:,j])
            anis_steve.append(anis_da)
            
        
        anis_time = tens_time_arr
        anis_steve = np.array(anis_steve)
        anis_ben = np.array(anis_ben)
        beta_par = np.array(beta_par)
        beta_perp = np.array(beta_perp)
        alf_vel = np.array(alf_vel)
        t_perp = np.array(t_perp)
        t_par = np.array(t_par)
        
        # breakpoint()
        
        anis_save_path = str(Path('~/Documents/Temperature Products/Ions v1/').expanduser()) + '/'
        anis_save_name = 'enc_'+str(i)+'_ion_thermal_products.cdf'

        pys.store_data("position_Rs",data={'x':anis_time, 'y':pos_data_arr})

        pys.store_data("T_anisotropy_ben", data={'x':anis_time, 'y':anis_ben})
        pys.store_data("T_anisotropy_steve", data={'x':anis_time, 'y':anis_steve})
        pys.store_data("T_perp", data={'x':anis_time, 'y':t_perp})
        pys.store_data("T_par", data={'x':anis_time, 'y':t_par})
        # pys.tplot_save('T_anisotropy',anis_save_path+anis_save_name)
        
        pys.store_data("beta_par", data={'x':anis_time, 'y':beta_par})
        pys.store_data("beta_perp", data={'x':anis_time, 'y':beta_perp})
        # pys.tplot_save('beta_par',beta_save_path+beta_save_name)
        
        pys.store_data("alfven_vel",data={'x':anis_time,'y':alf_vel})
        
        # pys.store_data("psp_spi_VEL_RTN_SUN",data={'x':vel_time_arr,'y':vel_data_arr})
        
        cdf_var_list = ["position_Rs","T_anisotropy_ben","T_anisotropy_steve","T_perp","T_par","beta_par","beta_perp","alfven_vel","psp_spi_VEL_RTN_SUN"]
        
        pys.tplot_save(cdf_var_list,anis_save_path+anis_save_name) #saves the temperature anisotropy and plasma betas to a .cdf file

def brazil(enc='no 1',enc_radius=45,plot='all'):
    print()
    print("YOU ARE GOING TO BRAZIL!")
    print()
    
    for meme in brazil_text():
        print(meme)
        time.sleep(0.025)
    print()
    
    time.sleep(0.75)

    # fp = findpeaks()

    mu = 4*np.pi*1e-7 #mu naught
    eVtoJ = 1.60218*1e-19 #eV to J
    #kb = 1.380649*10e-23 #boltzmann constant, J/K
    
    #----------------------Organizing CSVs for in Data-------------------------#
    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    # csv_names = os.listdir(csv_path)
    # csv_names.remove('.DS_Store')
    
    csv_names = glob.glob(csv_path+'*_raw.csv')
    
    enc_tag = []
    for i in csv_names:
        
        a = re.findall(r'\d+',i[25:])
        enc_tag.append(int(a[0]))
    
    csv_names = sort_list(csv_names,enc_tag)
    enc_tag = sort_list(enc_tag,enc_tag)
    
    # filelist = []
    # for j in csv_names:
    #     j = csv_path+j
    #     filelist.append(j)
    
    filelist = csv_names
    
    # breakpoint()
        
    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        enc = list(range(1,23))
        
        title_mod = 'for All Encounters'
        
    if enc == 'no 13':
        enc = list(range(2,13))
        enc.append(14)
        enc.append(15)
        enc.append(16)
        title_mod = 'for All Encounters, no 1 or 13'
        
    if enc == 'no 1':
        enc = list(range(2,23)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        title_mod = 'for All Encounters, no 1'
        
    if type(enc) is int:
        enc = [enc]
        title_mod = 'for Encounter '+str(enc[0])
    
    else:
        title_mod = 'for Encounters '+str(enc[0])+' thru '+str(enc[-1])
    
    enc_kept = encs_with_thermal_products(enc)
    if enc_kept != list(enc):
        enc = enc_kept
        title_mod = 'for Encounters '+str(enc[0])+' thru '+str(enc[-1])
    
    filelist_new = [filelist[i-1] for i in enc]
    
    #--------------------------Reading in Quiescent Data---------------------------#
    
    df_list = [pd.read_csv(file) for file in filelist_new]
    
    df = pd.concat(df_list)
    
    q_starts = df['start dates'].to_numpy()
    q_ends = df['end dates'].to_numpy()
    q_duras = df['duration'].to_numpy()
    
    q_start_flt = np.array(pys.time_float(q_starts))
    q_end_flt = np.array(pys.time_float(q_ends))
    
    # long_check = np.where(q_duras > 3600)
    # q_start_flt = q_start_flt[long_check]
    # q_end_flt = q_end_flt[long_check]

    
    #--------------------------Start importing PSP Data-----------------------------#
    
    # hpos_path = CONFIG['local_data_dir']+'/fields/l1/ephem_eclipj2000/full_mission/'
    # pys.cdf_to_tplot(hpos_path+'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf')
    # hpos = pys.get_data('position')
    
    # hpos_time_arr = hpos[0]
    # hpos_data_arr = hpos[1]

    pos_full = np.array([])
    q_pos_full = np.array([])
    non_q_pos_full = np.array([])
    
    time_full = np.array([])
    q_time_full = np.array([])
    non_q_time_full = np.array([])
    
    anis_ben_full = np.array([])
    q_anis_ben_full = np.array([])
    non_q_anis_ben_full = np.array([])
    
    beta_par_full = np.array([])
    q_beta_par_full = np.array([])
    non_q_beta_par_full = np.array([])
    
    alfven_full = np.array([])
    q_alfven_full = np.array([])
    non_q_alfven_full = np.array([])
    
    alfvenicity_full = np.array([])
    q_alfvenicity_full = np.array([])
    non_q_alfvenicity_full = np.array([])
    
    t_perp_full = np.array([])
    q_t_perp_full = np.array([])
    non_q_t_perp_full = np.array([])
    
    for i in enc:
        
        # print(i)
        
        enc_ind = (i-1)
        
        enc_ends = enc_flt[enc_ind]
        
        enc_str = pys.time_string(enc_ends[0])
        enc_end = pys.time_string(enc_ends[1])
        
        
        radius_mod = '<'+str(enc_radius)
        
        
        anis_save_path = str(Path('~/Documents/Temperature Products/Ions v1/').expanduser()) + '/'
        anis_save_name = 'enc_'+str(i)+'_ion_thermal_products.cdf'
        
        
        pys.tplot_restore(anis_save_path+anis_save_name)
        
        pos_data = pys.get_data('position_Rs')
        pos_time_arr = pos_data[0]
        pos_data_arr = pos_data[1]
        
        anis_data = pys.get_data('T_anisotropy_ben')
        anis_time_arr = anis_data[0]
        anis_data_arr = anis_data[1]

        t_perp_data = pys.get_data('T_perp')
        t_perp_time_arr = t_perp_data[0]
        t_perp_data_arr = t_perp_data[1]
        
        beta_par_data = pys.get_data('beta_par')
        beta_par_time_arr = beta_par_data[0]
        beta_par_data_arr = beta_par_data[1]
        
        alfven_data = pys.get_data('alfven_vel')
        alfven_time_arr = alfven_data[0]
        alfven_vel_arr = alfven_data[1]
        
        vel_data = pys.get_data('psp_spi_VEL_RTN_SUN')
        vel_time_arr = vel_data[0]
        vel_data_arr = vel_data[1]
        
        vr = vel_data_arr[:,0]
        vt = vel_data_arr[:,1]
        vn = vel_data_arr[:,2]
        
        V = np.sqrt(vr**2+vt**2+vn**2)
        
        # breakpoint()
        
        pos_where = np.where(pos_data_arr<enc_radius) #find where in the data is below the set radial cutoff
        pos_where = pos_where[0]
        
        anis_time = anis_time_arr[pos_where]
        position = pos_data_arr[pos_where]
        anis_ben = anis_data_arr[pos_where]
        beta_par = beta_par_data_arr[pos_where]
        alfven = alfven_vel_arr[pos_where]
        vel_mag = V[pos_where]
        t_perp = t_perp_data_arr[pos_where]
        
        icme_start = pys.time_float('2022-09-06/15:25')
        icme_end = pys.time_float('2022-09-07/12:25')
        
        # icme_where = np.where(((anis_time>icme_start)&(anis_time<icme_end)))
        icme_where = np.where(~((anis_time>icme_start)&(anis_time<icme_end)))
        icme_where = icme_where[0]
        icme_where_check = len(icme_where)
        
        if icme_where_check > 0:
            
            anis_time = anis_time[icme_where]
            position = position[icme_where]
            anis_ben = anis_ben[icme_where]
            beta_par = beta_par[icme_where]
            alfven = alfven[icme_where]
            vel_mag = vel_mag[icme_where]
            t_perp = t_perp[icme_where]
        
        
        
        alfvenicity = vel_mag/alfven

        q_time = np.array([],dtype=float)
        q_pos = np.array([],dtype=float)
        q_anis_ben = np.array([],dtype=float)
        q_beta_par = np.array([],dtype=float)
        q_alfven = np.array([],dtype=float)
        q_alfvenicity = np.array([],dtype=float)
        q_t_perp = np.array([],dtype=float)
        
        non_q_where = []
        for k in range(len(q_start_flt)):
            
            q_where = np.where((anis_time>q_start_flt[k])&(anis_time<q_end_flt[k]))
            q_where = q_where[0]
            
            
            """!!!"""
            non_q_where.append(q_where)
            """!!!"""
            
            if len(q_where) != 0:
                
                q_time = np.append(q_time,anis_time[q_where])
                q_pos = np.append(q_pos,position[q_where])
                q_anis_ben = np.append(q_anis_ben,anis_ben[q_where])
                q_beta_par = np.append(q_beta_par,beta_par[q_where])
                q_alfven = np.append(q_alfven,alfven[q_where])
                q_alfvenicity = np.append(q_alfvenicity,alfvenicity[q_where])
                q_t_perp = np.append(q_t_perp,t_perp[q_where])
        
        non_where = np.where(~np.isin(anis_time, q_time))
        non_q_time = anis_time[non_where[0]]
        non_q_pos = position[non_where[0]]
        non_q_anis_ben = anis_ben[non_where[0]]
        non_q_beta_par = beta_par[non_where[0]]
        non_q_alfven = alfven[non_where[0]]
        non_q_alfvenicity = alfvenicity[non_where[0]]
        non_q_t_perp = t_perp[non_where[0]]
        
        time_full = np.append(time_full,anis_time)
        q_time_full = np.append(q_time_full,q_time)
        non_q_time_full = np.append(non_q_time_full,non_q_time)
            
        pos_full = np.append(pos_full,position)
        q_pos_full = np.append(q_pos_full,q_pos)
        non_q_pos_full = np.append(non_q_pos_full,non_q_pos)
        
        anis_ben_full = np.append(anis_ben_full,anis_ben)
        q_anis_ben_full = np.append(q_anis_ben_full,q_anis_ben)
        non_q_anis_ben_full = np.append(non_q_anis_ben_full,non_q_anis_ben)
        
        beta_par_full = np.append(beta_par_full,beta_par)
        q_beta_par_full = np.append(q_beta_par_full,q_beta_par)
        non_q_beta_par_full = np.append(non_q_beta_par_full,non_q_beta_par)
        
        alfven_full = np.append(alfven_full,alfven)
        q_alfven_full = np.append(q_alfven_full,q_alfven)
        non_q_alfven_full = np.append(non_q_alfven_full,non_q_alfven)
        
        alfvenicity_full = np.append(alfvenicity_full,alfvenicity)
        q_alfvenicity_full = np.append(q_alfvenicity_full,q_alfvenicity)
        non_q_alfvenicity_full = np.append(non_q_alfvenicity_full,non_q_alfvenicity)
        
        t_perp_full = np.append(t_perp_full,t_perp)
        q_t_perp_full = np.append(q_t_perp_full,q_t_perp)
        non_q_t_perp_full = np.append(non_q_t_perp_full,non_q_t_perp)
        
        
        if plot in ['both','encs']:
        
            fig = plt.figure(figsize=(20,10))
            
            y_datas = [q_anis_ben,non_q_anis_ben]
            x_datas = [q_beta_par,non_q_beta_par]
            labels = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
            titles = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
            # cmaps = ['autumn','winter']
            # colors = ['tab:orange','tab:blue']
            cmaps = ['autumn','autumn']
            colors = ['tab:blue','tab:blue']
            
            inst_x = np.logspace(np.log10(0.0001), np.log10(50.0),200)
            
            a1 = 0.65
            b1 = 0.4
            beta01 = -0.0004
            inst_anis_ion_cyc = (1 + a1/(inst_x-beta01)**b1) #Ion Cyclotron Instability, Hellinger 2006
            
            a2 = 0.77
            b2 = 0.76
            beta02 = -0.016
            inst_anis_mirror = (1 + a2/(inst_x-beta02)**b2) #Mirror Instability, Hellinger 2006
            
            a3 = -0.47
            b3 = 0.53
            beta03 = 0.59
            inst_anis_par_firehose = (1 + a3/(inst_x-beta03)**b3) #Oblique Firehose Instability, Hellinger 2006
             
            a4 = -1.4
            b4 = 1
            beta04 = -0.11
            inst_anis_obl_firehose = (1 + a4/(inst_x-beta04)**b4) #Oblique Firehose Instability, Hellinger 2006
            
            fig.suptitle("Brazil Plots for Encounter "+str(i)+" ("+radius_mod+" $R_{\odot}$)",fontsize=36)
            
            for ii in range(2):
            
                axs = fig.add_subplot(1,2,ii+1)
            
                y_space = np.logspace(np.log10(0.1), np.log10(10.0), 70)
                x_space = np.logspace(np.log10(0.0001), np.log10(30.0), 70)
                hist2d,xedge,yedge = np.histogram2d(x_datas[ii],y_datas[ii], bins=(x_space,y_space))
                # hist2d,xedge,yedge = np.histogram2d(q_beta_par,q_anis_ben, bins=(x_space,y_space))
                # hist2d,xedge,yedge = np.histogram2d(beta_par,anis_ben, bins=(x_space,y_space))
                histo = np.transpose(hist2d)
                
                xcenters = (xedge[:-1] + xedge[1:]) / 2
                ycenters = (yedge[:-1] + yedge[1:]) / 2
        
                r_contour = axs.contour(xcenters,ycenters,histo, cmap=cmaps[ii], vmin=20, levels=10,zorder=2)
                # cb = fig.colorbar(r_contour)
                # fig1.colorbar(CS)
        
                delete_contour(r_contour,1)
        
                axs.scatter(x_datas[ii],y_datas[ii],marker=',',color=colors[ii],label=labels[ii],s=1)
                
                axs.plot(inst_x,inst_anis_ion_cyc,linestyle='-',zorder=3,color='black',label='Ion Cyclotron Instability')
                # axs.plot(inst_x,inst_anis_mirror,linestyle='-',zorder=4,color='red',label='Mirror Instability')
                axs.plot(inst_x,inst_anis_par_firehose,linestyle='-',zorder=5,color='lime',label='Parallel Firehose')
                # print('yeet')
                # axs.plot(inst_x,inst_anis_obl_firehose,linestyle='-',zorder=6,color='firebrick',label='Oblique Firehose')
                
                axs.set_title(titles[ii],fontsize=32)
                axs.set_ylabel('Temperature Anisotropy',fontsize=32)
                axs.set_xlabel('Plasma Beta Parallel',fontsize=32)
                axs.tick_params(axis='both', which='major', labelsize=32)
                axs.set_xlim(0.0001,50)
                axs.set_ylim(0.1,10)
                
    
                axs.set_xscale("log")
                axs.set_yscale("log")
                axs.grid()
                
                axs.tick_params(width=3, length=7)
                if ii ==1:
                    # axs.sharex()
                    # print('pizza')
                    # axs.tick_params('y', labelbottom=False)
                    axs.set_yticks([])
                    axs.set_ylabel('')
                
            
            plt.subplots_adjust(wspace=0.01, hspace=0)
            # leg = axs.legend(fontsize=20,loc='upper right')
            plt.tight_layout()
            plt.show()
            
            plt.clf()
            plt.cla()
            plt.close('all')
            plt.close(fig)
        
    # breakpoint()
        
    q_peaks = []
    non_q_peaks = []
    x_errs_q = []
    y_errs_q = []
    x_errs_non_q = []
    y_errs_non_q = []
    
    if plot in ['both','all']:
        
        fig = plt.figure(figsize=(10,10))
        # fig = plt.figure(figsize=(20,10))
        
        y_datas = [q_anis_ben_full,non_q_anis_ben_full]
        x_datas = [q_beta_par_full,non_q_beta_par_full]
        c_datas = [q_alfvenicity_full,non_q_alfvenicity_full]
        labels = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
        titles = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
        # cmaps = ['autumn','winter']
        # colors = ['tab:orange','tab:blue']
        cmaps = ['autumn','autumn']
        colors = ['tab:blue','tab:blue']
        
        
        inst_x = np.logspace(np.log10(0.0001), np.log10(50.0),200)
        
        a1 = 0.65
        b1 = 0.4
        beta01 = -0.0004
        inst_anis_ion_cyc = (1 + a1/(inst_x-beta01)**b1) #Ion Cyclotron Instability Hellinger 2006
        
        a2 = 0.77
        b2 = 0.76
        beta02 = -0.016
        inst_anis_mirror = (1 + a2/(inst_x-beta02)**b2) #Mirror Instability Hellinger 2006
        
        a3 = -0.47
        b3 = 0.53
        beta03 = 0.59
        inst_anis_par_firehose = (1 + a3/(inst_x-beta03)**b3) #Oblique Firehose Instability Hellinger 2006
         
        a4 = -1.4
        b4 = 1
        beta04 = -0.11
        inst_anis_obl_firehose = (1 + a4/(inst_x-beta04)**b4) #Oblique Firehose Instability Hellinger 2006
        
        
        # fig.suptitle("Brazil Plots "+title_mod+" ("+radius_mod+" Rs)",fontsize=36)
        fig.suptitle("$\mathcal{R}$ vs $β_{\parallel p}$ for ICME wake",fontsize=36)
        
        # breakpoint()
        # gs=gridspec.GridSpec(1,3, width_ratios=[4,4,0.2])
        gs=gridspec.GridSpec(1,2, width_ratios=[4,0.2])
        # for ii in range(2):
        for ii in range(1):
        
            axs = fig.add_subplot(gs[ii])
        
            y_space = np.logspace(np.log10(0.1), np.log10(10.0), 28)
            x_space = np.logspace(np.log10(0.0001), np.log10(30.0), 28)
            hist2d,xedge,yedge = np.histogram2d(x_datas[ii],y_datas[ii], bins=(x_space,y_space))
            histo = np.transpose(hist2d)
            
            xcenters = (xedge[:-1] + xedge[1:]) / 2
            ycenters = (yedge[:-1] + yedge[1:]) / 2
            
            #----------check where peak is-----------#
            
            # Finding the index of the maximum value in the flattened array
            max_index_flat = np.argmax(histo)
            
            # Converting the flattened index into 2D indices
            max_index_2d = np.unravel_index(max_index_flat, histo.shape)
            
            # main_peak = peak_array[0]
            main_peak_y = max_index_2d[0] #y-coordinate of the main peak
            main_peak_x = max_index_2d[1] #x-coordinate of the main peak
  
            main_peak_x_hist = histo[main_peak_y,:] #nets you the 1d histogram along the x axis at peak y-position
            main_peak_y_hist = histo[:,main_peak_x] #nets you the 1d histogram along the y axis at peak x-position
            
            spline_x = UnivariateSpline(xcenters, main_peak_x_hist-np.max(main_peak_x_hist)/2, s=0) #find FWHM of x 
            spline_y = UnivariateSpline(ycenters, main_peak_y_hist-np.max(main_peak_y_hist)/2, s=0) #and y coordinates
            
            r1x, r2x = spline_x.roots()[:2]
            r1y, r2y = spline_y.roots()[:2]
            
            if ii == 0:
                q_peaks.append([xcenters[main_peak_x],ycenters[main_peak_y]])
                x_errs_q.append([r1x,r2x])
                y_errs_q.append([r1y,r2y])
                # print([xcenters[main_peak_x],ycenters[main_peak_y]])
            else:
                non_q_peaks.append([xcenters[main_peak_x],ycenters[main_peak_y]])
                x_errs_non_q.append([r1x,r2x])
                y_errs_non_q.append([r1y,r2y])
            
            #--------------------------------------#

            r_contour = axs.contour(xcenters,ycenters,histo, cmap=cmaps[ii], vmin=20, levels=10,zorder=2)
            # cb = fig.colorbar(r_contour)
            # fig1.colorbar(CS)
    
            delete_contour(r_contour,1)
    
            sct = axs.scatter(x_datas[ii],y_datas[ii],marker=',',c=c_datas[ii],s=1,zorder=1,cmap='rainbow',vmax=6)
            # axs.scatter(x_datas[ii],y_datas[ii],marker=',',color=colors[ii],s=1,zorder=1)
            
            axs.plot(inst_x,inst_anis_ion_cyc,linestyle='-',zorder=3,color='black',label='Ion Cyclotron Instability')
            # axs.plot(inst_x,inst_anis_mirror,linestyle='-',zorder=4,color='red',label='Mirror Instability')
            axs.plot(inst_x,inst_anis_par_firehose,linestyle='-',zorder=5,color='brown',label='Parallel Firehose')
            # axs.plot(inst_x,inst_anis_obl_firehose,linestyle='-',zorder=6,color='firebrick',label='Oblique Firehose')
  
            # axs.axvline(x = 1, color = 'grey', linestyle = 'dashed', label = 'axvline - full height')
            # axs.axhline(y = 1, color = 'grey', linestyle = 'dashed', label = 'axvline - full height')
            # axs.scatter(q_beta_par_full,q_anis_ben_full,marker=',',color='tab:orange',label='Quiescent Solar Wind',s=1)
            
            # axs.set_title(titles[ii],fontsize=32)
            axs.set_ylabel('Temperature Anisotropy ($\mathcal{R}$)',fontsize=32)
            axs.set_xlabel('Plasma Beta Parallel ($β_{\parallel p}$)',fontsize=32)
            axs.tick_params(axis='both', which='major', labelsize=32)
            if ii ==0:
                axs.tick_params(axis='both', which='minor', size=6)
            
            # axs.set_xlim(0.0001,50)
            # axs.set_ylim(0.1,10)
            
            axs.set_xlim(0.002,30)
            axs.set_ylim(0.08,12)
                
            axs.set_xscale("log")
            axs.set_yscale("log")
            axs.grid()
            
            axs.tick_params(width=3, length=7)
            if ii ==1:
                for tick in axs.yaxis.get_major_ticks():
                    tick.tick1line.set_visible(False)
                    tick.tick2line.set_visible(False)
                    tick.label1.set_visible(False)
                    tick.label2.set_visible(False)
                axs.set_yticklabels([])
                axs.set_ylabel('')
            
        # ax3 = plt.subplot(gs[2])
        ax3 = plt.subplot(gs[1])
        
        cb = plt.colorbar(sct,cax=ax3)
        cb.set_label("Alfvén Mach Number  ($V_{sw}/V_{Alf}$)",fontsize=24)
        for t in cb.ax.get_yticklabels():
             t.set_fontsize(24)
        # plt.colorbar()
        plt.subplots_adjust(wspace=0.01, hspace=0)
        leg = axs.legend(fontsize=16,loc='upper right',markerscale=5)
        
        plt.show()
        
        plt.clf()
        plt.cla()
        plt.close('all')
        plt.close(fig)
        
        
        
    if plot in ['both','radial']:
        

        
        radial_bins = [[8,15],[15,25],[25,35],[35,45]]
        # radial_bins = [[35,45],[25,35],[15,25],[8,15]]
        n_rads = len(radial_bins)
        # radial_bins = [[13,20],[20,30],[30,40]]
        r_labs_in = ['8','15','25','35']
        r_labs_out = ['15','25','35','45']
        
        r_labs_in.reverse()
        r_labs_out.reverse()
        # breakpoint()
        
        lab_pos = [0.21,0.4,0.6,0.78]
        title_pos= [0.32, 2*0.35]
        fig = plt.figure(figsize=(10,20))
        
        
        gs=gridspec.GridSpec(4,3, width_ratios=[5,5,0.2])
        
        for j in range(len(radial_bins)): 
        
            bins = radial_bins[j]
            
            tplot_savename = 'Brazil_data_'+str(bins[0])+'_to_'+str(bins[1])+'_Rs.cdf'
            tplot_savepath = str(Path('~/Documents/BrazilPlots/').expanduser()) + '/'   
            
            q_rad_where = np.where((q_pos_full>bins[0])&(q_pos_full<bins[1]))
            q_rad_where = q_rad_where[0]
            
            non_q_rad_where = np.where((non_q_pos_full>bins[0])&(non_q_pos_full<bins[1]))
            non_q_rad_where = non_q_rad_where[0]
            
            title_mod = "for radial distances "
            radial_mod = "of "+str(bins[0])+" through "+str(bins[1])
        
            q_times_rad_bins = q_time_full[q_rad_where]
            non_q_times_rad_bins = non_q_time_full[non_q_rad_where]
        
            q_anis_rad_bins = q_anis_ben_full[q_rad_where]
            non_q_anis_rad_bins = non_q_anis_ben_full[non_q_rad_where]
            
            q_beta_rad_bins = q_beta_par_full[q_rad_where]
            non_q_beta_rad_bins = non_q_beta_par_full[non_q_rad_where]
            
            q_alfvenicity_rad_bins = q_alfvenicity_full[q_rad_where]
            non_q_alfvenicity_rad_bins = non_q_alfvenicity_full[non_q_rad_where]
            
            q_t_perp_rad_bins = q_t_perp_full[q_rad_where]
            non_q_t_perp_rad_bins = non_q_t_perp_full[non_q_rad_where]
            
            y_datas = [q_anis_rad_bins,non_q_anis_rad_bins]
            x_datas = [q_beta_rad_bins,non_q_beta_rad_bins]
            c_datas = [q_alfvenicity_rad_bins,non_q_alfvenicity_rad_bins]
            
            pys.store_data("q_region_times",data={'x':q_times_rad_bins, 'y':q_times_rad_bins})
            
            pys.store_data("non_q_region_times",data={'x':non_q_times_rad_bins, 'y':non_q_times_rad_bins})
            
            pys.store_data("q_region_brazil", data={'x':q_beta_rad_bins, 'y':q_anis_rad_bins})

            pys.store_data("non_q_region_brazil",data={'x':non_q_beta_rad_bins, 'y':non_q_anis_rad_bins})
            
            pys.store_data("q_color_scale",data={'x':q_alfvenicity_rad_bins, 'y':q_alfvenicity_rad_bins})

            pys.store_data("non_q_color_scale",data={'x':non_q_alfvenicity_rad_bins, 'y':non_q_alfvenicity_rad_bins}) #stores last random bin set
            
            pys.store_data("q_t_perp",data={'x':q_times_rad_bins, 'y':q_t_perp_rad_bins})
            
            pys.store_data("non_q_t_perp",data={'x':non_q_times_rad_bins, 'y':non_q_t_perp_rad_bins})
            
            cdf_var_list = ["q_region_times","non_q_region_times","q_region_brazil","non_q_region_brazil","q_color_scale","non_q_color_scale","q_t_perp","non_q_t_perp"]
            
            pys.tplot_save(cdf_var_list,tplot_savepath+tplot_savename)
            
            labels = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
            titles = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
            # cmaps = ['autumn','winter']
            # colors = ['tab:orange','tab:blue']
            cmaps = ['autumn','autumn']
            colors = ['tab:blue','tab:blue']
            
            inst_x = np.logspace(np.log10(0.0001), np.log10(50.0),200)
            
            a1 = 0.65
            b1 = 0.4
            beta01 = -0.0004
            inst_anis_ion_cyc = (1 + a1/(inst_x-beta01)**b1) #Ion Cyclotron Instability, Hellinger 2006
            
            a2 = 0.77
            b2 = 0.76
            beta02 = -0.016
            # beta02 = 0
            inst_anis_mirror = (1 + a2/(inst_x-beta02)**b2) #Mirror Instability, Hellinger 2006
            
            a3 = -0.47
            b3 = 0.53
            beta03 = 0.59
            inst_anis_par_firehose = (1 + a3/(inst_x-beta03)**b3) #Oblique Firehose Instability, Hellinger 2006
             
            a4 = -1.4
            b4 = 1
            beta04 = -0.11
            inst_anis_obl_firehose = (1 + a4/(inst_x-beta04)**b4) #Oblique Firehose Instability, Hellinger 2006
            
            for ii in range(2):
            
                axs = fig.add_subplot(gs[3*j+ii])
                
                # print(3*j+ii)
            
                y_space = np.logspace(np.log10(0.1), np.log10(10.0), 30)
                x_space = np.logspace(np.log10(0.0001), np.log10(30.0), 30)
                hist2d,xedge,yedge = np.histogram2d(x_datas[ii],y_datas[ii], bins=(x_space,y_space))
                # hist2d,xedge,yedge = np.histogram2d(q_beta_par,q_anis_ben, bins=(x_space,y_space))
                # hist2d,xedge,yedge = np.histogram2d(beta_par,anis_ben, bins=(x_space,y_space))
                histo = np.transpose(hist2d)
                
                xcenters = (xedge[:-1] + xedge[1:]) / 2
                ycenters = (yedge[:-1] + yedge[1:]) / 2
        
                r_contour = axs.contour(xcenters,ycenters,histo, cmap=cmaps[ii], vmin=20, levels=6,zorder=2)
                # cb = fig.colorbar(r_contour)
                # fig1.colorbar(CS)
        
                delete_contour(r_contour,1)
                sct = axs.scatter(x_datas[ii],y_datas[ii],marker=',',c=c_datas[ii],s=1,zorder=1,cmap='rainbow',vmax=6)
                # axs.scatter(x_datas[ii],y_datas[ii],marker=',',color=colors[ii],s=1,zorder=1)
                
                axs.plot(inst_x,inst_anis_ion_cyc,linestyle='-',zorder=3,color='black',label='Ion Cyclotron Instability')
                axs.plot(inst_x,inst_anis_mirror,linestyle='-',zorder=4,color='blue',label='Mirror Instability')
                axs.plot(inst_x,inst_anis_par_firehose,linestyle='-',zorder=5,color='lime',label='Parallel Firehose')
                # axs.plot(inst_x,inst_anis_obl_firehose,linestyle='-',zorder=6,color='firebrick',label='Oblique Firehose')
      
                # axs.axvline(x = 1, color = 'grey', linestyle = 'dashed', label = 'axvline - full height')
                # axs.axhline(y = 1, color = 'grey', linestyle = 'dashed', label = 'axvline - full height')
                # axs.scatter(q_beta_par_full,q_anis_ben_full,marker=',',color='tab:orange',label='Quiescent Solar Wind',s=1)
                
                # axs.set_title(titles[ii],fontsize=32)
                # axs.set_ylabel('Temperature Anisotropy',fontsize=32)
                # axs.set_xlabel('Plasma Beta Parallel',fontsize=32)

                axs.tick_params(axis='both', which='major', labelsize=24)
                axs.set_xlim(0.002,30)
                axs.set_ylim(0.08,12)

                axs.set_xscale("log")
                axs.set_yscale("log")
                axs.grid()
                
                axs.tick_params(width=3, length=7)
                
                if j == 0:
                    fig.text(title_pos[ii],0.888, (labels[ii]), ha="center", va="center",fontsize=22)
                    fig.text(0.5,0.91,'Brazil Plots vs $R_{\odot}$',ha="center", va="center",fontsize=28)
                    fig.text(0.5,0.09,'Plasma Beta Parallel',ha="center", va="center",fontsize=22)
                    fig.text(0.01,0.5,'Ion Temperature Anisotropy',ha="center", va="center", rotation=90,fontsize=24)
                
                if ii ==1:
                    for tick in axs.yaxis.get_major_ticks():
                        tick.tick1line.set_visible(False)
                        tick.tick2line.set_visible(False)
                        tick.label1.set_visible(False)
                        tick.label2.set_visible(False)
                    axs.set_yticklabels([])
                    axs.set_ylabel('')
                    
                if j!=n_rads-1:
                    for tick in axs.xaxis.get_major_ticks():
                        tick.tick1line.set_visible(False)
                        tick.tick2line.set_visible(False)
                        tick.label1.set_visible(False)
                        tick.label2.set_visible(False)
                    axs.set_xticklabels([])
                    axs.set_xlabel('')
                
            
            fig.text(-0.1,lab_pos[j], (r_labs_out[j]+" $R_{\odot}$ \n - \n "+r_labs_in[j]+" $R_{\odot}$"), ha="center", va="center", rotation=12,fontsize=24)
            
            ax3 = plt.subplot(gs[3*j+ii+1])
            
            cb = plt.colorbar(sct,cax=ax3)
            cb.set_label("Alfvenicity  $V_{sw}/V_{Alf}$",fontsize=20)
            for t in cb.ax.get_yticklabels():
                  t.set_fontsize(20)
                
            
        plt.subplots_adjust(wspace=0.02, hspace=0.01)
        leg = axs.legend(fontsize=16,loc='upper right',markerscale=5)
        
        plt.show()
        
        plt.clf()
        plt.cla()
        plt.close('all')
        plt.close(fig)
            
            
        """
        if plotstyle == 'radial':
            
            for k in range(n_types):
                # print(k)
                
                # q_data_full = data_types[k]
                # non_q_data_full = data_types[k]
                
                q_data_single = q_data_full[:,k]
                non_q_data_single = non_q_data_full[:,k]
                
                n_bin_single = n_bins_list[k]
                drange_single = drange_list[k]
                
                for j in range(n_rads):
                    
                    rad_bins = radial_bins[j]
                    
                    q_rad_where = np.where((q_pos_full>rad_bins[0])&(q_pos_full<rad_bins[1]))
                    q_rad_where = q_rad_where[0]
                    
                    non_q_rad_where = np.where((non_q_pos_full>rad_bins[0])&(non_q_pos_full<rad_bins[1]))
                    non_q_rad_where = non_q_rad_where[0]
                    
                    q_ave_where = np.where((q_pos_average_full>rad_bins[0])&(q_pos_average_full<rad_bins[1]))
                    q_ave_where = q_ave_where[0]
                    
                    q_range_num = len(q_ave_where)
                    
                    title_mod = "for radial distances of "+str(rad_bins[0])+" - "+str(rad_bins[1])
                    
                    q_data_rad_bins = q_data_single[q_rad_where]
                    non_q_data_rad_bins = non_q_data_single[non_q_rad_where]
                    
                    # breakpoint()
                    
                    q_mean = np.nanmean(q_data_rad_bins)
                    non_q_mean = np.nanmean(non_q_data_rad_bins)
                    
                    q_med = np.nanmedian(q_data_rad_bins)
                    non_q_med = np.nanmedian(non_q_data_rad_bins)
                    
                    
                    x_datas = [non_q_data_rad_bins,q_data_rad_bins]
            
                    labels = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']
                    titles = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']
            
                    cmaps = ['autumn','autumn']
                    colors = ['tab:blue','tab:orange']
                    
            
                    
                    # axs = fig.add_subplot(1,1,1)
                    # print(j+k+1)
                    index = n_types*j+1+k
                    # if k ==0:
                    axs = fig.add_subplot(n_rads,n_types,index)
                    # axs = fig.add_subplot(n_rads,1,j+1)
                    
                    bins = np.linspace(drange_single[0],drange_single[1], n_bins)
                    hist1, _ = np.histogram(x_datas[0], bins=bins)
                    hist2, _ = np.histogram(x_datas[1], bins=bins)
                    
                    hist1_norm = hist1 / np.sum(hist1)
                    hist2_norm = hist2 / np.sum(hist2)
                    
                    # Calculate error bars for each bin (normalized)
                    error1 = np.sqrt(hist1) / np.sum(hist1)
                    error2 = np.sqrt(hist2) / np.sum(hist2)
                    
                    # Plot histograms with error bars
                    axs.bar(bins[:-1], hist1_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[0],edgecolor='black')
                    axs.bar(bins[:-1], hist2_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[1],edgecolor='black')
                    axs.errorbar(bins[:-1], hist1_norm, yerr=error1, fmt='none', color='k', capsize=3)
                    axs.errorbar(bins[:-1], hist2_norm, yerr=error2, fmt='none', color='k', capsize=3)
                    
                    # axs.set_ylabel("Normalized Counts",fontsize=32)
                    # axs.set_xlabel(datatype,fontsize=32)
                    axs.tick_params(axis='x', which='major', labelsize=24)
                    
                    if j!=n_rads-1:
                        # axs.tick_params('x', labelbottom=False)
                        axs.set_xticks([])
                        
                    # axs.tick_params('y', labelbottom=False)
                    axs.set_yticks([])
                    # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm),"Number of Quiescent Regions: "+str(q_range_num),fontsize=32)
                    # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*2.4,"Quiescent Mean: "+str(q_mean),fontsize=32)
                    # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*3.4,"Non-Quiescent Mean: "+str(non_q_mean),fontsize=32)
                    # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*4.4,"Quiescent Median: "+str(q_med),fontsize=32)
                    # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*5.4,"Non-Quiescent Median: "+str(non_q_med),fontsize=32)
                    
                    # plt.subplots_adjust(wspace=0.01, hspace=0)
                    
                    if index==1:
                        leg = axs.legend(fontsize=20,loc='upper right',markerscale=5)
                    plt.tight_layout()
                    
                fig.text(-0.035,0.25*k+0.14, (r_labs_out[k]+" Rs \n - \n "+r_labs_in[k]+" Rs"), ha="center", va="center", rotation=12,fontsize=32)
                fig.text(0.33*k+0.17,1.015, data_types[k], ha="center", va="center",fontsize=32)
                # plt.show()
            
            fig.text(-0.035,0.25*3+0.14, "45 Rs \n - \n 35 Rs", ha="center", va="center", rotation=12,fontsize=32)
            fig.text(-0.09,0.525, "Radial Distance", ha="center", va="center", rotation=90,fontsize=38)
            fig.text(0.5,1.05, "Quiescent Region Property Histograms", ha="center", va="center",fontsize=32)
            plt.subplots_adjust(wspace=0.02, hspace=0.02)
            
            if save:
                save_path = str(Path('~/Desktop/Quiescent Region Connectivity/Plots/Histograms/'+file_mod+'/'
                save_name = 'quiescent_'+dtype+'_histogram_'+str(rad_bins[0])+"_to_"+str(rad_bins[1])+'_Rs.png'
                
                if not os.path.exists(save_path):
                    print('should work')
                    os.makedirs(save_path)
                
                plt.savefig(save_path+save_name)
            
            else:
                plt.show()
                
            plt.clf()
            plt.cla()
            plt.close('all')
            plt.close(fig)
        
        """

def quiescent_histograms(enc='all',enc_radius=45,plot='all',dtype='ion_anis',comp='magnitude',save=False,plotstyle='radial',t0='2019-04-05',tf='2019-04-06',tmp_check=True, span_cut=True):

    mu = 4*np.pi*1e-7 #mu naught
    eVtoJ = 1.60218*1e-19 #eV to J
    #kb = 1.380649*10e-23 #boltzmann constant, J/K
    
    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        # enc = list(range(1,17))
        enc = list(range(1,19))
        
        title_mod = 'for All Encounters'
        
    if enc == 'no 13':
        enc = list(range(2,13))
        enc.extend(range(14,17))
        title_mod = 'for All Encounters, no 1 or 13'
        
    if enc == 'no 1':
        enc = list(range(2,17)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        title_mod = 'for All Encounters, no 1'
        
    if type(enc) is int:
        enc = [enc]
        title_mod = 'for Encounter '+str(enc[0])
    
    else:
        title_mod = 'for Encounters '+str(enc[0])+' thru '+str(enc[-1])
    
    #----------------------Organizing CSVs for in Data-------------------------#
    
    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    
    #------------------cut out bad SPAN times------------------#
    
    # span_time = []
    # span_flag = []
    # span_flag_av = []
    # span_flag_ratio = []
    # span_rad = []
    good_span_times = good_span_times_all()
    # breakpoint()
    #--------------------------Start importing PSP Data-----------------------------#
    
    
    hpos_path = CONFIG['local_data_dir']+'/fields/l1/ephem_eclipj2000/full_mission/'
    pys.cdf_to_tplot(hpos_path+'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf')
    hpos = pys.get_data('position')
    
    hpos_time_arr = hpos[0]
    hpos_data_arr = hpos[1]
    
    # if dtype in ['ion_anis','ion_beta_par','ion_beta_perp']:
    #     dtype_list = np.array(['ion_anis','ion_beta_par','ion_beta_perp'])
    #     datatypes = np.array(['Ion Temperature Anisotropy','Ion Beta Parallel','Ion Beta Perpendicular'])
    #     dtypewhere = np.where(dtype_list==dtype)
    #     dtypewhere = dtypewhere[0]
    #     datatype = datatypes[dtypewhere][0]
    #     dcheck = 'ion_thermal'
        
    # elif dtype in ['ion_dens','bulk_vel','ion_temp']:
    #     dtype_list = np.array(['ion_dens','bulk_vel','ion_temp'])
    #     datatypes = np.array(['Ion Density','Ion Bulk Velocity','Ion Temperature'])
    #     dtypewhere = np.where(dtype_list==dtype)
    #     dtypewhere = dtypewhere[0]
    #     # breakpoint()
    #     datatype = datatypes[dtypewhere][0]
    #     dcheck = 'ion_bulk'
        
    # else:
    #     try:
    #         raise NameError(dtype+" is not a valid data keyword.")
         
    #     except NameError:
    #         print(dtype+" is not a valid keyword.") 
    #         print("Valid keys are 'ion_anis','ion_beta_par','ion_beta_perp',")
    #         print("'ion_dens','bulk_vel', and 'ion_temp'.")
    #         print()
    #         raise
    
    # Which data product each dtype is read from: the saved ion thermal
    # products ('ion_thermal') or the SPAN-i moments loaded on the fly ('ion_bulk').
    thermal_dtypes = ('ion_anis', 'ion_beta_par', 'ion_beta_perp', 'alf_vel')
    bulk_dtypes = ('ion_dens', 'bulk_vel', 'ion_temp', 'mag_mag')
    
    dtype_list_check = [dtype] if type(dtype) == str else list(dtype)
    if any(d in thermal_dtypes for d in dtype_list_check):
        enc_kept = encs_with_thermal_products(enc)
        if enc_kept != list(enc):
            enc = enc_kept
            title_mod = 'for Encounters '+str(enc[0])+' thru '+str(enc[-1])

    time_full = np.array([])
    q_time_full = np.array([])
    non_q_time_full = np.array([])
    
    time_dif_full = np.array([])
    q_time_dif_full = np.array([])
    non_q_time_dif_full = np.array([])
    
    # time_full = []
    # q_time_full = []
    # non_q_time_full = []
    
    pos_full = np.array([])
    q_pos_full = np.array([])
    non_q_pos_full = np.array([])
    
    # data_full = np.array([])
    # q_data_full = np.array([])
    # non_q_data_full = np.array([])
    
    data_full = []
    q_data_full = []
    non_q_data_full = []
    
    q_pos_average_full = np.array([],dtype=float)
    
    in_out_full = np.array([])
    q_in_out_full = np.array([])
    non_q_in_out_full = np.array([])
    
    alfven_full = np.array([])
    q_alfven_full = np.array([])
    non_q_alfven_full = np.array([])
    
    q_start_full = np.array([])
    q_end_full = np.array([])
    
    q_counts = 0 #count number o quiescent regions to be sure we're getting all of them in.
    
    for i in enc:
        
        csv_name = 'enc_'+str(i)+'_regions_raw.csv'
        
        q_df = pd.read_csv(csv_path+csv_name) #quiescent region Pandas dataframe
        
        q_starts = q_df['start dates'].to_numpy()
        q_ends = q_df['end dates'].to_numpy()
        q_duras = q_df['duration'].to_numpy()
        
        q_start_flt = np.array(pys.time_float(q_starts))
        q_end_flt = np.array(pys.time_float(q_ends))
        
        q_counts+=len(q_starts) #count number of q regions

        enc_ind = (i-1)
        
        perihelion_flt = per_flt[enc_ind] #float date of perihelion
        perihelion = pys.time_string(perihelion_flt) #string date of perihelion
        
        enc_ends = enc_flt[enc_ind]
        
        enc_str = pys.time_string(enc_ends[0])
        enc_end = pys.time_string(enc_ends[1])
        
        
        # radius_mod = '<'+str(enc_radius)
        
        hpos_where = np.where((hpos_time_arr>enc_ends[0])&(hpos_time_arr<enc_ends[1]))
        hpos_where = hpos_where[0]
        
        hpos_time = hpos_time_arr[hpos_where]
        
        hposx_data = hpos_data_arr[hpos_where,0]
        hposy_data = hpos_data_arr[hpos_where,1]
        hposz_data = hpos_data_arr[hpos_where,2]
        
        R = (np.sqrt(hposx_data**2+hposy_data**2+hposz_data**2)-Rs)/Rs
        
        R_where = np.where(R<enc_radius)
        R_where = R_where[0]
        
        time_select = hpos_time[R_where]
        # t0p = pys.time_string(time_select[0],fmt='%Y%m%d_%H%M%S')
        # tfp = pys.time_string(time_select[-1],fmt='%Y%m%d_%H%M%S')
        
        # if not tmp_check:
        
        t0 = pys.time_string(time_select[0])
        tf = pys.time_string(time_select[-1])
        
        if type(dtype)==str:
            dtype = [dtype]
        
        dlist = []
        drange_list = []
        n_bins_list = []
        data_types = []
        units = []
        
        for ii in range(len(dtype)):
            
            if dtype[ii] in thermal_dtypes:
                dcheck = 'ion_thermal'
            elif dtype[ii] in bulk_dtypes:
                dcheck = 'ion_bulk'
            else:
                raise ValueError(dtype[ii]+" is not a valid dtype. Valid keys are "
                                 +str(thermal_dtypes+bulk_dtypes))
            
            if dcheck == 'ion_thermal':
            
                anis_save_path = str(Path('~/Documents/Temperature Products/Ions v1/').expanduser()) + '/'
                anis_save_name = 'enc_'+str(i)+'_ion_thermal_products.cdf'
                
                pys.tplot_restore(anis_save_path+anis_save_name)
            
                pos_data = pys.get_data('position_Rs')
                pos_time_arr = pos_data[0]
                pos_data_arr = pos_data[1]
            
                anis_data = pys.get_data('T_anisotropy_ben')
                anis_time_arr = anis_data[0]
                anis_data_arr = anis_data[1]
                
                beta_par_data = pys.get_data('beta_par')
                beta_par_time_arr = beta_par_data[0]
                beta_par_data_arr = beta_par_data[1]
                
                alfven_data = pys.get_data('alfven_vel')
                alfven_time_arr = alfven_data[0]
                alfven_vel_arr = alfven_data[1]
                
                if dtype[ii] == 'ion_anis':
                    time_arr = anis_time_arr
                    data_arr = anis_data_arr
                    drange = (0,5)
                    n_bins = 50
                    file_mod = 'Ion_Anisotropy'
                    
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)

                    data_types.append('Anisotropy')
                    units.append('Tperp/Tpar')
                    
                elif dtype[ii] == 'ion_beta_par':
                    time_arr = beta_par_time_arr
                    data_arr = beta_par_data_arr
                    drange = (0,1.5)
                    n_bins = 100
                    file_mod = 'Ion_Beta_Parallel'
                    
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)
                    data_types.append('Beta Par')
                    units.append('Beta Par')
                    
                    
                
                elif dtype[ii] == 'alf_vel':
                    time_arr = alfven_time_arr
                    data_arr = alfven_vel_arr
                    drange = (10,1500)
                    n_bins = 100
                    file_mod = 'Alfvén_Vel'
                    
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)
                    data_types.append('Alfvén Velocity')
                    units.append('km/s')

                # elif dtype == 'ion_beta_perp':
                #     time_arr = temp_time_arr
                #     data_arr = temp_data_arr
                # breakpoint()
            
            if dcheck == 'ion_bulk':
                
                anis_save_path = str(Path('~/Documents/Temperature Products/Ions/').expanduser()) + '/'
                anis_save_name = 'enc_'+str(i)+'_ion_thermal_products.cdf'
                
                # pys.tplot_restore(anis_save_path+anis_save_name)
                
                # alf_data = pys.get_data('alfven_vel')
                # alf_time_arr = alf_data[0] 
                # alf_vel_arr = alf_data[1]
                
                if i == 15 and pys.time_float(tf) > pys.time_float('2023-03-23'):
                    tf = '2023-03-23'
                
                if ii==0:
                    psp.spi(trange=[t0,tf],level='L3',datatype='spi_sf00',last_version=True,username=sweap_id,password=sweap_pass, no_update=True)
            
                    pos_data = pys.get_data('psp_spi_SUN_DIST')
                    pos_time_arr = pos_data[0]
                    pos_data_arr = pos_data[1]/Rs #convert to Rs
                    
                    vel_data = pys.get_data('psp_spi_VEL_RTN_SUN')
                    # vel_data = pys.get_data('psp_spi_VEL_SC')
                    vel_time_arr = vel_data[0]
                    vel_data_arr = vel_data[1] #remember that this is a vector, 3 components
                    
                    dens_data = pys.get_data('psp_spi_DENS')
                    dens_time_arr = dens_data[0]
                    dens_data_arr = dens_data[1]
                    
                    temp_data = pys.get_data('psp_spi_TEMP')
                    temp_time_arr = temp_data[0]
                    temp_data_arr = temp_data[1]
                    
                    mag_data = pys.get_data('psp_spi_MAGF_SC')
                    mag_time_arr = mag_data[0] 
                    mag_data_arr = mag_data[1] #remember that this is a vector
                
                # breakpoint()
                
                if dtype[ii] == 'ion_dens':
                    time_arr = dens_time_arr
                    data_arr = dens_data_arr
                    drange = (0,3900)
                    n_bins = 40
                    file_mod = 'Ion_Density'
                    
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)
                    data_types.append('Density')
                    units.append('cm$^{-3}$')
                
                elif dtype[ii] == 'bulk_vel':
                    time_arr = vel_time_arr
                    
                    if comp == 'magnitude': #will change to allow for all components soon
                        vr = vel_data_arr[:,0]
                        vt = vel_data_arr[:,1]
                        vn = vel_data_arr[:,2]
                        
                        data_arr = np.sqrt(vr**2+vt**2+vn**2)
                    
                    # breakpoint()
                    drange = (0,650)
                    n_bins = 40
                    file_mod = 'Ion_Bulk_Velocity'
                    # data_arr = vel_data_arr
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)
                    
                    data_types.append('Velocity')
                    units.append('km/s')
                    
                    
                elif dtype[ii] == 'ion_temp':
                    time_arr = temp_time_arr
                    data_arr = temp_data_arr
                    drange = (0,175)
                    n_bins = 40
                    file_mod = 'Ion_Core_Temperature'
                    
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)
                    
                    data_types.append('Temperature')
                    units.append('eV')
                    
                if dtype[ii] == 'mag_mag':
                    time_arr = mag_time_arr
                    
                    if comp == 'magnitude': #will change to allow for all components soon
                        br = mag_data_arr[:,0]
                        bt = mag_data_arr[:,1]
                        bn = mag_data_arr[:,2]
                        
                        data_arr = np.sqrt(br**2+bt**2+bn**2)
                        
                    drange = (0,1000)
                    n_bins = 45
                    file_mod = 'B_Field_Mag'
                    
                    data_types.append('|B| Magnitude')
                    units.append('nT')
                    
                    n_bins_list.append(n_bins)
                    drange_list.append(drange)
                    dlist.append(data_arr)

        
        pos_where = np.where(pos_data_arr<enc_radius)
        pos_where = pos_where[0]
        
        position = pos_data_arr[pos_where]
        time = time_arr[pos_where]
        
        # breakpoint()
        time_dif = np.diff(time)
        time_dif = np.append(time_dif,time_dif[-1]) #tack on another element to make it work
        data = data_arr[pos_where]
        
        # breakpoint()
        
        #-------------get rid of enc 13 ICME---------------#
        
        icme_start = pys.time_float('2022-09-06/15:25')
        icme_end = pys.time_float('2022-09-07/12:25')
        
        # icme_where = np.where(((anis_time>icme_start)&(anis_time<icme_end)))
        icme_where = np.where(~((time>icme_start)&(time<icme_end)))
        icme_where = icme_where[0]
        icme_where_check = len(icme_where)
        
        if icme_where_check > 0:
            
            time = time[icme_where]
            time_dif = time_dif[icme_where]
            position = position[icme_where]
            data = data[icme_where]
            
            
        #-----------------------------------------------#
        
        # breakpoint()
        
        data_large_arr = np.transpose(np.array(dlist))
        data = data_large_arr[pos_where]
        
        # alfven_vel = alf_vel_arr[pos_where]
        
        in_out_arr = np.zeros(pos_where.shape) #create array of 0s and 1s to say that PSP is heading inbound (0) or outbound (1)
        in_out_where = np.where(time>perihelion_flt) #check where time within Encounter is greater than perihelion
        in_out_where = in_out_where[0]
        
        in_out_arr[in_out_where] = 1
        
        # q_pos = np.array([],dtype=float)
        # q_time = np.array([],dtype=float)
        # q_data = np.array([],dtype=float)
        # q_pos_average = np.array([],dtype=float)
        # q_alfven = np.array([],dtype=float)
        # q_in_out = np.array([],dtype=float)
        
        q_pos = np.empty((0,),dtype=float)
        # q_time = np.empty((0,),dtype=float)
        q_time = []
        # q_data = np.empty((0,len(dtype)),dtype=float)
        q_data = []
        q_dif = []
        
        q_pos_average = np.empty((0,),dtype=float)
        q_alfven = np.empty((0,),dtype=float)
        q_in_out = np.empty((0,),dtype=float)
        
        q_starts_full_tmp = np.empty((0,),dtype=float)
        q_ends_full_tmp = np.empty((0,),dtype=float)
        
        # breakpoint()

        non_q_where = []
        q_num = len(q_start_flt)
        enc_q_count=0
        
        for k in range(q_num):
            
            q_where = np.where((time>q_start_flt[k])&(time<q_end_flt[k]))
            q_where = q_where[0]
            
            """!!!"""
            non_q_where.append(q_where)
            """!!!"""
            
            if len(q_where) != 0:
                
                # q_time = np.append(q_time,time[q_where])
                q_time.append(time[q_where])
                q_pos = np.append(q_pos,position[q_where])
                q_dif.append(time_dif[q_where])
                # q_data = np.append(q_data,data[q_where],axis=0)
                q_data.append(data[q_where])
                q_pos_average = np.append(q_pos_average,np.mean(position[q_where]))
                q_in_out = np.append(q_in_out,in_out_arr[q_where])
                # q_alfven = np.append(q_alfven,alfven_vel[q_where])
                q_starts_full_tmp = np.append(q_starts_full_tmp,q_start_flt[k])
                q_ends_full_tmp = np.append(q_ends_full_tmp,q_end_flt[k])
                
            if len(q_where) == 0:
                enc_q_count+=1
        
        if len(q_time) == 0:
            # no quiescent region of this encounter has valid data inside the window
            print('WARNING: no valid data inside any quiescent region for encounter '+str(i)+'; skipping it.')
            continue
        
        q_time = np.concatenate(q_time,axis=0)
        q_data = np.concatenate(q_data,axis=0)
        q_time_dif = np.concatenate(q_dif,axis=0)
        
        non_where = np.where(~np.isin(time, q_time))
        non_q_time = time[non_where[0]]
        non_q_time_dif = time_dif[non_where[0]]
        non_q_pos = position[non_where[0]]
        non_q_data = data[non_where[0]]
        non_q_in_out = in_out_arr[non_where[0]]
        # non_q_alfven = alfven_vel[non_where[0]]
        


        time_full = np.append(time_full,time)
        q_time_full = np.append(q_time_full,q_time)
        non_q_time_full = np.append(non_q_time_full,non_q_time)
        
        time_dif_full = np.append(time_dif_full,time_dif)
        q_time_dif_full = np.append(q_time_dif_full,q_time_dif)
        non_q_time_dif_full = np.append(non_q_time_dif_full,non_q_time_dif)
        
            
        # time_full.append(time)
        # q_time_full.append(q_time)
        # non_q_time_full.append(non_q_time)
        
        pos_full = np.append(pos_full,position)
        q_pos_full = np.append(q_pos_full,q_pos)
        non_q_pos_full = np.append(non_q_pos_full,non_q_pos)
        
        # data_full = np.append(data_full,data)
        # q_data_full = np.append(q_data_full,q_data)
        # non_q_data_full = np.append(non_q_data_full,non_q_data)
        
        # data_full = np.concatenate([data_full,data],axis=1)
        # q_data_full = np.concatenate([q_data_full,q_data],axis=1)
        # non_q_data_full = np.concatenate([non_q_data_full,non_q_data],axis=1)
        
        data_full.append(data)
        q_data_full.append(q_data)
        non_q_data_full.append(non_q_data)
        
        q_pos_average_full = np.append(q_pos_average_full,q_pos_average)
        
        q_start_full = np.append(q_start_full,q_starts_full_tmp)
        q_end_full = np.append(q_end_full,q_ends_full_tmp)
        
        in_out_full = np.append(in_out_full,in_out_arr)
        q_in_out_full = np.append(q_in_out_full,q_in_out)
        non_q_in_out_full = np.append(non_q_in_out_full,non_q_in_out)
        
        # alfven_full = np.append(alfven_full,alfven_vel)
        # q_alfven_full = np.append(q_alfven_full,q_alfven)
        # non_q_alfven_full = np.append(non_q_alfven_full,non_q_alfven)
        
    # breakpoint()
    # time_full = np.concatenate(time_full, axis=0)
    # q_time_full = np.concatenate(q_time_full,axis=0)
    # non_q_time_full = np.concatenate(non_q_time_full,axis=0)
    
    data_full = np.concatenate(data_full,axis=0)
    q_data_full = np.concatenate(q_data_full,axis=0)
    non_q_data_full = np.concatenate(non_q_data_full,axis=0)
    
    # breakpoint()
    
    #-----------------------------histogram plots----------------------------#
    
    # radial_bins = [[8,15],[15,25],[25,35],[35,45],[8,40]]
    radial_bins = [[8,15],[15,25],[25,35],[35,45],[45,55],[55,65],[65,75]]
    
    
    # radial_bins = [[35,45],[25,35],[15,25],[8,15],[8,40]]
    
    # n_rads = len(radial_bins)-1
    n_rads = 3
    # n_rads = len(radial_bins)
    # n_rads = 1
    
    n_types = len(dtype)
    
    breakpoint()
    
    # radial_bins = [[1,15],[15,35]]
    # fig = plt.figure(figsize=(10,25))
    # fig = plt.figure(figsize=(20,15))
    fig = plt.figure(figsize=(20,15))
    
    # fig.suptitle(datatype+" Histogram "+title_mod+" Rs",fontsize=36)
    # r_labs_in = ['13.3','15','25','35']
    # r_labs_out = ['15','25','35','45']
    
    # r_labs_in = ['13.3','15','25','35','45','55','65']
    r_labs_in = ['11.4','15','25','35','45','55','65']
    r_labs_out = ['15','25','35','45','55','65','75']
    
    r_labs_in = r_labs_in[0:n_rads]
    r_labs_out = r_labs_out[0:n_rads]
    
    r_labs_in.reverse()
    r_labs_out.reverse()
    
    # breakpoint()
    
    if plotstyle == 'radial':
        
        for k in range(n_types):
            # print(k)
            
            # q_data_full = data_types[k]
            # non_q_data_full = data_types[k]
            d_label = data_types[k]
            
            # breakpoint()
            
            q_time_single = q_time_full[:]
            non_q_time_single = non_q_time_full[:]
            
            q_dif_single = q_time_dif_full[:]
            non_q_dif_single = non_q_time_dif_full[:]
            
            q_data_single = q_data_full[:,k]
            non_q_data_single = non_q_data_full[:,k]
            
            n_bin_single = n_bins_list[k]
            drange_single = drange_list[k]
            
            for j in range(n_rads):
                
                rad_bins = radial_bins[j]
                
                q_rad_where = np.where((q_pos_full>rad_bins[0])&(q_pos_full<rad_bins[1]))
                q_rad_where = q_rad_where[0]
                
                non_q_rad_where = np.where((non_q_pos_full>rad_bins[0])&(non_q_pos_full<rad_bins[1]))
                non_q_rad_where = non_q_rad_where[0]
                
                q_ave_where = np.where((q_pos_average_full>rad_bins[0])&(q_pos_average_full<rad_bins[1]))
                q_ave_where = q_ave_where[0]
                
                q_range_num = len(q_ave_where)
                
                title_mod = "for radial distances of "+str(rad_bins[0])+" - "+str(rad_bins[1])
                
                q_times_rad_bins = q_time_single[q_rad_where]
                non_q_times_rad_bins = non_q_time_single[non_q_rad_where]
                
                q_time_dif_rad_bins = q_dif_single[q_rad_where]
                non_q_time_dif_rad_bins = non_q_dif_single[non_q_rad_where]
                
                q_data_rad_bins = q_data_single[q_rad_where]
                non_q_data_rad_bins = non_q_data_single[non_q_rad_where]
                
                q_rad_starts = q_start_full[q_ave_where]
                q_rad_ends = q_end_full[q_ave_where]
                
                # breakpoint()\
                q_inf_where = np.where(q_data_rad_bins != np.inf)
                non_q_inf_where = np.where(non_q_data_rad_bins != np.inf)
                
                q_mean = np.nanmean(q_data_rad_bins[q_inf_where]) 
                # q_mean = np.nanmedian(q_data_rad_bins[q_inf_where])
                q_std = np.nanstd(q_data_rad_bins[q_inf_where])
                non_q_mean = np.nanmean(non_q_data_rad_bins[non_q_inf_where])
                # non_q_mean = np.nanmedian(non_q_data_rad_bins[non_q_inf_where])
                non_q_std = np.nanstd(non_q_data_rad_bins[non_q_inf_where])
                
                # breakpoint()
                # if rad_bins[0] == 8:
                print()
                print("Number of Quiescent Regions: "+str(q_range_num))
                print('Radial Bin: '+str(rad_bins[0])+'-'+str(rad_bins[1]))
                print('Quiescent Duration: '+str(np.sum(q_time_dif_rad_bins)/3600.))
                print(d_label+' Q Average: '+str(round(q_mean,2))+' ± '+str(round(q_std,2)))
                print(d_label+' Non-Q Average: '+str(round(non_q_mean,2))+' ± '+str(round(non_q_std,2)))
                print()
                
                q_med = np.nanmedian(q_data_rad_bins)
                non_q_med = np.nanmedian(non_q_data_rad_bins)
                
                if span_cut and d_label != '|B| Magnitude':
                    
                    q_data_rad_bins_tmp = np.array([])
                    non_q_data_rad_bins_tmp = np.array([])
                    q_time_dif_rad_bins_tmp = np.array([])

                    # breakpoint()
                    q_counts_new = 0
                    for memes in good_span_times:
                        t0 = memes[0]
                        tf = memes[1]
                        
                        q_span_where = np.where((q_times_rad_bins>t0)&(q_times_rad_bins<tf))
                        q_span_where = q_span_where[0]
                        
                        # print(q_span_where)
                        
                        non_q_span_where = np.where((non_q_times_rad_bins>t0)&(non_q_times_rad_bins<tf))
                        non_q_span_where = non_q_span_where[0]
                        
                        if len(q_span_where) != 0:
                        
                            q_data_rad_bins_tmp = np.append(q_data_rad_bins_tmp,q_data_rad_bins[q_span_where])
                            q_time_dif_rad_bins_tmp = np.append(q_time_dif_rad_bins_tmp,q_time_dif_rad_bins[q_span_where])
                   
                        if len(non_q_span_where) != 0:
                            
                            non_q_data_rad_bins_tmp = np.append(non_q_data_rad_bins_tmp,non_q_data_rad_bins[non_q_span_where])
                            
                        
                        # breakpoint()
                        for jj in range(len(q_rad_starts)):
                            
                            if ((q_rad_starts[jj]>t0)&(q_rad_starts[jj]<tf)) or ((q_rad_ends[jj]>t0)&(q_rad_ends[jj]<tf)):
                                
                                if q_counts_new == len(q_rad_starts): 
                                    pass #just means that all quiescent regions are contributing after cutting for SPAN.
                                         #Passing here avoids double counting as quiescent regions can span *ba dn tsst* two good portions of SPAN but be chopped in the middle.
                                else:
                                    q_counts_new+=1
                                
                    
                        
                    q_data_rad_bins = q_data_rad_bins_tmp
                    non_q_data_rad_bins = non_q_data_rad_bins_tmp
                    q_range_num = q_counts_new
                    q_time_dif_rad_bins = q_time_dif_rad_bins_tmp
                
                
                q_inf_where = np.where(q_data_rad_bins != np.inf)
                non_q_inf_where = np.where(non_q_data_rad_bins != np.inf)
                
                q_mean = np.nanmean(q_data_rad_bins[q_inf_where])
                q_std = np.nanstd(q_data_rad_bins[q_inf_where])
                non_q_mean = np.nanmean(non_q_data_rad_bins[non_q_inf_where])
                non_q_std = np.nanstd(non_q_data_rad_bins[non_q_inf_where])
                
                # breakpoint()
                
                # if rad_bins[0] == 8:
            
                q_med = np.nanmedian(q_data_rad_bins)
                non_q_med = np.nanmedian(non_q_data_rad_bins)
                    
                print("Number of Quiescent Regions: "+str(q_range_num))
                print('Radial Bin: '+str(rad_bins[0])+'-'+str(rad_bins[1]))
                print('Quiescent Duration: '+str(np.sum(q_time_dif_rad_bins)/3600.))
                print(d_label+' Q Average: '+str(round(q_mean,2))+' ± '+str(round(q_std,2)))
                print(d_label+' Non-Q Average: '+str(round(non_q_mean,2))+' ± '+str(round(non_q_std,2)))
                print(d_label+' Q Median: '+str(round(q_med,2)))
                print(d_label+' Non-Q Median: '+str(round(non_q_med,2)))
                print()
                
                
                # breakpoint()
                x_datas = [non_q_data_rad_bins,q_data_rad_bins]
        
                labels = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']
                titles = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']
        
                cmaps = ['autumn','autumn']
                colors = ['tab:blue','tab:orange']
                
        
                
                # axs = fig.add_subplot(1,1,1)
                # print(j+k+1)
                index = n_types*j+1+k
                # if k ==0:
                axs = fig.add_subplot(n_rads,n_types,index)
                # axs = fig.add_subplot(n_rads,1,j+1)
                
                bins = np.linspace(drange_single[0],drange_single[1], n_bins_list[k])
                hist1, _ = np.histogram(x_datas[0], bins=bins)
                hist2, _ = np.histogram(x_datas[1], bins=bins)
                
                hist1_norm = hist1 / np.sum(hist1)
                hist2_norm = hist2 / np.sum(hist2)
                
                # Calculate error bars for each bin (normalized)
                error1 = np.sqrt(hist1) / np.sum(hist1)
                error2 = np.sqrt(hist2) / np.sum(hist2)
                
                # Plot histograms with error bars
                axs.bar(bins[:-1], hist1_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[0],edgecolor='black')
                axs.bar(bins[:-1], hist2_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[1],edgecolor='black')
                axs.errorbar(bins[:-1], hist1_norm, yerr=error1, fmt='none', color='k', capsize=3)
                axs.errorbar(bins[:-1], hist2_norm, yerr=error2, fmt='none', color='k', capsize=3)
                
                # axs.axvline(q_mean,color='tab:orange',linewidth=5,linestyle='dashed')
                # axs.axvline(non_q_mean,color='tab:blue',linewidth=5,linestyle='dashed')
                axs.axvline(q_med,color='tab:orange',linewidth=5,linestyle='dashed')
                axs.axvline(non_q_med,color='tab:blue',linewidth=5,linestyle='dashed')
                # axs.set_ylabel("Normalized Counts",fontsize=32)
                # axs.set_xlabel(datatype,fontsize=32)
                axs.tick_params(axis='x', which='major', labelsize=24)
                
                axs.set_xlim(drange_single)
                # axs.set_xlim((0,175))
                
                if j!=n_rads-1:
                    # axs.tick_params('x', labelbottom=False)
                    axs.set_xticks([])
                    
                # axs.tick_params('y', labelbottom=False)
                axs.set_yticks([])
                
                if j==0:
                    # x_pos = 0.1
                    x_pos = 0.4
                else:
                    x_pos = 0.4
                
                # axs.text(x_pos,0.65,"Number of Quiescent Regions: "+str(q_range_num),fontsize=32,transform=axs.transAxes)
                # axs.text(x_pos,0.55,"Quiescent Mean: "+str(round(q_mean,2))+' ± '+str(round(q_std,2)),fontsize=32,transform=axs.transAxes)
                # axs.text(x_pos,0.45,"Non-Quiescent Mean: "+str(round(non_q_mean,2))+' ± '+str(round(non_q_std,2)),fontsize=32,transform=axs.transAxes)
                # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*4.4,"Quiescent Median: "+str(q_med),fontsize=32)
                # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*5.4,"Non-Quiescent Median: "+str(non_q_med),fontsize=32)
                # 
                # plt.subplots_adjust(wspace=0.01, hspace=0)
                
                if index==1:
                    leg = axs.legend(fontsize=20,loc='upper right',markerscale=5)
                plt.tight_layout()
                
                # fig.text(-0.035,0.25*k+0.14, (r_labs_out[j]+" Rs \n - \n "+r_labs_in[j]+" Rs"), ha="center", va="center", rotation=12,fontsize=32)
                
                fig.text(-0.04,(1/n_rads)*j+0.14, (r_labs_out[j]+" $R_{\odot}$ \n - \n "+r_labs_in[j]+" $R_{\odot}$"), ha="center", va="center", rotation=12,fontsize=32)
                

            
            fig.text((1/n_types)*k+0.13,1.015, data_types[k], ha="center", va="center",fontsize=32)
            fig.text((1/n_types)*k+0.13,-0.015, units[k], ha="center", va="center",fontsize=32)
            
            # fig.text((1/n_types)*k+0.5,1.015, data_types[k], ha="center", va="center",fontsize=32)
            # fig.text((1/n_types)*k+0.5,-0.015, units[k], ha="center", va="center",fontsize=32)
            # plt.show()
        
        # fig.text(-0.035,0.25*3+0.14, "45 Rs \n - \n 35 Rs", ha="center", va="center", rotation=12,fontsize=32)
        fig.text(-0.1,0.525, "Radial Distance", ha="center", va="center", rotation=90,fontsize=38)
        fig.text(0.5,1.05, "Quiescent Region Property Histograms", ha="center", va="center",fontsize=32)
        plt.subplots_adjust(wspace=0.02, hspace=0.02)
        
        if save:
            save_path = str(Path('~/Desktop/Quiescent Region Connectivity/Plots/Histograms/').expanduser()) + '/'+file_mod+'/'
            save_name = 'quiescent_'+dtype+'_histogram_'+str(rad_bins[0])+"_to_"+str(rad_bins[1])+'_Rs.png'
            
            if not os.path.exists(save_path):
                print('should work')
                os.makedirs(save_path)
            
            plt.savefig(save_path+save_name)
        
        else:
            plt.show()
            
        plt.clf()
        plt.cla()
        plt.close('all')
        plt.close(fig)
        
        # breakpoint()
    
    elif plotstyle == 'in/out':
        for j in range(len(radial_bins)):
        # for j in range(1):
            
            rad_bins = radial_bins[j]
            
            q_rad_where = np.where((q_pos_full>rad_bins[0])&(q_pos_full<rad_bins[1]))
            q_rad_where = q_rad_where[0]
            
            non_q_rad_where = np.where((non_q_pos_full>rad_bins[0])&(non_q_pos_full<rad_bins[1]))
            non_q_rad_where = non_q_rad_where[0]
            
            q_ave_where = np.where((q_pos_average_full>rad_bins[0])&(q_pos_average_full<rad_bins[1]))
            q_ave_where = q_ave_where[0]
            
            q_range_num = len(q_ave_where)
            
            rad_where = np.where((pos_full>rad_bins[0])&(pos_full<rad_bins[1]))
            rad_where = rad_where[0]
            
            title_mod = "for radial distances of "+str(rad_bins[0])+" - "+str(rad_bins[1])
            
            #----------------------sorting data by inbound and outbound---------------------------#
            
            # q_data_rad_bins = q_data_full[q_rad_where]
            # non_q_data_rad_bins = non_q_data_full[non_q_rad_where]
            # q_in_out_rad_bins = q_in_out_full[q_rad_where]
            # non_q_in_out_rad_bins = non_q_in_out_full[non_q_rad_where]
            
            # q_in_where = np.where(q_in_out_rad_bins==0)
            # q_in_where = q_in_where[0]
            # q_out_where = np.where(q_in_out_rad_bins==1)
            # q_out_where = q_out_where[0]
            
            # non_q_in_where = np.where(non_q_in_out_rad_bins==0)
            # non_q_in_where = non_q_in_where[0]
            # non_q_out_where = np.where(non_q_in_out_rad_bins==1)
            # non_q_out_where = non_q_out_where[0]
            
            # in_datas = [non_q_data_rad_bins[non_q_in_where],q_data_rad_bins[q_in_where]]
            # out_datas = [non_q_data_rad_bins[non_q_out_where],q_data_rad_bins[q_out_where]]
            
            data_rad_bins = data_full[rad_where]
            in_out_rad_bins = in_out_full[rad_where]
            
            in_where =  np.where(in_out_rad_bins==0)
            in_where = in_where[0]
            out_where =  np.where(in_out_rad_bins==1)
            out_where = out_where[0]
            
            in_datas = [data_rad_bins[in_where],data_rad_bins[out_where]]
            
            # breakpoint()
            
            in_mean = np.nanmean(data_rad_bins[in_where])
            out_mean = np.nanmean(data_rad_bins[out_where])
            tot_mean = np.nanmean([in_mean,out_mean])
            
    
            labels = ['Inbound','Outbound']
            # labels = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']
    
            cmaps = ['autumn','autumn']
            colors = ['tab:blue','tab:orange']
            
            #----------------------create plots---------------------------#
            
            fig = plt.figure(figsize=(20,15))
            
            # fig.suptitle(datatype+" Histogram "+title_mod+" Rs",fontsize=36)
            
            # axs1 = fig.add_subplot(2,1,1)
            axs1 = fig.add_subplot(1,1,1)
            
            bins = np.linspace(drange[0],drange[1], n_bins)
            hist1, _ = np.histogram(in_datas[0], bins=bins)
            hist2, _ = np.histogram(in_datas[1], bins=bins)
            
            hist1_norm = hist1 / np.sum(hist1)
            hist2_norm = hist2 / np.sum(hist2)
            
            # Calculate error bars for each bin (normalized)
            error1 = np.sqrt(hist1) / np.sum(hist1)
            error2 = np.sqrt(hist2) / np.sum(hist2)
            
            # Plot histograms with error bars
            axs1.bar(bins[:-1], hist1_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[0],edgecolor='black')
            axs1.bar(bins[:-1], hist2_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[1],edgecolor='black')
            axs1.errorbar(bins[:-1], hist1_norm, yerr=error1, fmt='none', color='k', capsize=3)
            axs1.errorbar(bins[:-1], hist2_norm, yerr=error2, fmt='none', color='k', capsize=3)
            
            axs1.set_ylabel("Normalized Counts",fontsize=32)
            # axs1.set_xlabel(datatype,fontsize=32)
            axs1.tick_params(axis='both', which='major', labelsize=32)
            axs1.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm),'Total Mean: '+str(tot_mean),fontsize=22)
            
            # axs1.set_title('Inbound',fontsize=32)
            leg = axs1.legend(fontsize=20,loc='upper right',markerscale=5)
            
            #---------------------#
            
            # fig = plt.figure(figsize=(20,15))
            # axs1 = fig.add_subplot(1,1,1)
            
            # bins = np.linspace(drange[0],drange[1], n_bins)
            # hist1, _ = np.histogram(q_t_perp_rad_bins, bins=bins)
            # hist2, _ = np.histogram(non_q_t_perp_rad_bins, bins=bins)
            
            # hist1_norm = hist1 / np.sum(hist1)
            # hist2_norm = hist2 / np.sum(hist2)
            
            # axs1.bar(bins[:-1], hist1_norm, width=np.diff(bins), align='center', alpha=0.5,edgecolor='black')
            # axs1.bar(bins[:-1], hist2_norm, width=np.diff(bins), align='center', alpha=0.5,edgecolor='black')
            
            # axs1.set_ylabel("Normalized Counts",fontsize=32)
            # axs1.tick_params(axis='both', which='major', labelsize=32)
            
            # plt.show()
            
            #---------------------#
            
            
            print('Inbound Mean: '+str(in_mean),'Outbound Mean: '+str(out_mean),'Total Mean: '+str(tot_mean))
            
            plt.subplots_adjust(wspace=0.01, hspace=0)
            plt.tight_layout()
            
            # plt.show()
    
            if save:
                save_path = str(Path('~/Desktop/Quiescent Region Connectivity/Plots/Histograms/').expanduser()) + '/'+file_mod+'/in_out/'
                save_name = 'quiescent_'+dtype+'_histogram_'+str(rad_bins[0])+"_to_"+str(rad_bins[1])+'_Rs_in_out.png'
                
                if not os.path.exists(save_path):
                    print('should work')
                    os.makedirs(save_path)
                
                plt.savefig(save_path+save_name)
            
            else:
                plt.show()
            
            plt.clf()
            plt.cla()
            plt.close('all')
            plt.close(fig)
        
def dura_r_plot(enc='all',enc_radius=67):
    
        
    #----------------------Organizing CSVs for in Data-------------------------#
    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    csv_names = os.listdir(csv_path)
    if '.DS_Store' in csv_names:
        csv_names.remove('.DS_Store')
    
    enc_tag = []
    for i in csv_names:
        
        a = re.findall(r'\d+',i)
        enc_tag.append(int(a[0]))
    
    csv_names = sort_list(csv_names,enc_tag)
    enc_tag = sort_list(enc_tag,enc_tag)
    
    filelist = []
    for j in csv_names:
        j = csv_path+j
        filelist.append(j)
    
    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        enc = list(range(1,19))
        
    if enc == 'no 13':
        enc = list(range(1,13))
        
    if enc == 'no 1':
        enc = list(range(2,14)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        
    if type(enc) is int:
        enc = [enc]
    
    filelist_new = [filelist[i-1] for i in enc]
    
    #--------------------------Reading in Quiescent Data---------------------------#
    
    df_list = [pd.read_csv(file) for file in filelist_new]
    
    df = pd.concat(df_list)
    
    q_starts = df['start dates'].to_numpy()
    q_ends = df['end dates'].to_numpy()
    q_duras = df['duration'].to_numpy()
    
    q_start_flt = pys.time_float(q_starts)
    q_end_flt = pys.time_float(q_ends)
    
    #--------------------------Start importing PSP Data-----------------------------#
    
    hpos_path = CONFIG['local_data_dir']+'/fields/l1/ephem_eclipj2000/full_mission/'
    pys.cdf_to_tplot(hpos_path+'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf')
    hpos = pys.get_data('position')
    
    hpos_time_arr = hpos[0]
    hpos_data_arr = hpos[1]
    
    shape_arr = []
    datafull = np.array([])
    Rfull = np.array([])
    timefull = np.array([])
    
    for i in enc:
        
        # print(i)
        
        enc_ind = (i-1)
        
        enc_ends = enc_flt[enc_ind]
        
        enc_str = pys.time_string(enc_ends[0])
        enc_end = pys.time_string(enc_ends[1])
        
        hpos_where = np.where((hpos_time_arr>enc_ends[0])&(hpos_time_arr<enc_ends[1]))
        hpos_where = hpos_where[0]
        
        hpos_time = hpos_time_arr[hpos_where]
        
        hposx_data = hpos_data_arr[hpos_where,0]
        hposy_data = hpos_data_arr[hpos_where,1]
        hposz_data = hpos_data_arr[hpos_where,2]
        
        R = (np.sqrt(hposx_data**2+hposy_data**2+hposz_data**2)-Rs)/Rs
        
        R_where = np.where(R<enc_radius)
        R_where = R_where[0]
        
        time_select = hpos_time[R_where]
        # t0p = pys.time_string(time_select[0],fmt='%Y%m%d_%H%M%S')
        # tfp = pys.time_string(time_select[-1],fmt='%Y%m%d_%H%M%S')
        
        t0 = pys.time_string(time_select[0])
        tf = pys.time_string(time_select[-1])
        
        psp.fields(trange=[t0,tf], datatype='ephem_spp_hg', level='l1',last_version=True, no_update=True)
        pos_data = pys.get_data('position') #retrieve PSP position data from tplot variable
        
        
        pos_time_arr = pos_data[0]
        pos_data_arr = pos_data[1]
        
        # pos_time_arr = pos_time_arr[0:len(pos_time_arr)]
        
        x = pos_data_arr[:,0]
        y = pos_data_arr[:,1]
        z = pos_data_arr[:,2]
        
        R = (np.sqrt(x**2+y**2+z**2)-Rs)/Rs #parker spiral source height
        R_true = np.sqrt(x**2+y**2+z**2)/Rs #height from center of sun
        

        Rfull = np.append(Rfull,R)
        timefull = np.append(timefull,pos_time_arr)
        
        # breakpoint()
        
    # print(shape_arr)
    where_ap = np.array([],dtype='int64')
    R_averages = []
    for k in range(len(q_starts)):
        ap = np.where((timefull>q_start_flt[k])&(timefull<=q_end_flt[k]))
        ap = ap[0]
        where_ap = np.append(where_ap,ap)
        R_tmp = Rfull[ap]
        R_avg = np.nanmean(R_tmp)
        R_averages.append(R_avg)
        
    breakpoint()
    
def brazil_all_radial(enc=None, enc_radius=45, icme_window=('2022-09-06/15:25','2022-09-07/12:25'), save_path=None):
    """Single Brazil plot (temperature anisotropy vs beta parallel) of all data.

    Every point from quiescent and non-quiescent intervals is drawn at once,
    colored by radial distance and drawn in order of radial distance (farthest
    first, so the nearest data sit on top). The quiescent-interval density is
    overlaid as contours, and the ICME wake interval (kept in, unlike brazil())
    is drawn in a separate color. Encounters without saved ion thermal products
    are skipped with a warning.
    """
    if enc is None:
        enc = list(range(1,25))
    elif type(enc) is int:
        enc = [enc]
    enc = encs_with_thermal_products(enc)

    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    prod_path = str(Path('~/Documents/Temperature Products/Ions v1/').expanduser()) + '/'
    icme_start = pys.time_float(icme_window[0])
    icme_end = pys.time_float(icme_window[1])

    beta_all, anis_all, pos_all, q_flag_all, icme_flag_all = [], [], [], [], []
    for i in enc:
        pys.tplot_restore(prod_path+'enc_'+str(i)+'_ion_thermal_products.cdf')
        pos_data = pys.get_data('position_Rs')
        anis_data = pys.get_data('T_anisotropy_ben')
        beta_data = pys.get_data('beta_par')
        time_arr = anis_data[0]
        position = pos_data[1]
        anis = anis_data[1]
        beta = beta_data[1]
        pys.del_data()

        inside = position < enc_radius
        time_arr, position, anis, beta = time_arr[inside], position[inside], anis[inside], beta[inside]

        q_df = pd.read_csv(csv_path+'enc_'+str(i)+'_regions_raw.csv')
        q_starts = np.array(pys.time_float(q_df['start dates'].to_numpy()))
        q_ends = np.array(pys.time_float(q_df['end dates'].to_numpy()))
        in_q = np.zeros(len(time_arr), dtype=bool)
        for q_start, q_end in zip(q_starts, q_ends):
            in_q |= (time_arr > q_start) & (time_arr < q_end)

        beta_all.append(beta)
        anis_all.append(anis)
        pos_all.append(position)
        q_flag_all.append(in_q)
        icme_flag_all.append((time_arr > icme_start) & (time_arr < icme_end))

    beta_all = np.concatenate(beta_all)
    anis_all = np.concatenate(anis_all)
    pos_all = np.concatenate(pos_all)
    q_flag_all = np.concatenate(q_flag_all)
    icme_flag_all = np.concatenate(icme_flag_all)

    good = np.isfinite(beta_all) & np.isfinite(anis_all) & (beta_all > 0) & (anis_all > 0)
    beta_all, anis_all, pos_all = beta_all[good], anis_all[good], pos_all[good]
    q_flag_all, icme_flag_all = q_flag_all[good], icme_flag_all[good]
    print('Points plotted: '+str(len(beta_all))+' total, '+str(int(q_flag_all.sum()))
          +' quiescent, '+str(int(icme_flag_all.sum()))+' in the ICME wake window')

    inst_x = np.logspace(np.log10(0.0001), np.log10(50.0),200)
    inst_anis_ion_cyc = (1 + 0.65/(inst_x+0.0004)**0.4) #Ion Cyclotron Instability, Hellinger 2006
    inst_anis_par_firehose = (1 - 0.47/(inst_x-0.59)**0.53) #Parallel Firehose, Hellinger 2006

    fig = plt.figure(figsize=(11,10))
    gs = gridspec.GridSpec(1,2, width_ratios=[4,0.2])
    axs = fig.add_subplot(gs[0])

    order = np.argsort(-pos_all) #farthest first so the nearest data are drawn on top
    sct = axs.scatter(beta_all[order], anis_all[order], marker=',', c=pos_all[order], s=1, zorder=1, cmap='viridis_r',
                      vmin=np.nanmin(pos_all), vmax=enc_radius, rasterized=True)

    if icme_flag_all.any():
        axs.scatter(beta_all[icme_flag_all], anis_all[icme_flag_all], marker='.', c='magenta', s=3, zorder=4,
                    label='ICME wake ('+icme_window[0]+' - '+icme_window[1]+')')

    if q_flag_all.sum() > 10:
        x_space = np.logspace(np.log10(0.0001), np.log10(30.0), 28)
        y_space = np.logspace(np.log10(0.1), np.log10(10.0), 28)
        hist2d, xedge, yedge = np.histogram2d(beta_all[q_flag_all], anis_all[q_flag_all], bins=(x_space,y_space))
        xcenters = (xedge[:-1] + xedge[1:]) / 2
        ycenters = (yedge[:-1] + yedge[1:]) / 2
        # start at 5% of the peak density so the outline is not set by a few stray points
        contour_levels = hist2d.max() * np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9])
        axs.contour(xcenters, ycenters, np.transpose(hist2d), levels=contour_levels, colors='black', linewidths=1.2, zorder=3)
        axs.plot([], [], color='black', linewidth=1.2, label='Quiescent density contours')

    axs.plot(inst_x, inst_anis_ion_cyc, linestyle='--', linewidth=2, zorder=5, color='black', label='Ion Cyclotron Instability')
    axs.plot(inst_x, inst_anis_par_firehose, linestyle='--', linewidth=2, zorder=5, color='brown', label='Parallel Firehose')

    axs.set_ylabel('Temperature Anisotropy ($\\mathcal{R}$)',fontsize=32)
    axs.set_xlabel('Plasma Beta Parallel ($\\beta_{\\parallel p}$)',fontsize=32)
    axs.tick_params(axis='both', which='major', labelsize=28, width=3, length=7)
    axs.tick_params(axis='both', which='minor', size=6)
    axs.set_xlim(0.002,30)
    axs.set_ylim(0.08,12)
    axs.set_xscale('log')
    axs.set_yscale('log')
    axs.grid()
    axs.legend(fontsize=14, loc='upper right', markerscale=5)
    fig.suptitle('All Data by Radial Distance, Encounters '+str(enc[0])+' - '+str(enc[-1]),fontsize=30)

    cax = fig.add_subplot(gs[1])
    cb = plt.colorbar(sct, cax=cax)
    cb.set_label('Radial Distance ($R_{\\odot}$)', fontsize=24)
    for t in cb.ax.get_yticklabels():
        t.set_fontsize(22)
    plt.subplots_adjust(wspace=0.02)

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def brazil_analysis(span_cut=True, bin_num=28): #made a seperate plotting routine to make analysis of the brazil plots easier without needing to change the larger brazil script

    fp = findpeaks()

    # radial_bins = [[8,15],[15,25],[25,35],[35,45]]
    radial_bins = [[8,15],[15,25],[25,35]]
    # radial_bins = [[8,15],[15,20],[20,25],[25,30],[30,35]]

    n_rads = len(radial_bins)
    # r_labs_in = ['13.3','15','25','35']
    # r_labs_out = ['15','25','35','45']
    
    r_labs_in = ['11.4','15','25']
    r_labs_out = ['15','25','35']
    
    # r_labs_in = ['8','15','20','25','30']
    # r_labs_out = ['15','20','25','30','35']
    
    r_labs_in.reverse()
    r_labs_out.reverse()
    
    # lab_pos = [0.21,0.4,0.6,0.78]
    lab_pos = [0.24,0.5,0.76]
    title_pos= [0.32, 2*0.35]
    fig = plt.figure(figsize=(10,15))
    
    gs=gridspec.GridSpec(n_rads,3, width_ratios=[5,5,0.2])
    
    # breakpoint()
    
    #------------------cut out bad SPAN times------------------#
    
    # span_time = []
    # span_flag = []
    # span_flag_av = []
    # span_flag_ratio = []
    # span_rad = []
    good_span_times = good_span_times_all()
        

    #----------------------------------------------------------#
    
    
    q_peaks = []
    non_q_peaks = []
    x_errs_q = []
    y_errs_q = []
    x_errs_non_q = []
    y_errs_non_q = []
    
    
    for j in range(len(radial_bins)): 
    
        bins = radial_bins[j]
        
        tplot_savename = 'Brazil_data_'+str(bins[0])+'_to_'+str(bins[1])+'_Rs.cdf'
        tplot_savepath = str(Path('~/Documents/BrazilPlots/').expanduser()) + '/'   
        
        pys.tplot_restore(tplot_savepath+tplot_savename)

        q_brazil = pys.get_data("q_region_times")
        q_times_rad_bins = q_brazil[0]
        
        non_q_brazil = pys.get_data("non_q_region_times")
        non_q_times_rad_bins = non_q_brazil[0]

        q_brazil = pys.get_data("q_region_brazil")
        q_beta_rad_bins = q_brazil[0]
        q_anis_rad_bins = q_brazil[1]
        
        non_q_brazil = pys.get_data("non_q_region_brazil")
        non_q_beta_rad_bins = non_q_brazil[0]
        non_q_anis_rad_bins = non_q_brazil[1]
        
        q_color = pys.get_data("q_color_scale")
        q_alfvenicity_rad_bins = q_color[0]
        
        non_q_color = pys.get_data("non_q_color_scale")
        non_q_alfvenicity_rad_bins = non_q_color[0]
        
        q_t_perp = pys.get_data("q_t_perp")
        q_t_perp_rad_bins = q_t_perp[1]
        
        non_q_t_perp = pys.get_data("non_q_t_perp")
        non_q_t_perp_rad_bins = non_q_t_perp[1]
        
        
        if span_cut:
            
            q_anis_rad_bins_tmp = np.array([])
            q_beta_rad_bins_tmp = np.array([])
            q_alfvenicity_rad_bins_tmp = np.array([])
            q_t_perp_rad_bins_tmp = np.array([])
            
            non_q_anis_rad_bins_tmp = np.array([])
            non_q_beta_rad_bins_tmp = np.array([])
            non_q_alfvenicity_rad_bins_tmp = np.array([])
            non_q_t_perp_rad_bins_tmp = np.array([])
            
            for memes in good_span_times:
                t0 = memes[0]
                tf = memes[1]
                
                q_span_where = np.where((q_times_rad_bins>t0)&(q_times_rad_bins<tf))
                q_span_where = q_span_where[0]
                
                non_q_span_where = np.where((non_q_times_rad_bins>t0)&(non_q_times_rad_bins<tf))
                non_q_span_where = non_q_span_where[0]
                
                if len(q_span_where) != 0:
                
                    q_anis_rad_bins_tmp = np.append(q_anis_rad_bins_tmp,q_anis_rad_bins[q_span_where])
                    q_beta_rad_bins_tmp = np.append(q_beta_rad_bins_tmp,q_beta_rad_bins[q_span_where])
                    q_alfvenicity_rad_bins_tmp = np.append(q_alfvenicity_rad_bins_tmp,q_alfvenicity_rad_bins[q_span_where])
                    q_t_perp_rad_bins_tmp = np.append(q_t_perp_rad_bins_tmp,q_t_perp_rad_bins[q_span_where])
           
                if len(non_q_span_where) != 0:
                    
                    non_q_anis_rad_bins_tmp = np.append(non_q_anis_rad_bins_tmp,non_q_anis_rad_bins[non_q_span_where])
                    non_q_beta_rad_bins_tmp = np.append(non_q_beta_rad_bins_tmp,non_q_beta_rad_bins[non_q_span_where])
                    non_q_alfvenicity_rad_bins_tmp = np.append(non_q_alfvenicity_rad_bins_tmp,non_q_alfvenicity_rad_bins[non_q_span_where])
                    non_q_t_perp_rad_bins_tmp = np.append(non_q_t_perp_rad_bins_tmp,non_q_t_perp_rad_bins[non_q_span_where])
                
            q_anis_rad_bins = q_anis_rad_bins_tmp
            q_beta_rad_bins = q_beta_rad_bins_tmp
            q_alfvenicity_rad_bins = q_alfvenicity_rad_bins_tmp
            q_t_perp_rad_bins = q_t_perp_rad_bins_tmp
            
            non_q_anis_rad_bins = non_q_anis_rad_bins_tmp
            non_q_beta_rad_bins = non_q_beta_rad_bins_tmp
            non_q_alfvenicity_rad_bins = non_q_alfvenicity_rad_bins_tmp
            non_q_t_perp_rad_bins = non_q_t_perp_rad_bins_tmp
        
        
        # breakpoint()
        
        y_datas = [q_anis_rad_bins,non_q_anis_rad_bins]
        x_datas = [q_beta_rad_bins,non_q_beta_rad_bins]
        c_datas = [q_alfvenicity_rad_bins,non_q_alfvenicity_rad_bins]
        
        labels = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']
        titles = ['Quiscent Solar Wind','Non-Quiescent Solar Wind']

        cmaps = ['autumn','autumn']
        colors = ['tab:blue','tab:blue']
        
        inst_x = np.logspace(np.log10(0.0001), np.log10(50.0),200)
        
        a1 = 0.65
        b1 = 0.4
        beta01 = -0.0004
        inst_anis_ion_cyc = (1 + a1/(inst_x-beta01)**b1) #Ion Cyclotron Instability, Hellinger 2006
        
        a2 = 0.77
        b2 = 0.76
        beta02 = -0.016
        # beta02 = 0
        inst_anis_mirror = (1 + a2/(inst_x-beta02)**b2) #Mirror Instability, Hellinger 2006
        
        a3 = -0.47
        b3 = 0.53
        beta03 = 0.59
        inst_anis_par_firehose = (1 + a3/(inst_x-beta03)**b3) #Oblique Firehose Instability, Hellinger 2006
         
        a4 = -1.4
        b4 = 1
        beta04 = -0.11
        inst_anis_obl_firehose = (1 + a4/(inst_x-beta04)**b4) #Oblique Firehose Instability, Hellinger 2006

        
        for ii in range(2):
        
            axs = fig.add_subplot(gs[3*j+ii])
            
            # print(3*j+ii)
        
            y_space = np.logspace(np.log10(0.1), np.log10(10.0), bin_num)
            # x_space = np.logspace(np.log10(0.0001), np.log10(30.0), bin_num)
            x_space = np.logspace(np.log10(0.0001), np.log10(30.0), bin_num)
            hist2d,xedge,yedge = np.histogram2d(x_datas[ii],y_datas[ii], bins=(x_space,y_space))
            
            xcenters = (xedge[:-1] + xedge[1:]) / 2
            ycenters = (yedge[:-1] + yedge[1:]) / 2

            # breakpoint()
            
            histo = np.transpose(hist2d)
            
            # breakpoint()
            # peaks = fp.fit(histo)
            # peak_array = np.array(peaks['persistence'])
            
            # Finding the index of the maximum value in the flattened array
            max_index_flat = np.argmax(histo)
            print(np.nanmax(histo))
            # Converting the flattened index into 2D indices
            max_index_2d = np.unravel_index(max_index_flat, histo.shape)
            
            # main_peak = peak_array[0]
            main_peak_y = max_index_2d[0] #y-coordinate of the main peak
            main_peak_x = max_index_2d[1] #x-coordinate of the main peak
  
            main_peak_x_hist = histo[main_peak_y,:] #nets you the 1d histogram along the x axis at peak y-position
            main_peak_y_hist = histo[:,main_peak_x] #nets you the 1d histogram along the y axis at peak x-position
            
            spline_x = UnivariateSpline(xcenters, main_peak_x_hist-np.max(main_peak_x_hist)/2, s=0) #find FWHM of x 
            spline_y = UnivariateSpline(ycenters, main_peak_y_hist-np.max(main_peak_y_hist)/2, s=0) #and y coordinates
            
            r1x, r2x = spline_x.roots()[:2]
            r1y, r2y = spline_y.roots()[:2]
            
            
            # test plot
            

            # hist_x_test = np.array(histo)
            # hist_x_test[main_peak_y,:]=np.nan
            # # hist_x_test[:,main_peak_x]=np.nan

            # # hist_y_test = np.array(histo)
            # # hist_y_test[:,main_peak_x]=np.nan
            
            # plt.pcolormesh(xcenters,ycenters,hist_x_test)
            # plt.xscale("log")
            # plt.yscale("log")
            
            # breakpoint()
            
            if ii == 0:
                q_peaks.append([xcenters[main_peak_x],ycenters[main_peak_y]])
                x_errs_q.append([r1x,r2x])
                y_errs_q.append([r1y,r2y])
                # print([xcenters[main_peak_x],ycenters[main_peak_y]])
            else:
                non_q_peaks.append([xcenters[main_peak_x],ycenters[main_peak_y]])
                x_errs_non_q.append([r1x,r2x])
                y_errs_non_q.append([r1y,r2y])
    
            r_contour = axs.contour(xcenters,ycenters,histo, cmap=cmaps[ii], vmin=20, levels=6,zorder=2)
            
            # breakpoint()
            
            # norm= mpl.colors.Normalize(vmin=r_contour.cvalues.min(), vmax=r_contour.cvalues.max())
            # # a previous version of this used
            # #norm= matplotlib.colors.Normalize(vmin=cs.vmin, vmax=cs.vmax)
            # # which does not work any more
            # sm = plt.cm.ScalarMappable(norm=norm, cmap = r_contour.cmap)
            # sm.set_array([])
            # divider = make_axes_locatable(axs)
            # cax = divider.append_axes('right', size='5%', pad=0.05)
            # cb = fig.colorbar(sm,cax=cax)
            # cb.set_label("Contour Counts",fontsize=20)
            
            # cb = fig.colorbar(r_contour)
            # fig1.colorbar(CS)
    
            delete_contour(r_contour,1)
            # sct = axs.scatter(x_datas[ii],y_datas[ii],marker=',',c=c_datas[ii],s=1,zorder=1,cmap='rainbow',vmax=6)
            sct = axs.scatter(x_datas[ii],y_datas[ii],marker=',',s=1,zorder=1)
            # axs.scatter(x_datas[ii],y_datas[ii],marker=',',color=colors[ii],s=1,zorder=1)
            
            axs.plot(inst_x,inst_anis_ion_cyc,linestyle='-',zorder=3,color='black',label='Ion Cyclotron Instability')
            axs.plot(inst_x,inst_anis_mirror,linestyle='-',zorder=4,color='blue',label='Mirror Instability')
            axs.plot(inst_x,inst_anis_par_firehose,linestyle='-',zorder=5,color='lime',label='Parallel Firehose')
            
            axs.text(0.19,0.10,'$N_{max}$ = '+str(int(np.nanmax(histo))),fontsize=18,zorder=6)
            # axs.plot(inst_x,inst_anis_obl_firehose,linestyle='-',zorder=6,color='firebrick',label='Oblique Firehose')
  
            # axs.axvline(x = 1, color = 'grey', linestyle = 'dashed', label = 'axvline - full height')
            # axs.axhline(y = 1, color = 'grey', linestyle = 'dashed', label = 'axvline - full height')
            # axs.scatter(q_beta_par_full,q_anis_ben_full,marker=',',color='tab:orange',label='Quiescent Solar Wind',s=1)
            
            # axs.set_title(titles[ii],fontsize=32)
            # axs.set_ylabel('Temperature Anisotropy',fontsize=32)
            # axs.set_xlabel('Plasma Beta Parallel',fontsize=32)

            axs.tick_params(axis='both', which='major', labelsize=24)
            axs.set_xlim(0.0008,30)
            axs.set_ylim(0.08,12)

            axs.set_xscale("log")
            axs.set_yscale("log")
            axs.grid()
            
            axs.tick_params(width=3, length=7)
            
            if j == 0:
                fig.text(title_pos[ii],0.888, (labels[ii]), ha="center", va="center",fontsize=22)
                # fig.text(0.5,0.91,'Brazil Plots vs Rs, Bins: '+str(bin_num),ha="center", va="center",fontsize=28)
                fig.text(0.5,0.91,'Brazil Plots vs Spacecraft Position in $R_{\odot}$',ha="center", va="center",fontsize=28)
                fig.text(0.5,0.08,'Plasma Beta Parallel ($β_{\parallel p}$)',ha="center", va="center",fontsize=22)
                fig.text(0.01,0.5,'Proton Temperature Anisotropy ($\mathcal{R}$)',ha="center", va="center", rotation=90,fontsize=24)
                
            
            if ii ==1:
                for tick in axs.yaxis.get_major_ticks():
                    tick.tick1line.set_visible(False)
                    tick.tick2line.set_visible(False)
                    tick.label1.set_visible(False)
                    tick.label2.set_visible(False)
                axs.set_yticklabels([])
                axs.set_ylabel('')
                
            if j!=n_rads-1:
                for tick in axs.xaxis.get_major_ticks():
                    tick.tick1line.set_visible(False)
                    tick.tick2line.set_visible(False)
                    tick.label1.set_visible(False)
                    tick.label2.set_visible(False)
                axs.set_xticklabels([])
                axs.set_xlabel('')
            
        
        fig.text(-0.1,lab_pos[j], (r_labs_out[j]+" $R_{\odot}$ \n - \n "+r_labs_in[j]+" $R_{\odot}$"), ha="center", va="center", rotation=12,fontsize=24)
        
        if j==1:
        
            # Enable LaTeX rendering
            # plt.rc('text', usetex=True)
            cbar_ax = fig.add_axes([0.90, 0.15, 0.012, 0.7])
            # fig.colorbar(im, cax=cbar_ax)
        
            # ax3 = plt.subplot(gs[3*j+ii+1])
            
            # cb = fig.colorbar(sct,cax=cbar_ax)

            
            # cb = fig.colorbar(r_contour,cax=cbar_ax)
            norm= mpl.colors.Normalize(vmin=0, vmax=1)
            # a previous version of this used
            #norm= matplotlib.colors.Normalize(vmin=cs.vmin, vmax=cs.vmax)
            # which does not work any more
            sm = plt.cm.ScalarMappable(norm=norm, cmap = r_contour.cmap)
            sm.set_array([])
            cb = fig.colorbar(sm,cax=cbar_ax)
            # cb.set_label("Bin Counts$/N_{max}$",fontsize=20)
            # breakpoint()
            # cb.ax.get_yticklabels()[-1]='yeah boy'
            # yticks = cb.ax.get_yticklabels()
            # yticks[-1].set_text('$1 × N_{max}$')
            # cb.ax.set_yticklabels(yticks)
            cb.set_label("Normalized Bin Counts",fontsize=20)
            for t in cb.ax.get_yticklabels():
                  t.set_fontsize(20)
            
        
    plt.subplots_adjust(wspace=0.02, hspace=0.01)
    leg = axs.legend(fontsize=16,loc='upper right',markerscale=5)
    
    # plt.tight_layout()
    plt.show()
    
    plt.clf()
    plt.cla()
    plt.close('all')
    plt.close(fig)
    
    
    
    q = np.array(q_peaks)
    non_q = np.array(non_q_peaks)
    
    q_x_errs = np.array(x_errs_q)
    q_y_errs = np.array(y_errs_q)
    
    non_q_x_errs = np.array(x_errs_non_q)
    non_q_y_errs = np.array(y_errs_non_q)
    
    q_x_err_mins = []
    q_x_err_maxs = []
    for i in range(len(q[:,0])):
        errs = abs(q_x_errs[i,:] - q[i,0])
        q_x_err_mins.append(errs[0])
        q_x_err_maxs.append(errs[1])
        
    q_x_err = [q_x_err_mins,q_x_err_maxs]
        
    q_y_err_mins = []
    q_y_err_maxs = []
    for i in range(len(q[:,1])):
        errs = abs(q_y_errs[i,:] - q[i,1])
        q_y_err_mins.append(errs[0])
        q_y_err_maxs.append(errs[1])
        
    q_y_err = [q_y_err_mins,q_y_err_maxs]
        
    non_q_x_err_mins = []
    non_q_x_err_maxs = []
    for i in range(len(non_q[:,0])):
        errs = abs(non_q_x_errs[i,:] - non_q[i,0])
        non_q_x_err_mins.append(errs[0])
        non_q_x_err_maxs.append(errs[1])
        
    non_q_x_err = [non_q_x_err_mins,non_q_x_err_maxs]
        
    non_q_y_err_mins = []
    non_q_y_err_maxs = []
    for i in range(len(non_q[:,1])):
        errs = abs(non_q_y_errs[i,:] - non_q[i,1])
        non_q_y_err_mins.append(errs[0])
        non_q_y_err_maxs.append(errs[1])
        
    non_q_y_err = [non_q_y_err_mins,non_q_y_err_maxs]
    
    # breakpoint()
    
    fig = plt.figure(figsize=(15,15))
    
    axs = fig.add_subplot(111)
    
    axs.plot(inst_x,inst_anis_ion_cyc,linestyle='-',zorder=3,color='black',label='Ion Cyclotron Instability')
    axs.plot(inst_x,inst_anis_mirror,linestyle='-',zorder=4,color='blue',label='Mirror Instability')
    axs.plot(inst_x,inst_anis_par_firehose,linestyle='-',zorder=5,color='lime',label='Parallel Firehose')
    
    axs.plot(q[:,0],q[:,1],marker='^',zorder=6,color='tab:orange',label='Q region peak')
    axs.plot(non_q[:,0],non_q[:,1],marker='s',zorder=6,color='tab:blue',label='Non Q peak')
    
    axs.errorbar(q[:,0],q[:,1],xerr=q_x_err,yerr=q_y_err,capsize=3,color='orange')
    axs.errorbar(non_q[:,0],non_q[:,1],xerr=non_q_x_err,yerr=non_q_y_err,capsize=3,color='deepskyblue')
    
    # breakpoint()
    
    #--plot Enc 13 ICME wake--#
    
    wake_peak = [0.0021394602383593133, 0.5073189320733875]
    wake_x_errs =[[0.001612548024810383], [0.004481322296380754]]
    wake_y_errs = [[0.3780150197545924], [0.6378177701428402]]
    
    axs.plot(wake_peak[0],wake_peak[1],marker='8',zorder=6,color='tab:purple',label='Enc 13 ICME Wake')
    axs.errorbar(wake_peak[0],wake_peak[1],xerr=wake_x_errs,yerr=wake_y_errs,capsize=3,color='purple')
    
    #-------------------------#
    
    
    axs.tick_params(axis='both', which='major', labelsize=24)
    axs.set_xlim(0.0008,30)
    axs.set_ylim(0.08,12)

    axs.set_xscale("log")
    axs.set_yscale("log")
    axs.grid()
    
    # axs.set_title('Evolution of Solar Wind vs Distance, Bins: '+str(bin_num),fontsize=32)
    axs.set_title('Evolution of Solar Wind vs Spacecraft Position in $R_{\odot}$',fontsize=32)
    axs.set_ylabel('Temperature Anisotropy ($\mathcal{R}$)',fontsize=26)
    axs.set_xlabel('Plasma Beta Parallel ($β_{\parallel p}$)',fontsize=26)
    
    axs.tick_params(width=3, length=7)
    
    plt.subplots_adjust(wspace=0.02, hspace=0.01)
    leg = axs.legend(fontsize=16,loc='upper right',markerscale=3)
    
    plt.show()
    

def alf_hist(span_cut=True,save=False):
    
    #------------------cut out bad SPAN times------------------#
    
    # span_time = []
    # span_flag = []
    # span_flag_av = []
    # span_flag_ratio = []
    # span_rad = []
    good_span_times = good_span_times_all()
    
    
    fig = plt.figure(figsize=(15,15))
    # radial_bins = [[8,15],[15,25],[25,35],[35,45],[45,55],[55,65],[65,75]]
    radial_bins = [[8,15],[15,25],[25,35]]
    if span_cut:
        q_range_num = [42,55,31]
    else:
        q_range_num = [42,80,97]
    
    for i in range(len(radial_bins)): 
    
        bins = radial_bins[i]
        
        tplot_savename = 'Brazil_data_'+str(bins[0])+'_to_'+str(bins[1])+'_Rs.cdf'
        tplot_savepath = str(Path('~/Documents/BrazilPlots/').expanduser()) + '/'   
        
        pys.tplot_restore(tplot_savepath+tplot_savename)

        q_brazil = pys.get_data("q_region_times")
        q_times_rad_bins = q_brazil[0]
        
        non_q_brazil = pys.get_data("non_q_region_times")
        non_q_times_rad_bins = non_q_brazil[0]

        # q_brazil = pys.get_data("q_region_brazil")
        # q_beta_rad_bins = q_brazil[0]
        # q_anis_rad_bins = q_brazil[1]
        
        # non_q_brazil = pys.get_data("non_q_region_brazil")
        # non_q_beta_rad_bins = non_q_brazil[0]
        # non_q_anis_rad_bins = non_q_brazil[1]
        
        q_color = pys.get_data("q_color_scale")
        q_alfvenicity_rad_bins = q_color[0]
        
        non_q_color = pys.get_data("non_q_color_scale")
        non_q_alfvenicity_rad_bins = non_q_color[0]
        
        if span_cut:
            
            q_times_tmp = np.array([])
            # q_anis_rad_bins_tmp = np.array([])
            # q_beta_rad_bins_tmp = np.array([])
            q_alfvenicity_rad_bins_tmp = np.array([])
            
            non_q_times_tmp = np.array([])
            # non_q_anis_rad_bins_tmp = np.array([])
            # non_q_beta_rad_bins_tmp = np.array([])
            non_q_alfvenicity_rad_bins_tmp = np.array([])
            
            for memes in good_span_times:
                t0 = memes[0]
                tf = memes[1]
                
                q_span_where = np.where((q_times_rad_bins>t0)&(q_times_rad_bins<tf))
                q_span_where = q_span_where[0]
                
                non_q_span_where = np.where((non_q_times_rad_bins>t0)&(non_q_times_rad_bins<tf))
                non_q_span_where = non_q_span_where[0]
                
                if len(q_span_where) != 0:
                
                    q_times_tmp = np.append(q_times_tmp,q_times_rad_bins)
                    # q_anis_rad_bins_tmp = np.append(q_anis_rad_bins_tmp,q_anis_rad_bins[q_span_where])
                    # q_beta_rad_bins_tmp = np.append(q_beta_rad_bins_tmp,q_beta_rad_bins[q_span_where])
                    q_alfvenicity_rad_bins_tmp = np.append(q_alfvenicity_rad_bins_tmp,q_alfvenicity_rad_bins[q_span_where])
           
                if len(non_q_span_where) != 0:
                    
                    non_q_times_tmp = np.append(non_q_times_tmp,non_q_times_rad_bins)
                    # non_q_anis_rad_bins_tmp = np.append(non_q_anis_rad_bins_tmp,non_q_anis_rad_bins[non_q_span_where])
                    # non_q_beta_rad_bins_tmp = np.append(non_q_beta_rad_bins_tmp,non_q_beta_rad_bins[non_q_span_where])
                    non_q_alfvenicity_rad_bins_tmp = np.append(non_q_alfvenicity_rad_bins_tmp,non_q_alfvenicity_rad_bins[non_q_span_where])
                
            q_times_rad_bins = q_times_tmp
            # q_anis_rad_bins = q_anis_rad_bins_tmp
            # q_beta_rad_bins = q_beta_rad_bins_tmp
            q_alfvenicity_rad_bins = q_alfvenicity_rad_bins_tmp
            
            non_q_times_rad_bins = non_q_times_tmp
            # non_q_anis_rad_bins = non_q_anis_rad_bins_tmp
            # non_q_beta_rad_bins = non_q_beta_rad_bins_tmp
            non_q_alfvenicity_rad_bins = non_q_alfvenicity_rad_bins_tmp

        # y_datas = [q_anis_rad_bins,non_q_anis_rad_bins]
        x_datas = [q_times_rad_bins,non_q_times_rad_bins]
        c_datas = [q_alfvenicity_rad_bins,non_q_alfvenicity_rad_bins]
    
        #-----------------------------histogram plots----------------------------#
        
        # radial_bins = [[8,15],[15,25],[25,35],[35,45],[8,40]]
        
        # radial_bins = [[35,45],[25,35],[15,25],[8,15],[8,40]]
        
        # n_rads = len(radial_bins)-1
        n_rads = 3
        # n_rads = len(radial_bins)
        
        n_types = 1
        
        # breakpoint()
        
        # radial_bins = [[1,15],[15,35]]
        # fig = plt.figure(figsize=(10,25))
        # fig = plt.figure(figsize=(20,15))
        # fig = plt.figure(figsize=(15,15))
        
        # fig.suptitle(datatype+" Histogram "+title_mod+" Rs",fontsize=36)
        # r_labs_in = ['13.3','15','25','35']
        # r_labs_out = ['15','25','35','45']
        
        r_labs_in = ['13.3','15','25','35','45','55','65']
        r_labs_out = ['15','25','35','45','55','65','75']
        
        r_labs_in = r_labs_in[0:n_rads]
        r_labs_out = r_labs_out[0:n_rads]
        
        r_labs_in.reverse()
        r_labs_out.reverse()
        
        # breakpoint()

    
    # for k in range(n_types):
        # print(k)
        
        # q_data_full = data_types[k]
        # non_q_data_full = data_types[k]
        d_label = 'Alfvén Mach Number'
        
        # breakpoint()
        
        q_time_single = q_times_rad_bins
        non_q_time_single = non_q_times_rad_bins
        
        q_data_single = q_alfvenicity_rad_bins
        non_q_data_single = non_q_alfvenicity_rad_bins
        
        n_bin_single = 60
        drange_single = (0,6)
        
        # for j in range(n_rads):
            
        rad_bins = radial_bins[i]
        
        # q_rad_where = np.where((q_pos_full>rad_bins[0])&(q_pos_full<rad_bins[1]))
        # q_rad_where = q_rad_where[0]
        
        # non_q_rad_where = np.where((non_q_pos_full>rad_bins[0])&(non_q_pos_full<rad_bins[1]))
        # non_q_rad_where = non_q_rad_where[0]
        
        # q_ave_where = np.where((q_pos_average_full>rad_bins[0])&(q_pos_average_full<rad_bins[1]))
        # q_ave_where = q_ave_where[0]
        
        # q_range_num = len(q_ave_where)
        
        title_mod = "for radial distances of "+str(rad_bins[0])+" - "+str(rad_bins[1])
        
        q_times_rad_bins = q_time_single
        non_q_times_rad_bins = non_q_time_single
        
        q_data_rad_bins = q_data_single
        non_q_data_rad_bins = non_q_data_single
        
        # q_rad_starts = q_start_full
        # q_rad_ends = q_end_full
        
        # breakpoint()
        
        q_mean = np.nanmean(q_data_rad_bins)
        q_std = np.nanstd(q_data_rad_bins)
        non_q_mean = np.nanmean(non_q_data_rad_bins)
        non_q_std = np.nanstd(non_q_data_rad_bins)
        
        # if rad_bins[0] == 8:
        print()
        print("Number of Quiescent Regions: "+str(q_range_num[i]))
        print('Radial Bin: '+str(rad_bins[0])+'-'+str(rad_bins[1]))
        print(d_label+' Q Average: '+str(round(q_mean,2))+' ± '+str(round(q_std,2)))
        print(d_label+' Non-Q Average: '+str(round(non_q_mean,2))+' ± '+str(round(non_q_std,2)))
        print()
        
        q_med = np.nanmedian(q_data_rad_bins)
        non_q_med = np.nanmedian(non_q_data_rad_bins)
        
        # if span_cut:
            
        #     q_data_rad_bins_tmp = np.array([])
        #     non_q_data_rad_bins_tmp = np.array([])

        #     # breakpoint()
        #     q_counts_new = 0
        #     for memes in good_span_times:
        #         t0 = memes[0]
        #         tf = memes[1]
                
        #         q_span_where = np.where((q_times_rad_bins>t0)&(q_times_rad_bins<tf))
        #         q_span_where = q_span_where[0]
                
        #         # print(q_span_where)
                
        #         non_q_span_where = np.where((non_q_times_rad_bins>t0)&(non_q_times_rad_bins<tf))
        #         non_q_span_where = non_q_span_where[0]
                
        #         if len(q_span_where) != 0:
                
        #             q_data_rad_bins_tmp = np.append(q_data_rad_bins_tmp,q_data_rad_bins[q_span_where])
           
        #         if len(non_q_span_where) != 0:
                    
        #             non_q_data_rad_bins_tmp = np.append(non_q_data_rad_bins_tmp,non_q_data_rad_bins[non_q_span_where])
                    
                
        #         # # breakpoint()
        #         # for jj in range(len(q_rad_starts)):
                    
        #         #     if ((q_rad_starts[jj]>t0)&(q_rad_starts[jj]<tf)) or ((q_rad_ends[jj]>t0)&(q_rad_ends[jj]<tf)):
                        
        #         #         if q_counts_new == len(q_rad_starts): 
        #         #             pass #just means that all quiescent regions are contributing after cutting for SPAN.
        #         #                  #Passing here avoids double counting as quiescent regions can span *ba dn tsst* two good portions of SPAN but be chopped in the middle.
        #         #         else:
        #         #             q_counts_new+=1
                        
            
                
        #     q_data_rad_bins = q_data_rad_bins_tmp
        #     non_q_data_rad_bins = non_q_data_rad_bins_tmp
        #     # q_range_num = q_counts_new
        
        
        # q_mean = np.nanmean(q_data_rad_bins)
        # q_std = np.nanstd(q_data_rad_bins)
        # non_q_mean = np.nanmean(non_q_data_rad_bins)
        # non_q_std = np.nanstd(non_q_data_rad_bins)
        
        # if rad_bins[0] == 8:
            
        # print("Number of Quiescent Regions: "+str(q_range_num))
        # print('Radial Bin: '+str(rad_bins[0])+'-'+str(rad_bins[1]))
        # print(d_label+' Q Average: '+str(round(q_mean,2))+' ± '+str(round(q_std,2)))
        # print(d_label+' Non-Q Average: '+str(round(non_q_mean,2))+' ± '+str(round(non_q_std,2)))
        # print()
        
        # q_med = np.nanmedian(q_data_rad_bins)
        # non_q_med = np.nanmedian(non_q_data_rad_bins)
        
        
        # breakpoint()
        x_datas = [non_q_data_rad_bins,q_data_rad_bins]

        labels = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']
        titles = ['Non-Quiescent Solar Wind','Quiescent Solar Wind']

        cmaps = ['autumn','autumn']
        colors = ['tab:blue','tab:orange']
        

        
        # axs = fig.add_subplot(1,1,1)
        # print(j+k+1)
        index = n_types*i+1
        # if k ==0:
        axs = fig.add_subplot(n_rads,n_types,index)
        # axs = fig.add_subplot(n_rads,1,j+1)
        
        bins = np.linspace(drange_single[0],drange_single[1], n_bin_single)
        hist1, _ = np.histogram(x_datas[0], bins=bins)
        hist2, _ = np.histogram(x_datas[1], bins=bins)
        
        hist1_norm = hist1 / np.sum(hist1)
        hist2_norm = hist2 / np.sum(hist2)
        
        # Calculate error bars for each bin (normalized)
        error1 = np.sqrt(hist1) / np.sum(hist1)
        error2 = np.sqrt(hist2) / np.sum(hist2)
        
        # Plot histograms with error bars
        axs.bar(bins[:-1], hist1_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[0],edgecolor='black')
        axs.bar(bins[:-1], hist2_norm, width=np.diff(bins), align='center', alpha=0.5, label=labels[1],edgecolor='black')
        axs.errorbar(bins[:-1], hist1_norm, yerr=error1, fmt='none', color='k', capsize=3)
        axs.errorbar(bins[:-1], hist2_norm, yerr=error2, fmt='none', color='k', capsize=3)
        
        # axs.set_ylabel("Normalized Counts",fontsize=32)
        # axs.set_xlabel(datatype,fontsize=32)
        axs.tick_params(axis='x', which='major', labelsize=24)
        
        axs.set_xlim(drange_single)
        # axs.set_xlim((0,175))
        
        if i!=n_rads-1:
            # axs.tick_params('x', labelbottom=False)
            axs.set_xticks([])
            
        # axs.tick_params('y', labelbottom=False)
        axs.set_yticks([])
        
        if i==0:
            # x_pos = 0.1
            x_pos = 0.4
        else:
            x_pos = 0.4
        
        axs.text(x_pos,0.65,"Number of Quiescent Regions: "+str(q_range_num[i]),fontsize=32,transform=axs.transAxes)
        axs.text(x_pos,0.55,"Quiescent Mean: "+str(round(q_mean,2))+' ± '+str(round(q_std,2)),fontsize=32,transform=axs.transAxes)
        axs.text(x_pos,0.45,"Non-Quiescent Mean: "+str(round(non_q_mean,2))+' ± '+str(round(non_q_std,2)),fontsize=32,transform=axs.transAxes)
        # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*4.4,"Quiescent Median: "+str(q_med),fontsize=32)
        # axs.text(bins[int(n_bins/4)],np.max(hist1_norm)-np.mean(hist1_norm)*5.4,"Non-Quiescent Median: "+str(non_q_med),fontsize=32)
        # 
        # plt.subplots_adjust(wspace=0.01, hspace=0)
        
        if index==1:
            leg = axs.legend(fontsize=20,loc='upper right',markerscale=5)
        plt.tight_layout()
        
        # fig.text(-0.035,0.25*k+0.14, (r_labs_out[k]+" Rs \n - \n "+r_labs_in[k]+" Rs"), ha="center", va="center", rotation=12,fontsize=32)
        
        fig.text(-0.035,(1/n_rads)*i+0.14, (r_labs_out[i]+" $R_{\odot}$ \n - \n "+r_labs_in[i]+" $R_{\odot}$"), ha="center", va="center", rotation=12,fontsize=32)
        

    
    # fig.text((1/n_types)*k+0.13,1.015, data_types[k], ha="center", va="center",fontsize=32)
    # fig.text((1/n_types)*k+0.13,-0.015, units[k], ha="center", va="center",fontsize=32)
    
    fig.text((1/n_types)*0+0.5,1.015, 'Alfvén Mach Number', ha="center", va="center",fontsize=32)
    fig.text((1/n_types)*0+0.5,-0.015, '$V_{sw}/V_{Alf}$', ha="center", va="center",fontsize=32)
    # plt.show()

    # fig.text(-0.035,0.25*3+0.14, "45 Rs \n - \n 35 Rs", ha="center", va="center", rotation=12,fontsize=32)
    fig.text(-0.1,0.525, "Radial Distance", ha="center", va="center", rotation=90,fontsize=38)
    fig.text(0.5,1.05, "Quiescent Region Property Histograms", ha="center", va="center",fontsize=32)
    plt.subplots_adjust(wspace=0.02, hspace=0.02)
    
    if save:
        # save_path = str(Path('~/Desktop/Quiescent Region Connectivity/Plots/Histograms/').expanduser()) + '/'+file_mod+'/'
        # save_name = 'quiescent_'+dtype+'_histogram_'+str(rad_bins[0])+"_to_"+str(rad_bins[1])+'_Rs.png'
        
        # if not os.path.exists(save_path):
        #     print('should work')
        #     os.makedirs(save_path)
        
        # plt.savefig(save_path+save_name)
        pass
    
    else:
        plt.show()
        
    plt.clf()
    plt.cla()
    plt.close('all')
    plt.close(fig)
    
def quiescent_volume(enc='all',enc_radius=65):
    
    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        # enc = list(range(1,18))
        # enc_arr = enc_flt[0:17]
        
        enc = list(range(1,19))
        enc_arr = enc_flt[0:18]
        # enc = list(range(1,17))
        # enc_arr = enc_flt[0:16]
        
        title_mod = 'for All Encounters'
        
    elif enc == 'no 13':
        enc = list(range(2,13))
        enc.extend(range(14,17))
        # breakpoint()
        enc_arr = [enc_flt[i-1] for i in enc]
        # enc_arr = enc_flt[enc]
        title_mod = 'for All Encounters, no 1 or 13'    
    
    if enc == 'no 1':
        enc = list(range(2,17)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        enc_arr = enc_flt[1:16]
        title_mod = 'for All Encounters, no 1'
    
    elif type(enc)==int:
        enci = enc-1
        encs = [enci]
        enc_arr = [enc_flt[enci]]
    else:
        
        
        enc_arr = [enc_flt[i-1] for i in enc]

    
    #----------------------Organizing CSVs for in Data-------------------------#

    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    # csv_names = os.listdir(csv_path)
    # csv_names.remove('.DS_Store')
    
    csv_names = glob.glob(csv_path+'*_raw.csv')
    
    enc_tag = []
    for i in csv_names:
        
        a = re.findall(r'\d+',i[25:])
        enc_tag.append(int(a[0]))
    
    csv_names = sort_list(csv_names,enc_tag)
    enc_tag = sort_list(enc_tag,enc_tag)
    
    # filelist = []
    # for j in csv_names:
    #     j = csv_path+j
    #     filelist.append(j)
    
    filelist = csv_names
    
    #--------------------------Start importing PSP Data-----------------------------#
    
    
    hpos_path = CONFIG['local_data_dir']+'/fields/l1/ephem_eclipj2000/full_mission/'
    pys.cdf_to_tplot(hpos_path+'spp_fld_l1_ephem_eclipj2000_20180812_090000_20300101_090000_v43.cdf')
    hpos = pys.get_data('position')
    
    hpos_time_arr = hpos[0]
    hpos_data_arr = hpos[1]
    
    # radial_bins = [[11.4,17.5],[17.5,30],[30,42.5],[42.5,55],[55,67.5]] #12.5 Rs bins
    # radial_bins = [[11.4,15],[15,25],[25,35],[35,45],[45,55],[55,65]] # 10 Rs bins
    # radial_bins = [[11.4,15],[15,20],[20,25],[25,30],[30,35],[35,40],[40,45],[45,50],[50,55],[55,60],[60,65]] # 5 Rs bins
    radial_bins = [[11.4,12.5],[12.5,15],[15.0,17.5],[17.5,20.0], [20,22.5], [22.5,25.0], [25,27.5], [27.5,30.0], [30,32.5], [32.5,35.0], [35,37.5], # 2.5 Rs bins
          [37.5,40.0], [40,42.5], [42.5,45.0], [45,47.5], [47.5,50.0], [50,52.5], [52.5,55.0], [55,57.5], [57.5,60.0], [60,62.5], [62.5,65.0]]


    
    pos_time_full = np.array([])
    pos_full = np.array([])
    
    v_time_full = np.array([])
    v_mag_full = np.array([])
    
    step_time_full = np.array([])
    step_full = np.array([])
    
    dummy = 0
    for enc in enc_arr:
        
        # csv_name = 'enc_'+str(encs[dummy])+'_regions_raw.csv'
        
        enc_str = pys.time_string(enc[0])
        enc_end = pys.time_string(enc[1])
        
        hpos_where = np.where((hpos_time_arr>enc[0])&(hpos_time_arr<enc[1]))
        hpos_where = hpos_where[0]
        
        hpos_time = hpos_time_arr[hpos_where]
        
        hposx_data = hpos_data_arr[hpos_where,0]
        hposy_data = hpos_data_arr[hpos_where,1]
        hposz_data = hpos_data_arr[hpos_where,2]
        
        R = (np.sqrt(hposx_data**2+hposy_data**2+hposz_data**2)-Rs)/Rs
        
        R_where = np.where(R<enc_radius)
        R_where = R_where[0]
        
        time_select = hpos_time[R_where]
        
        t0 = pys.time_string(time_select[0])
        tf = pys.time_string(time_select[-1])
        
        pys.del_data()
        psp.spi(trange=[t0,tf],level='L3',datatype='spi_sf00',username=sweap_id,password=sweap_pass,last_version=True, no_update=True)
        
        pos_data = pys.get_data('psp_spi_SUN_DIST')
        pos_time = pos_data[0]
        pos_rs = pos_data[1]/Rs
        
        vel_sc_data = pys.get_data('psp_spi_VEL_SC')
        vel_sc_time = vel_sc_data[0]
        vel_sc = vel_sc_data[1]
        
        v_mag = np.sqrt(vel_sc[:,0]**2+vel_sc[:,1]**2+vel_sc[:,2]**2)
        
        #-------------integrate over encounter to find meters of plasma-------------#
        
        del_t = np.diff(vel_sc_time)
        del_t = np.append(del_t,del_t[-1]) #just add the last element on the end again
        
        distance_steps = v_mag*del_t #gives array of distance of plasma steps in km
        
        # total_km = np.nansum(distance_steps) #now we can sum over time steps for the whole encounter
        #                                   #and use the np.where function to sum over subsets of
        #                                   #encounters.
        
        
        pos_time_full = np.append(pos_time_full,pos_time)
        pos_full = np.append(pos_full,pos_rs)
        
        v_time_full = np.append(v_time_full,vel_sc_time)
        v_mag_full = np.append(v_mag_full,v_mag)
        
        step_time_full = np.append(step_time_full,vel_sc_time)
        step_full = np.append(step_full,distance_steps)
        
        # breakpoint()
        
        dummy+=1
        
    tot_array_list = []
    q_array_list = []
    
    for i in radial_bins:
        pos_where = np.where((pos_full>i[0])&(pos_full<i[1]))
        pos_where = pos_where[0]
        
        rad_dist_times = step_time_full[pos_where]
        rad_dist_steps = step_full[pos_where]
        
        q_data_tmp = np.array([])
        for j in filelist:
            
            q_df = pd.read_csv(j) #quiescent region Pandas dataframe
            
            q_starts = q_df['start dates'].to_numpy()
            q_ends = q_df['end dates'].to_numpy()
            q_duras = q_df['duration'].to_numpy()
            
            q_start_flt = np.array(pys.time_float(q_starts))
            q_end_flt = np.array(pys.time_float(q_ends))
            
            for k in range(len(q_start_flt)):
            
                q_where = np.where((rad_dist_times>q_start_flt[k])&(rad_dist_times<q_end_flt[k]))
                q_where = q_where[0]
                
                q_data_tmp = np.append(q_data_tmp,rad_dist_steps[q_where])
                
        q_array_list.append(q_data_tmp)
        tot_array_list.append(rad_dist_steps)
                
        
        # q_where = np.where()
        # quiescent_km = np.sum(distance_steps[q_where])
    
    q_km_list = []
    tot_km_list = []
    perc_list = []
    for i in range(len(q_array_list)):
        q_sum = np.nansum(q_array_list[i])
        tot_sum = np.nansum(tot_array_list[i])
        q_km_list.append(q_sum)
        tot_km_list.append(tot_sum)
        
        if q_sum == 0 and tot_sum == 0:
            perc_list.append(np.nan)
        else:
            perc_list.append(q_sum/tot_sum)
    
    breakpoint()
    #------------------------create plots and fit decay-----------------------#
    
    fig = plt.figure(figsize=(20,15))
    
    axs = fig.add_subplot(111)
    
    x_values = np.mean(radial_bins,axis=1)
    y_values = np.array(perc_list)*100
    
    axs.plot(x_values,y_values,linewidth=3,color='tab:blue')
    axs.scatter(x_values,y_values,s=100,color='tab:blue')
    axs.set_title('Quiescent Region Radial Falloff',fontsize=30)
    axs.set_xlabel('Parker Solar Probe radial distance ($R_{\odot}$)',fontsize=28)
    axs.set_ylabel('Percent of Solar Wind that is Quiescent (%)',fontsize=28)
    axs.tick_params(axis='both', which='major', labelsize=28)
    
    def func(x, a, b):
        return a * np.exp(-(1/b) * x)
    
    def func2(x, a, b):
        return a * (1/x) + b
    
    popt, pcov = curve_fit(func, x_values, y_values)
    
    # axs.plot(x_values, func(x_values, *popt), 'g--',
    #      label='Exponential fit: $Ae^{-x/b}$, a=%5.3f, b=%5.3f $R_{\odot}$' % tuple(popt),linewidth=3)
    
    # x_values = np.linspace(5,215)
    
    axs.plot(x_values, func(x_values, *popt), 'g--',
         label='Exponential fit: $Ae^{-x/b}$, A=%5.1f, b=%5.1f $R_{\odot}$' % tuple(popt),linewidth=3)
    
    # popt, pcov = curve_fit(func2, x_values, y_values)
    
    # axs.plot(x_values, func2(x_values, *popt), 'r--',
    #      label='$1/R^2$ fit: a=%5.3f, b=%5.3f' % tuple(popt))
    
    plt.legend(fontsize=28)
    plt.show()
    # breakpoint()
    
def quiescent_list(lower=20,upper=30,nrand = None):
    
    #----------------------Organizing CSVs for in Data-------------------------#
    csv_path = str(Path(CONFIG['region_data_dir']).expanduser()) + '/'
    csv_names = os.listdir(csv_path)
    # csv_names.remove('.DS_Store')
    csv_names = [s for s in csv_names if 'raw' in s]

    enc_tag = []
    for i in csv_names:
        
        # Find all integer numbers in the string using regular expression
        integers = re.findall(r'\d+', i)
        # Convert the extracted integers from strings to integers and append to the integers_list
        enc_tag.extend(map(int, integers))
    
    csv_names = sort_list(csv_names,enc_tag)
    enc_tag = sort_list(enc_tag,enc_tag)
    
    filelist = []
    for j in csv_names:
        j = csv_path+j
        filelist.append(j)
    
    q_start_list = np.array([])
    q_end_list = np.array([])
    q_duras_list = np.array([])
    
    for j in filelist:
        
        q_df = pd.read_csv(j) #quiescent region Pandas dataframe
        
        q_starts = q_df['start dates'].to_numpy()
        q_ends = q_df['end dates'].to_numpy()
        q_duras = q_df['duration'].to_numpy()
        
        q_start_flt = np.array(pys.time_float(q_starts))
        q_end_flt = np.array(pys.time_float(q_ends))
        
        q_start_list = np.append(q_start_list,q_starts)
        q_end_list = np.append(q_end_list,q_ends)
        q_duras_list = np.append(q_duras_list,q_duras)
        
    q_duras_list_minutes = q_duras_list/60
    
    where = np.where((q_duras_list_minutes>lower)&(q_duras_list_minutes<upper))
    where = where[0]
    
    final_starts = q_start_list[where]
    final_ends = q_end_list[where]
    ind_arr = np.array(range(len(final_starts)))
    # breakpoint()
    if nrand != None:
        # Combine the arrays column-wise
        choice = np.random.choice(ind_arr,nrand, replace=False)
        
        rand_starts = final_starts[choice]
        rand_ends = final_ends[choice]
        
        combined_array = np.column_stack((rand_starts, rand_ends))
        
        # Define the file name
        filepath = str(Path('~/Desktop/').expanduser()) + '/'
        filename = 'rand_times.csv'
        
        # Write the arrays to a CSV file
        np.savetxt(filepath+filename, combined_array, delimiter=',',fmt='%s')
        
    else:
        # Combine the arrays column-wise
        combined_array = np.column_stack((final_starts, final_ends))
        
        # Define the file name
        filepath = str(Path('~/Desktop/').expanduser()) + '/'
        filename = 'saved_times.csv'
        
        # Write the arrays to a CSV file
        np.savetxt(filepath+filename, combined_array, delimiter=',',fmt='%s')
    
    # breakpoint()
    
def temperature_analysis():
    
    tplot_path = str(Path('~/Documents/Temperature Products/Ions vs R v0/').expanduser()) + '/'
    tplot_name = 'psp_swp_T_vs_R.cdf'
    
    pys.tplot_restore(tplot_path+tplot_name)
    
    non_q = pys.get_data("SPAN_temp_full")
    non_q_rad = non_q[0]
    non_q_temp = non_q[1]
    
    q = pys.get_data("SPAN_temp_q")
    q_rad = q[0]
    q_temp = q[1]
    
    # drange = [-20,150]
    drange = [-20,150] #testing with offset, the natural ranges happen to be pretty close,
    enc_radius = 65             # adding offset helps disambiguate the axes as I'm coding.

    bincount = 30
    
    #--------------histogram for non quiescent regions----------------------#
    
    # x_bins = np.logspace(np.log10(11.4),np.log10(enc_radius),25)
    # y_bins = np.logspace(np.log10(1),np.log10(150),25)
    
    hist2d,xedge_f,yedge_f = np.histogram2d(non_q_rad,non_q_temp, bins=[25,35],range=[[11.4, enc_radius],drange])
    # hist2d,xedge_f,yedge_f = np.histogram2d(non_q_rad,non_q_temp, bins=[x_bins,y_bins])
    
    histo=hist2d
    
    xcenters_f = (xedge_f[:-1] + xedge_f[1:]) / 2
    ycenters_f = (yedge_f[:-1] + yedge_f[1:]) / 2

    temp_fit_maxs = []
    
    norm_histo_full = np.zeros(histo.shape)
    for ksj in range(len(histo)):
        
        bepo = np.nanmax(histo[ksj,:])
        # bepo = np.nansum(histo[ksj,:])
        # print(bepo)
        if bepo == 0:
            norm_histo_full[ksj,:] = histo[ksj,:]
        else:
            norm_histo_full[ksj,:] = histo[ksj,:]/bepo
        
        hist_x = ycenters_f #the x axis IN THIS CASE is the y axis of the original 2d histogram 
        hist_y = norm_histo_full[ksj,:]
        # hist_y = histo[ksj,:]

        model = SkewedGaussianModel()
        
        # set initial parameter values
        params = model.make_params(amplitude=10, center=20, sigma=20, gamma=5)
        
        # adjust parameters to best fit data.
        result = model.fit(hist_y, params, x=hist_x)
        
        # print(result.fit_report())
        # plt.plot(hist_x, hist_y, color='tab:blue')
        # # plt.plot(hist_x, result.init_fit,color='tab:orange')
        # plt.plot(hist_x, result.best_fit,color='tab:red')
        # plt.show()
        
        # temp_fit_maxs.append(hist_x[np.argmax(result.best_fit)])
        temp_fit_maxs.append(hist_x[np.argmax(hist_y)])
        # breakpoint()
    temp_fit_arr = np.array(temp_fit_maxs)
    
    # T_hist = np.array(histo)
    #--------------histogram for quiescent regions----------------------#
    
    # x_bins = np.logspace(np.log10(11.4),np.log10(enc_radius),25)
    # y_bins = np.logspace(np.log10(1),np.log10(150),25)
    
    hist2d,xedge,yedge = np.histogram2d(q_rad,q_temp, bins=[25,35],range=[[11.4, enc_radius],drange])
    # hist2d,xedge,yedge = np.histogram2d(q_rad,q_temp, bins=[x_bins,y_bins])

    histo=hist2d
    
    xcenters_q = (xedge[:-1] + xedge[1:]) / 2
    ycenters_q = (yedge[:-1] + yedge[1:]) / 2
    
    q_temp_fit_maxs = []
    q_temp_x = []
    
    norm_histo_q = np.zeros(histo.shape)
    for ksj in range(len(histo)):
        
        bepo = np.nansum(histo[ksj,:])
        
        if bepo == 0:
            norm_histo_q[ksj,:] = histo[ksj,:]
        else:
            norm_histo_q[ksj,:] = histo[ksj,:]/bepo
        
        hist_x = ycenters_q #the x axis IN THIS CASE is the y axis of the original 2d histogram 
        hist_y = norm_histo_q[ksj,:]
        
        # model = SkewedGaussianModel()
        
        # # set initial parameter values
        # params = model.make_params(amplitude=10, center=20, sigma=20, gamma=5)
        
        # # adjust parameters to best fit data.
        # result = model.fit(hist_y, params, x=hist_x)
        
        # # print(result.fit_report())
        # plt.plot(hist_x, hist_y, color='tab:blue')
        # # plt.plot(hist_x, result.init_fit)
        # plt.plot(hist_x, result.best_fit, color='tab:red')
        # plt.show()
        
        # q_temp_fit_maxs.append(hist_x[np.argmax(result.best_fit)])
        # q_temp_x.append(xcenters_q[ksj])
        
        q_temp_fit_maxs.append(hist_x[np.argmax(hist_y)])
        q_temp_x.append(xcenters_q[ksj])
        
    q_temp_fit_arr = np.array(q_temp_fit_maxs)
    q_temp_x_arr = np.array(q_temp_x)
    
    x_vals = np.linspace(1,64,num=64)
    
    def Line(x,A,m):
        y = A*x**m
        return y
    
    #-----non-quiescent line fit-----#

    nq_parameters, covariance = curve_fit(Line,xcenters_f,temp_fit_arr)
    nq_A = nq_parameters[0]
    nq_m = nq_parameters[1]
    
    nq_A_err = np.sqrt(covariance[0,0])
    nq_m_err = np.sqrt(covariance[1,1])

    # nq_line = nq_A*xcenters_f**nq_m
    nq_line = nq_A*x_vals**nq_m
    
    
    nq_label = 'Non-quiescent fit, m='+str(round(nq_m,2))+'±'+str(round(nq_m_err,2))
    
    #-------quiescent line fit--------#

    q_parameters, covariance = curve_fit(Line,xcenters_q,q_temp_fit_arr)
    q_A = q_parameters[0]
    q_m = q_parameters[1]
    
    q_A_err = np.sqrt(covariance[0,0])
    q_m_err = np.sqrt(covariance[1,1])
    
    # q_line = q_A*xcenters_q**q_m
    q_line = q_A*x_vals**q_m
    
    #---------------#
    
    q_out_parameters, covariance = curve_fit(Line,xcenters_q[8:],q_temp_fit_arr[8:])
    q_out_A = q_out_parameters[0]
    q_out_m = q_out_parameters[1]
    
    q_out_A_err = np.sqrt(covariance[0,0])
    q_out_m_err = np.sqrt(covariance[1,1])
    
    # q_out_line = q_out_A*xcenters_q**q_out_m
    q_out_line = q_out_A*x_vals**q_out_m
    
    q_out_label = 'Quiescent outside fit, m='+str(round(q_out_m,2))+'±'+str(round(q_out_m_err,2))
    
    #---------------#
    
    q_in_parameters, covariance = curve_fit(Line,xcenters_q[:8],q_temp_fit_arr[:8])
    q_in_A = q_in_parameters[0]
    q_in_m = q_in_parameters[1]
    
    q_in_A_err = np.sqrt(covariance[0,0])
    q_in_m_err = np.sqrt(covariance[1,1])
    
    
    
    # q_in_line = q_in_A*xcenters_q**q_in_m
    q_in_line = q_in_A*x_vals**q_in_m
    
    q_in_label = 'Quiescent inside fit, m='+str(round(q_in_m,2))+'±'+str(round(q_in_m_err,2))
    
    #-------------------------------generate plot-----------------------------#
    
    
    fig = plt.figure(figsize=(20,11)) 
    axs = fig.add_subplot(111)

    axs.pcolormesh(xcenters_f,ycenters_f,norm_histo_full.T,cmap='Greys',alpha=0.45)
    # axs.pcolormesh(xcenters_f,ycenters_f,T_hist.T,cmap='Greys',alpha=0.45)
    
    axs.plot(xcenters_f,temp_fit_arr, color='tab:blue',label='Non-quiescent temperature peaks',linewidth=3,alpha=0.35)
    axs.plot(xcenters_q,q_temp_fit_arr, color='tab:orange',label='Quiescent temperature peaks',linewidth=3,alpha=0.35)
    
    
    axs.plot(x_vals[12:],nq_line[12:], color='tab:blue',linestyle='dashed',label=nq_label,linewidth=3)
    axs.plot(x_vals[12:27],q_in_line[12:27], color='tab:orange',linestyle=(5, (10, 3)),label=q_in_label,linewidth=3)
    axs.plot(x_vals[27:-2],q_out_line[27:-2]-1, color='tab:orange',linestyle=(5, (10, 3)),label=q_out_label,linewidth=3)
    
    axs.set_title('$T_{p}$ vs R for Encounters 1 through 19',fontsize=36)
    # axs.set_ylabel(part_title,fontsize=24)
    # axs.set_ylabel('Solar Wind Bulk Velocity (km/s)',fontsize=24)
    axs.set_ylabel('Solar Wind Proton Core Temperature (eV)',fontsize=24)
    axs.set_xlabel('Radial Position of PSP ($R_{\odot}$)',fontsize=24)
    axs.tick_params(axis='both', which='major', labelsize=24)
    axs.tick_params(axis='x', which='minor', labelsize=20)
    
    
    scatterx = [x_vals[12],x_vals[26], x_vals[27], x_vals[-2]-1,x_vals[12],x_vals[-1]]
    scattery = [q_in_line[12],q_in_line[26], q_out_line[27]-1, q_out_line[-2]-1,nq_line[12],nq_line[-1]]
    
    axs.scatter(scatterx,scattery,zorder=6,marker='|',s=900,color='black')
    # if 'dens' not in atype:
    # axs.set_ylim(drange)
    # axs.set_ylim(125,425)
    # axs.set_ylim(0,120)
    # axs.set_xlim(15,55)
    # axs.set_xlim(10,65)
    axs.set_yscale('log')
    axs.set_xscale('log')
    
    
    adiabatic = 1300*xcenters_f**(-4/3)
    
    axs.plot(xcenters_f,adiabatic,color='red',linestyle='dashed',linewidth=2,zorder=5,label='Adiabatic Falloff m=-4/3')
    
    handles, labels = plt.gca().get_legend_handles_labels()
    
    lgnd = plt.legend(fontsize=18)
    plt.show()
    
    
    breakpoint()
    
def quiet_ham(enc=11,enc_radius=55,save=False):
    
    #----------------------Choosing which Encounters to use-------------------#
    
    if enc == 'all':
        enc = list(range(1,19))
        
        title_mod = 'for All Encounters'
        
    elif enc == 'no 13':
        enc = list(range(1,13))
        enc.extend(range(14,19))
        title_mod = 'for All Encounters, no 1 or 13'
        
    elif enc == 'no 1':
        enc = list(range(2,15)) #shortcut to exlude encounter 1, we use SPC and it gets weird.
        title_mod = 'for All Encounters, no 1'
        
    elif type(enc) is int:
        enc = [enc]
        title_mod = 'for Encounter '+str(enc[0])
        
    elif type(enc) is str and len(enc) == 1:
        enc = int(enc)
        enc = [enc]
        title_mod = 'for Encounter '+str(enc[0])
    
    else:
        title_mod = 'for Encounters '+str(enc[0])+' thru '+str(enc[-1])
        
    #------------------------ lets get hammy---------------------#
    
    # Specify the path to the directory containing CSV files
    ham_path = str(Path("~/Desktop/Quiescent Ham/Hamstrings/v00/*.csv").expanduser())
    
    # Get a list of all CSV files in the directory
    
    csv_files = glob.glob(ham_path)
    
    # Read all CSV files and concatenate them into a single DataFrame
    combined_df = pd.concat([pd.read_csv(file) for file in csv_files], ignore_index=True)
    
    ham_time = combined_df['time'].to_numpy()
    ham_data = combined_df['hamogram_2m'].to_numpy()
    
    # Convert the 'time' column to datetime
    combined_df['datetime'] = pd.to_datetime(combined_df['datetime'],format='mixed')
    
    ham_datetime = combined_df['datetime'].to_numpy()
    # breakpoint()
    for i in enc:
    
        t0, tf = utils.encounter_dates(i,enc_radius)
        t0_flt = pys.time_float(t0)
        tf_flt = pys.time_float(tf)    
    
        where = np.where((ham_time>t0_flt)&(ham_time<tf_flt))
        
        ham_time_arr = ham_time[where]
        ham_data_arr = ham_data[where]
        ham_datetime_arr = ham_datetime[where]
        
        q_time, non_q_time, q_index_arr = utils.find_quiescent_points(i,ham_time_arr)
        
        q_ham_time = q_time
        q_ham_datetime = ham_datetime_arr[q_index_arr]
        q_ham = ham_data_arr[q_index_arr]
        
        t0_min = np.min(ham_time_arr)
        tf_max = np.max(ham_time_arr)
        
        t0_mag = pys.time_string(t0_min)
        tf_mag = pys.time_string(tf_max)
        
        #-----load mag data?-----#
        psp.fields(trange=[t0_mag,tf_mag], datatype='mag_RTN_4_Sa_per_Cyc',username=fields_id,password=fields_pass, level='l2',last_version=True, no_update=True)
        mag_data = pys.get_data('psp_fld_l2_mag_RTN_4_Sa_per_Cyc')
        mag_time = mag_data[0]
        Br = mag_data[1][:,0]
        Bt = mag_data[1][:,1]
        Bn = mag_data[1][:,2]
        B = np.sqrt(Br**2+Bt**2+Bn**2)
        mag_datetime_arr = pd.to_datetime(mag_time, unit='s').to_numpy()
        
        q_mag_time, non_q_mag_time, q_mag_index_arr = utils.find_quiescent_points(i,mag_time)
        
        q_mag_Br = Br[q_mag_index_arr]
        q_mag_datetime = mag_datetime_arr[q_mag_index_arr]
        
        
        fig = plt.figure(figsize=(25,12))
        
        ax1 = fig.add_subplot(211)
        
        ax1.set_title("Quiescent Ham, Encounter "+str(i),fontsize=38)
        
        ax1.set_ylabel('Magnetic Field (nT)',fontsize=24)
        ax1.set_xlabel('Time Series',fontsize=24)
        ax1.tick_params(axis='x', labelsize=18)  # Change to desired size
        ax1.tick_params(axis='y', labelsize=18)
        
        ax1.plot(mag_datetime_arr,Br,color='tab:blue',label="Non-Quiescent Br",zorder=1)
        ax1.plot(mag_datetime_arr,B,color='black',label="|B| Magnitude",zorder=3)
        ax1.plot(q_mag_datetime,q_mag_Br,color='tab:orange',label="Delicious Quiescent Br",zorder=2)
        plt.legend(fontsize=20)
        
        
        ax2 = fig.add_subplot(212, sharex=ax1)
        
        # axs = fig.add_subplot(n_rads,1,j+1)

        ax2.set_ylabel('Hamogram 2m',fontsize=24)
        ax2.set_xlabel('Time Series',fontsize=24)
        ax2.tick_params(axis='x', labelsize=18)  # Change to desired size
        ax2.tick_params(axis='y', labelsize=18)
        
        # Change the text size of the offset label
        offset_text = ax2.xaxis.get_offset_text()  # Get the offset label
        offset_text.set_size(20)  # Set font size (e.g., 14, 16)
        
        # axs.plot(ham_datetime_arr,ham_data_arr,color='tab:blue')
        # axs.plot(q_ham_datetime,q_ham,color='tab:orange')
        
        ax2.plot(ham_datetime_arr,ham_data_arr,color='tab:blue',label="Non-Quiescent Ham")
        ax2.plot(q_ham_datetime,q_ham,color='tab:orange',label="Delicious Quiescent Ham")
        plt.legend(fontsize=20)
        fig.subplots_adjust(hspace=0)  # Zero spacing between subplots
        plt.show()
        
    # breakpoint()
    