#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Magnetic-field rotation and temperature-tensor anisotropy.

Same math as psp_regions/davidtensor.py (kept as a self-contained copy so this
package does not import the live psp_regions package). If the math is fixed or
improved here, mirror the change in psp_regions/davidtensor.py.
"""

import numpy as np


def david_rot_mat(B):
    """
    Build the (E, B, S) -> FAC rotation matrix from a magnetic field vector B.

    B : [Bx, By, Bz]
    Returns a 3x3 rotation matrix.
    """
    Bx, By, Bz = B[0], B[1], B[2]

    # Determine angles for the rotation matrices
    phi   = np.arctan(np.abs(By) / np.abs(Bx))
    theta = np.arctan(Bz / np.sqrt(Bx**2 + By**2))

    # Add in quadrant-specific adjustments to get signs right
    if Bx > 0 and By < 0:
        phi = 2. * np.pi - phi
    if Bx < 0 and By > 0:
        phi = np.pi - phi
    if Bx < 0 and By < 0:
        phi = phi + np.pi

    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)

    # Rotation about z (phi)
    rot_matrix_phi = np.array([[ cos_phi,  sin_phi, 0.],
                              [-sin_phi,  cos_phi, 0.],
                              [ 0.,       0.,      1.]])

    # Rotation about x (theta)
    rot_matrix_theta = np.array([[ cos_theta, 0.,  sin_theta],
                                [ 0.,        1.,  0.],
                                [-sin_theta, 0.,  cos_theta]])

    return np.matmul(rot_matrix_theta, rot_matrix_phi)


def david_anis(B, tensor):
    """
    Anisotropy ratio p_perp/p_par following Pashman et al. 1998, Equation 6.17.

    B : [Bx, By, Bz]
    tensor : 3x3 temperature tensor
    Returns t_anis = p_perp / p_par.
    """
    tensor = np.array(tensor)

    Mag_B = np.sqrt(B[0]**2 + B[1]**2 + B[2]**2)

    Bx = B[0]
    Bz = B[2]

    # P_perp expression
    left   = tensor[0, 0] - tensor[2, 2] * Bx**2 / Bz**2
    right  = (1 - Bx**2 / Bz**2)
    p_perp = left / right

    # P_parallel expression
    p_par = (tensor[2, 2] - p_perp * (1 - Bz**2 / Mag_B**2)) * (Mag_B**2 / Bz**2)

    t_anis = p_perp / p_par

    return t_anis


def steven_anis(B, tensor):
    """
    Anisotropy ratio T_perp/T_par (Steven's version).

    B : [Bx, By, Bz]
    tensor : 3x3 temperature tensor
    Returns t_anis = T_perp / T_par.
    """
    tensor = np.array(tensor)

    Mag_B = np.sqrt(B[0]**2 + B[1]**2 + B[2]**2)

    Bx = B[0]
    By = B[1]
    Bz = B[2]

    b_unit = np.array([Bx, By, Bz]) / Mag_B

    atempt = np.matmul(tensor, b_unit)
    T_par  = np.matmul(b_unit, atempt)
    trace  = np.trace(tensor)

    T_per = (trace - T_par) / 2

    t_anis = T_per / T_par

    return t_anis
