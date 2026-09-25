#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 21 15:30:12 2026

Uncertainty quantification.

@author: markr
"""

import numpy as np
import xarray as xr
import logging

import toa_flux_science as science


logger = logging.getLogger(__name__)


def irradiance_uncertainty(
    science_data: dict[str, np.ndarray],
    orbit_data: dict[str, np.ndarray],
    sw_adm_data: xr.Dataset | None = None,
    vis_adm_data: xr.Dataset | None = None,
    algo_config: dict | None = None,
) -> dict[str, np.ndarray]:
    """Calculates SW, VIS, and NIR irradiance uncertainties."""

    # Radiance uncertainties
    I_sw_uncert_var = orbit_data["sw_unfiltered_radiance_error"] ** 2
    I_nir_uncert_var = orbit_data["nir_unfiltered_radiance_error"] ** 2

    # VIS variance (subtraction with floor at 0.0 to prevent negative variances / NaNs)
    # PLACEHOLDER: there is correlation that will reduce this.
    I_vis_uncert_var = np.maximum(I_sw_uncert_var + I_nir_uncert_var, 0.0)

    # Fetch ADM interpolation variance terms
    interp_error = interpolated_adm_error(
        science_data=science_data,
        orbit_data=orbit_data,
        sw_adm_data=sw_adm_data,
        vis_adm_data=vis_adm_data,
        algo_config=algo_config,
    )

    # Use orbit_data radiances as originally specified
    I_sw = orbit_data["sw_unfiltered_radiance"]
    I_nir = orbit_data["nir_unfiltered_radiance"]
    I_vis = I_sw - I_nir

    F_sw = science_data["sw_irradiance"]
    F_vis = science_data["vis_irradiance"]

    # Safe relative variance terms for orbit radiances
    I_sw_rel_var = np.where(I_sw > 0, I_sw_uncert_var / (I_sw**2), 0.0)
    I_vis_rel_var = np.where(I_vis > 0, I_vis_uncert_var / (I_vis**2), 0.0)

    # Relative variance terms for ADM interpolation
    I_sw_adm_rel_var = np.where(
        science_data["interp_I_SW"] > 0,
        (interp_error["interp_I_SW"] / science_data["interp_I_SW"]) ** 2,
        0.0,
    )
    F_sw_adm_rel_var = np.where(
        science_data["interp_F_SW"] > 0,
        (interp_error["interp_F_SW"] / science_data["interp_F_SW"]) ** 2,
        0.0,
    )

    I_vis_adm_rel_var = np.where(
        science_data["interp_I_VIS"] > 0,
        (interp_error["interp_I_VIS"] / science_data["interp_I_VIS"]) ** 2,
        0.0,
    )
    F_vis_adm_rel_var = np.where(
        science_data["interp_F_VIS"] > 0,
        (interp_error["interp_F_VIS"] / science_data["interp_F_VIS"]) ** 2,
        0.0,
    )

    # Combine variances: Var(F) = F^2 * [ (ADM_I_rel_var + ADM_F_rel_var) + I_rel_var ]
    F_sw_uncert_var = (F_sw**2) * (
        I_sw_adm_rel_var + F_sw_adm_rel_var + I_sw_rel_var
    )
    F_vis_uncert_var = (F_vis**2) * (
        I_vis_adm_rel_var + F_vis_adm_rel_var + I_vis_rel_var
    )

    # NIR variance (guarded against negative values)
    F_nir_uncert_var = np.maximum(F_sw_uncert_var - F_vis_uncert_var, 0.0)

    return {
        "sw_irradiance_uncertainty": np.sqrt(F_sw_uncert_var),
        "vis_irradiance_uncertainty": np.sqrt(F_vis_uncert_var),
        "nir_irradiance_uncertainty": np.sqrt(F_nir_uncert_var),
    }


def interpolated_adm_error(
    science_data: dict[str, np.ndarray],
    orbit_data: dict[str, np.ndarray],
    sw_adm_data: xr.Dataset | None = None,
    vis_adm_data: xr.Dataset | None = None,
    algo_config: dict | None = None,
    radiance_key: str = "Multi-day_mean_radiance_uncertainty",
    irradiance_key: str = "ADM_irradiance_uncertainty",
) -> dict[str, np.ndarray]:
    """Placeholder function for interpolation error calculation."""
    logger.warning(
        "Error in ADM interpolation is being randomly generated. PLACEHOLDER"
    )

    # Seed global legacy RNG to mirror original baseline random numbers
    np.random.seed(42)

    ref_array = science_data["interp_I_SW"]
    scale_factors = 0.3 * np.random.random(size=ref_array.shape)

    return {
        "interp_I_SW": science_data["interp_I_SW"] * scale_factors,
        "interp_I_VIS": science_data["interp_I_VIS"] * scale_factors,
        "interp_F_SW": science_data["interp_F_SW"] * scale_factors,
        "interp_F_VIS": science_data["interp_F_VIS"] * scale_factors,
    }



