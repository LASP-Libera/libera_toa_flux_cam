#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug 10 10:03:49 2026

This is supposed to contain functions that handle quality control.

For now, we don't have guidance on how QC will be applied upstream, so
we will have a dummy function that takes the config and data and just returns
an empty quality_flag.

@author: markr
"""


import logging
import numpy as np

# Establish logger
logger = logging.getLogger(__name__)




QC_REGISTRY = {}


def qc_register(name: str):
    """Decorator to register QC functions by algorithm mode name."""

    def decorator(func):
        if name in QC_REGISTRY:
            # Prevent accidental silent overwrites during development/imports
            raise KeyError(
                f"QC function for mode '{name}' is already registered to {QC_REGISTRY[name].__name__}"
            )
        QC_REGISTRY[name] = func
        return func

    return decorator


def apply_qc(
    science_data: dict, orbit_data: dict, algo_config: dict
) -> np.ndarray:
    """
    Apply QC function for the relevant CAM or IMAGER mode.
    """
    
    mode = algo_config['mode']
    qc_func = QC_REGISTRY[mode]
    
    return qc_func(science_data, orbit_data, algo_config)
    


@qc_register('CAM')
def cam_qc(science_data: dict, orbit_data: dict, algo_config: dict) -> np.ndarray:
    """Placeholder CAM Quality Control (QC) function.

    Adds qc_extrap_mask_SW, qc_extrap_mask_VIS, and sunglint_flag into a uint32
    bitmask/flag array matching the shape of orbit_data fields.
    """
    logger.warning("A placeholder QC is being applied.")

    # Determine output array shape from one of the orbit_data arrays
    # (or science_data, assuming matched dimensions)
    sample_key = next(iter(orbit_data))
    data_shape = np.shape(orbit_data[sample_key])

    # Initialize uint32 flag array with zeros
    q_flags = np.zeros(data_shape, dtype=np.uint32)

    # Accumulate weighted flag terms
    # Note: 'qc_extrap_mask_VIS' is spelled correctly here matching typical dict structure
    q_flags += 1 * science_data["qc_extrap_mask_SW"].astype(np.uint32)
    q_flags += 2 * science_data["qc_extrap_mask_VIS"].astype(np.uint32)
    q_flags += 4 * science_data["sunglint_flag"].astype(np.uint32)
    q_flags += 8 * (science_data["sw_irradiance"] < 0).astype(np.uint32)
    q_flags += 16 * (science_data["vis_irradiance"] < 0).astype(np.uint32)
    q_flags += 32 * (science_data["nir_irradiance"] < 0).astype(np.uint32)
    
    return { "quality_flags" : q_flags }