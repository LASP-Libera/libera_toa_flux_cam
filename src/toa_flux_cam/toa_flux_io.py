#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 13:44:38 2026

@author: markr
"""

import logging
import yaml

import numpy as np
import xarray as xr
from cloudpathlib import AnyPath, S3Path
from pathlib import Path

# Libera utilities imports
from libera_utils import Manifest
from libera_utils import smart_open

# configure logging
logger = logging.getLogger(__name__)


# ERBE types:
# Scene Type Bin                      Scene                   Cloud Fraction Range
#        1              Clear Ocean                                0.00 - 0.05
#        2              Clear Land                                 0.00 - 0.05
#        3              Clear Snow                                 0.00 - 0.05
#        4              Clear Desert                               0.00 - 0.05
#        5              Clear Land-Ocean Mix (Coastal)             0.00 - 0.05
#        6              Partly Cloudy Over Ocean                   0.05 - 0.50
#        7              Partly Cloudy Over Land or Desert          0.05 - 0.50 
#        8              Partly Cloudy Over Land-Ocean Mix          0.05 - 0.50
#        9              Mostly Cloudy Over Ocean                   0.50 - 0.95
#       10              Mostly Cloudy Over Land or Desert          0.50 - 0.95
#       11              Mostly Cloudy Over Land-Ocean Mix          0.50 - 0.95
#       12              Overcast                                   0.95 - 1.00


surface_index = {
    "CAM": xr.DataArray(
        np.array(
            [
                2,  # 1: Land - Evergreen Needleleaf Forests
                2,  # 2: Land - Evergreen Broadleaf Forests
                2,  # 3: Land - Deciduous Needleleaf Forests
                2,  # 4: Land - Deciduous Broadleaf Forests
                2,  # 5: Land - Mixed Forests
                2,  # 6: Land - Closed Shrublands
                4,  # 7: Desert - Open Shrublands
                2,  # 8: Land - Woody Savannas
                2,  # 9: Land - Savannas
                2,  # 10: Land - Grasslands
                2,  # 11: Land - Permanent Wetlands
                2,  # 12: Land - Croplands
                2,  # 13: Land - Urban and Built-up Lands
                2,  # 14: Land - Cropland/Natural Vegetation Mosaics
                3,  # 15: Snow - Permanent Snow and Ice
                4,  # 16: Desert - Barren
                1,  # 17: Ocean - Water Bodies
                2,  # 18: Land - Unclassified / Wooded Tundra (IGBP 18)
                3,  # 19: Snow - Mixed Tundra / Snow (IGBP 19)
                3,  # 20: Snow - Barren Tundra / Ice (IGBP 20)
            ],
            dtype=np.int8,
        ),
        dims=["igbp_code"],
        coords={"igbp_code": np.arange(1, 21)},
        name="adm_surface_type",
    ),
}



def create_manifest_dict(input_manifest):
    """
    Parses an input_manifest object into a dictionary keyed by the target 
    descriptor segment extracted from each filename.
    
    Parameters
    ----------
    input_manifest : object
        Manifest object containing a list of file objects in `.files`.
        
    Returns
    -------
    dict
        Dictionary mapping file descriptor keys (e.g. 'FMATCH-CAM') to 
        their corresponding file objects.
    """
    
    manifest_dict = {}
    for file_obj in input_manifest.files:
        if 'ADM' in file_obj.filename:
            key = file_obj.filename.split('/')[-1].split('_')[0]
        else:
            key = file_obj.filename.split('_')[-5]
        
        manifest_dict[key] = file_obj
    
    return manifest_dict




def read_all_input_data(
    manifest_files: Manifest, algo_config: dict
) -> dict[str, xr.Dataset]:
    """
    Step 2: Read and store ALL input data from manifest files.

    This function opens and validates all input NetCDF files from the manifest
    and stores them in a dictionary keyed by filename.

    Parameters
    ----------
    input_manifest : Manifest
        The input manifest containing file information

    Returns
    -------
    dict[str, xr.Dataset]
        Dictionary with filenames as keys and loaded datasets as values

    Raises
    ------
    Exception
        If any file cannot be opened or is invalid
    """
    
    
    logger.info("Step 1 read_all_input_data: Reading orbit files")
    orbit_data = read_orbit_input_data(
        manifest_files=manifest_files, 
        algo_config=algo_config
    )
    
    logger.info("Step 2 read_all_input_data: Reading ADMs")
    sw_adm_data, vis_adm_data = load_adm(
        manifest_files=manifest_files, 
        algo_config=algo_config
    )
    
    logger.info("Successfully loaded")
    
    return orbit_data, sw_adm_data, vis_adm_data




def load_adm(manifest_files: dict, algo_config: dict) -> xr.Dataset:
    """
    Load Angular Distribution Model (ADM) lookup tables from NetCDF.

    Parameters
    ----------
    manifest_files : dict
        Dictionary mapping file keys (e.g. 'ADM') to ManifestFileRecord objects
        or file path strings.
    use_dummy : bool, default=True
        Interim toggle to patch legacy ADM structures into the expected schema 
        (adds required intensity 'I' and flux 'F' variables).

    Returns
    -------
    sw_adm, vis_adm : tuple[xr.Dataset]
        Loaded ADM dataset ready for interpolation logic in `interp.py`.
    """
    
    # the SW ADM is fixed and stored in data, it is identified in algo_config
    mode = algo_config['mode']
    sw_adm_path = Path(__file__).parents[2] / 'data' / algo_config[f'SW-ADM-{mode}']
    
    with smart_open(sw_adm_path) as file_handle:
        # Load the NetCDF dataset
        sw_adm = xr.open_dataset(file_handle).load()
    
    for adm_k_case in [ 'VIS-ADM', 'VIS' ]:
        if adm_k_case in manifest_files:
            adm_k = adm_k_case
            continue
    
    # this will fail if adm_k is not one of the above.
    with smart_open(manifest_files[adm_k].filename) as file_handle:
        # Load the NetCDF dataset
        vis_adm = xr.open_dataset(file_handle).load()

    
    if algo_config['use_dummy_adm_interpolation']:
        logger.warning(
            "WARNING: USING DUMMY FUNCTION FOR ADM"
          + "Must replace this once we have values from Jake with I and F"
        )
        sw_adm = add_dummy_adm_data_variables(sw_adm)
        vis_adm = add_dummy_adm_data_variables(vis_adm)
    
    # we need to check for scaling factors
    logger.warning("WARNING: assuming 100km reference height for ADM irradiance")
    
    # irradiance defined at 100 km height in the ADMs. I need to scale down
    # to surfacae, scale factor will be >1 because we're at a lower
    # height with a smaller total m^2
    irradiance_h_scale_factor = (6371 + 100)**2 / 6371**2
    
    for k in ['ADM_irradiance', 'ADM_irradiance_uncertainty' ]:
        sw_adm[k] = sw_adm[k] * irradiance_h_scale_factor
        vis_adm[k] = vis_adm[k] * irradiance_h_scale_factor
    
    return sw_adm, vis_adm



def add_dummy_adm_data_variables(ds: xr.Dataset) -> xr.Dataset:
    """Adds dummy DataArrays (derived from Anisotropic_factors) to a copy

    of the input xarray Dataset to generate matching dimensions/coords
    for downstream interpolation.

    Radiance variables retain all dimensions. Irradiance variables drop
    viewing geometry dimensions (VZA_bin, RAA_bin).
    """
    
    # add an interpolation correciton factor that is zero for now
    # in Loeb et al. (2003) https://doi.org/10.1175/1520-0450(2003)042<0240:ADMFTO>2.0.CO;2
    # this is teh part in <> brackets in the denominator on the right-hand
    # side of Eq. (17)
    ds["Interpolation_radiance_ratio_factor"] = xr.ones_like(ds["Multi-day_mean_radiance"])
    # This delta_F_factor is defined in Eq. (15) of Loeb et al. (2003) 
    ds["Interpolation_delta_F_factor"] = xr.zeros_like(ds["ADM_irradiance"])
    
    return ds




def load_algorithm_config(config_path: Path | S3Path) -> dict:
    """
    Load and parse the YAML algorithm configuration file from local disk or S3.
    The algorithm config assigns the algorithm type (e.g. camera or imager or
    some test version),

    Parameters
    ----------
    config_path : Path | S3Path
        Path to the algorithm configuration file (e.g., algorithm_config.yml)

    Returns
    -------
    dict
        Dictionary containing algorithm configuration parameters and processing mode.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist at the specified path.
    yaml.YAMLError
        If the YAML configuration file is malformed.
    """
    logger.info(f"Loading algorithm configuration from: {config_path}")

    # Verify path existence for local paths (S3Path handles non-existence on open)
    if isinstance(config_path, Path) and not config_path.exists():
        raise FileNotFoundError(
            f"Algorithm configuration file not found at: {config_path}"
        )

    # Smart file reading that handles both local Path and S3Path seamlessly
    try:
        with config_path.open(mode="r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)

        if not isinstance(config_data, dict):
            raise ValueError(
                f"Algorithm config at {config_path} is empty or not formatted as a key-value dictionary."
            )

        logger.info(
            f"Successfully loaded algorithm config (Mode: {config_data.get('mode', 'UNSPECIFIED')})"
        )
        return config_data

    except yaml.YAMLError as e:
        logger.error(f"Failed to parse algorithm YAML config: {e}")
        raise



def read_orbit_input_data(manifest_files, algo_config: dict) -> dict:
    """
    Load, validate, and standardize orbit-specific observation data from raw input files.

    This function coordinates the IO boundary for time-series observation data:
    1. Loads required variables from raw NetCDF files into memory.
    2. Performs strict coordinate integrity checks (e.g., spatial/temporal alignment).
    3. Executes soft variable comparison checks and logs warnings for discrepancies.
    4. Extracts and maps raw variables into a standard internal dictionary structure.

    Parameters
    ----------
    manifest_files : dict
        Dictionary mapping input file keys (e.g., 'FMATCH-CAM', 'UNF-RAD-CAM') to 
        manifest file record objects (containing a `.filename` attribute) or path strings.
    algo_config : dict
        The parsed algorithm configuration dictionary loaded from `algorithm_config.yml`,
        containing processing mode details, variable mappings, and verification rules.

    Returns
    -------
    dict
        Dictionary of standardized internal science and QC arrays ready for downstream 
        algorithm processing (e.g., mapped keys like 'latitude', 'cloud_fraction').

    Raises
    ------
    ValueError
        If a strict coordinate alignment check fails across the input datasets.
    KeyError
        If an expected file key or variable is missing from the input manifest or files.
    """
    
    mode = algo_config["mode"]
    mode_cfg = algo_config["sources"][mode]
    
    # 1. Open raw NetCDF datasets into a temporary dictionary
    raw_datasets = load_raw_netcdfs(manifest_files, algo_config)

    # 2. Strict Check: Crash early if physical coordinates don't align
    verify_coordinate_alignment(raw_datasets, mode_cfg["checks"]["strict_coordinate_sync"])

    # 3. Soft Check: Log warnings for disagreements if required by algo_config,
    #    e.g. checking that cloud fraction is appropriately similar across
    #    upstream products when they're supposed to match.
    check_soft_discrepancies(raw_datasets, mode_cfg["checks"]["soft_variable_comparison"])

    # 4. Extract and return standard internal variables using required_variables
    orbit_data = extract_standard_variables(raw_datasets, algo_config)
    
    # 5. Add the appropriate indexing for the ADM surface_type 
    # Standardize surface type upfront
    igbp_raw = orbit_data["igbp_surface_type"]  # Values 1-20
    
    # Map IGBP (1-20) -> ADM surface type using mode mapping
    # (surface_index[mode] values are already offset as needed)
    orbit_data["adm_surface_type"] = surface_index[mode].values[igbp_raw - 1]
    
    return orbit_data



def extract_standard_variables(
    raw_datasets: dict[str, xr.Dataset], 
    algo_config: dict
) -> dict:
    """
    Extracts ONLY the requested variables from raw_datasets and maps them to standard internal names.
    """
    # 0: get the required vars from the algo config
    required_vars_cfg = get_required_variables(algo_config)
    
    standard_data = {}

    for std_name, (file_key, raw_var_name) in required_vars_cfg.items():
        if file_key not in raw_datasets:
            raise KeyError(f"File key '{file_key}' missing from loaded raw datasets.")
        
        target_ds = raw_datasets[file_key]
        
        if raw_var_name not in target_ds:
            raise KeyError(
                f"Variable '{raw_var_name}' not found in file key '{file_key}'. "
                f"Available variables: {list(target_ds.data_vars)}"
            )

        # Pull NumPy/DataArray into the clean internal dictionary
        standard_data[std_name] = target_ds[raw_var_name].values

    return standard_data




def load_raw_netcdfs(
    manifest_files: dict, algo_config: dict
) -> dict[str, xr.Dataset]:
    """
    Opens raw NetCDF files listed in manifest_files in a single I/O pass,
    loading only the variables needed for calculation and verification checks.

    Parameters
    ----------
    manifest_files : dict
        Dictionary mapping file keys (e.g. 'FMATCH-CAM', 'UNF-RAD-CAM') to
        ManifestFileRecord objects (or string paths).
    algo_config : dict
        Parsed algorithm configuration.

    Returns
    -------
    dict[str, xr.Dataset]
        Dictionary mapping file_key to loaded xarray Datasets containing only 
        the needed variables.
    """
    mode = algo_config["mode"]
    mode_cfg = algo_config["sources"][mode]
    required_vars_cfg = mode_cfg["required_variables"]

    # 1. Collect all distinct variables needed per file_key across all workflow steps
    vars_by_file: dict[str, set[str]] = {}

    # A. Gather variables required for standard internal array extraction
    for std_name, (file_key, raw_var_name) in required_vars_cfg.items():
        vars_by_file.setdefault(file_key, set()).add(raw_var_name)

    # B. Gather variables required for strict coordinate synchronization checks
    sync_cfg = mode_cfg.get("checks", {}).get("strict_coordinate_sync", {})
    check_vars = sync_cfg.get("variables", [])
    for file_key in sync_cfg.get("files_to_compare", []):
        vars_by_file.setdefault(file_key, set()).update(check_vars)

    # C. Gather variables required for soft comparison checks
    soft_cfg = mode_cfg.get("checks", {}).get("soft_variable_comparison", {})
    for _var_label, rules in soft_cfg.items():
        for role in ("primary", "comparison"):
            file_key, var_name = rules[role]
            vars_by_file.setdefault(file_key, set()).add(var_name)

    # 2. Open each file ONCE, slice only the requested variables, and load into RAM
    datasets: dict[str, xr.Dataset] = {}

    for file_key, needed_vars in vars_by_file.items():
        # Validate manifest key existence
        if file_key not in manifest_files:
            msg = (
                f"File key '{file_key}' specified in algorithm config was not "
                f"found in input manifest dictionary."
            )
            logger.error(msg)
            raise KeyError(msg)

        record = manifest_files[file_key]
        file_path = getattr(record, "filename", record)

        try:
            with xr.open_dataset(file_path, engine="netcdf4") as ds:
                # Validate variable existence within dataset
                missing_vars = needed_vars - set(ds.data_vars) - set(ds.coords)
                if missing_vars:
                    msg = (
                        f"File key '{file_key}' ({file_path}) is missing expected "
                        f"variables: {missing_vars}"
                    )
                    logger.error(msg)
                    raise KeyError(msg)
                
                # Load only the required variables in a single pass
                datasets[file_key] = ds[list(needed_vars)].load()

        except Exception:
            # logger.exception automatically appends the active traceback to the log file
            logger.exception(
                f"Failed to load dataset for file key '{file_key}' at path '{file_path}'"
            )
            raise

    return datasets



def verify_coordinate_alignment(datasets: dict, sync_config: dict):
    """
    Checks that coordinates (lat, lon, time) match across all orbit files.
    Raises ValueError if they diverge beyond tolerance.
    """
    vars_to_check = sync_config["variables"]
    files_to_check = sync_config["files_to_compare"]
    tol = float(sync_config.get("tolerance", 1e-5)) # yaml sometimes reads as string, ensure it is float

    base_file = files_to_check[0]
    
    for var in vars_to_check:
        base_arr = datasets[base_file][var].values

        for comp_file in files_to_check[1:]:
            comp_arr = datasets[comp_file][var].values

            # Check for shape or value mismatch
            if not np.allclose(base_arr, comp_arr, atol=tol, equal_nan=True):
                raise ValueError(
                    f"CRITICAL DISCREPANCY: Coordinate '{var}' in '{comp_file}' "
                    f"does not match '{base_file}' within tolerance ({tol}). "
                    f"Aborting execution to prevent spatial misalignment."
                )


def check_soft_discrepancies(datasets: dict, soft_config: dict):
    """
    Compares secondary variables across files.
    Logs warnings if they disagree, but continues processing with the primary choice.
    """
    for var_name, rules in soft_config.items():
        prim_file, prim_var = rules["primary"]
        comp_file, comp_var = rules["comparison"]
        max_diff = rules.get("max_allowed_diff", 0.01)

        prim_vals = datasets[prim_file][prim_var].values
        comp_vals = datasets[comp_file][comp_var].values

        diff = np.abs(prim_vals - comp_vals)
        max_observed_diff = np.nanmax(diff)

        if max_observed_diff > max_diff:
            logger.warning(
                f"DISCREPANCY DETECTED: '{prim_var}' in {prim_file} and "
                f"'{comp_var}' in {comp_file} differ by up to {max_observed_diff:.4f} "
                f"(Threshold: {max_diff}). Proceeding with primary source ({prim_file})."
            )




def get_required_variables(algo_config: dict) -> dict:
    mode = algo_config.get("mode")
    if not mode:
        raise KeyError("Algorithm config missing 'mode' key.")
        
    try:
        return algo_config["sources"][mode]["required_variables"]
    except KeyError as e:
        raise KeyError(
            f"Failed to find required_variables for mode '{mode}' in algorithm config."
        ) from e


