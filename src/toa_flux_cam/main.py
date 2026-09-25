"""
Libera Data Processing Template

This template demonstrates the standard workflow for processing Libera science data.
It follows the 7-step process outlined in the Libera processing guidelines and serves
as a starting point for scientists to implement their specific algorithms.

Steps implemented:
1. Read and use the Input Manifest
2. Read and store input data from manifest files
3. Calculate science data variables (PLACEHOLDER - INSERT YOUR SCIENCE HERE)
4. Write NetCDF output file to output folder with proper metadata and filename
5. Create output manifest
6. Add data files to output manifest
7. Write output manifest to output folder

Authors: Mark T Richardson <markr@jpl.nasa.gov> Maria Z Hakuba <maria.z.hakuba@jpl.nasa.gov>
Date: 2026-01-27
Version: 0.1.0
"""

# Standard library imports
import argparse
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import yaml

import xarray as xr
from cloudpathlib import AnyPath, S3Path

# Libera utilities imports
from libera_utils import Manifest
from libera_utils.io.netcdf import write_libera_data_product
from libera_utils.logutil import configure_task_logging

import toa_flux_io as io
import toa_flux_science as science
import toa_flux_uncertainty as uncertainty
import toa_flux_qc as qc


# Since we're using modules, change the formatting of logger.info to
# report the time it's issued and the name of the logger being used.
logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    )

# Configure logging
logger = logging.getLogger(__name__)



def main():
    """Main entry point for the CLI application."""
    now = datetime.now(UTC)
    args = parse_cli_args()
    configure_task_logging(f"l2_toa_flux_cam_{now}")

    logger.debug(f"CLI args: {args}")
    # Extract the manifest file path from command line arguments
    if not args.manifest:
        raise ValueError("Manifest file path must be provided as a command line argument")
    manifest_path = AnyPath(args.manifest)

    output_manifest_path = algorithm(manifest_path)
    logger.info(f"Processing complete. Output manifest: {output_manifest_path}")


def parse_cli_args():
    """
    Parse command line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed command line arguments containing the manifest file path and options
    """
    parser = argparse.ArgumentParser(
        prog="libera-l2-example-algorithm",
        description="Libera science data processing template"
    )

    parser.add_argument(
        "manifest",
        type=str,
        help="Absolute path to the input manifest file"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose debug logging"
    )

    return parser.parse_args()


def algorithm(manifest_path: Path | S3Path) -> Path | S3Path:
    """
    Main processing algorithm implementing the 7-step Libera processing workflow.

    This function orchestrates the entire data processing pipeline from reading
    input manifests to writing output manifests with processed data products.

    Parameters
    ----------
    manifest_path : Path | S3Path
        Path to the input manifest file containing data file information

    Returns
    -------
    Path | S3Path
        Path to the written output manifest file

    Raises
    ------
    Exception
        If any file cannot be opened or processed
    """
    
    # Step 0: Load the algorithm config, e.g. is this CAM or IMAGER? This is
    # changed for each algorithm version, such that the CAM algorithm
    # is containerised with the CAM config inside, and the IMAGER
    # algorithm is containerised with the IMAGER config inside.
    # The same codebase is used for each algorithm, with relevant functions
    # called based only on this config.
    algorithm_config_path = ( 
        Path(__file__).parents[2] / "config" / "toa_flux_cam_algorithm_config.yml"
    )
    
    algo_config = io.load_algorithm_config(algorithm_config_path)
    logger.info(f"Loaded algorithm config for mode: {algo_config['mode']}")
    
    # Step 1: Read and use the Input Manifest
    logger.info("Step 1: Reading the input manifest file")
    input_manifest = Manifest.from_file(manifest_path)
    logger.info(f"Loaded manifest with {len(input_manifest.files)} files")
    
    # convert input_manifest to a dict that separates filenames.
    # TODO: Need to use the algo_config flag to map keys based on whether
    # it is CAM or IMAGER.
    manifest_files = io.create_manifest_dict(input_manifest)
    
    # the SW ADM is hardcoded into the data dir.
    
    # Step 2: Read all input data from files listed in Manifest, plus the
    # SW ADMs stored inside the ../../data dir.
    logger.info("Step 2: Reading all input data from manifest files")
    orbit_data, sw_adm_data, vis_adm_data = io.read_all_input_data(
        manifest_files, algo_config
    )

    # Step 3: Calculate science data variables
    logger.info("Step 3: Calculating science data variables")
    processed_data = calculate_science_data(
        orbit_data=orbit_data, 
        sw_adm_data=sw_adm_data, 
        vis_adm_data=vis_adm_data, 
        algo_config=algo_config,
        return_available=False, # ensure that props are mapped to definition
    )

    # Set the output location to write to in the output dropbox
    dropbox_path = os.getenv("PROCESSING_PATH")
    if not dropbox_path:
        raise ValueError("PROCESSING_PATH environment variable is not set")

    # Steps 4: Store data with metadata and write to output folder
    logger.info("Step 4: Creating and writing data product")
    output_data_file_path = create_and_write_data_product(
        processed_data=processed_data,
        output_path=dropbox_path
    )

    # Step 6: Create output manifest
    logger.info("Step 5: Creating output manifest")
    output_manifest = Manifest.output_manifest_from_input_manifest(input_manifest)

    # Step 7: Add data files to output manifest
    logger.info("Step 6: Adding data files to output manifest")
    output_manifest.add_files(output_data_file_path.path)

    # Step 8: Write output manifest to output dropbox folder
    logger.info("Step 7: Writing the output manifest")
    output_manifest_filepath = output_manifest.write(dropbox_path)
    logger.info(f"Output manifest written to: {output_manifest_filepath}")

    return output_manifest_filepath



def calculate_science_data(
        orbit_data: dict,
        sw_adm_data: xr.Dataset,
        vis_adm_data: xr.Dataset,
        algo_config: dict,
        return_available: bool = False
) -> dict:
    """
    Step 3: Calculate your specific science data variables.

    *** THIS IS WHERE YOUR SCIENCE ALGORITHM GOES ***

    This function validates that all input files can be opened and creates
    constant arrays for output variables with a fixed size of 123 samples.

    Parameters
    ----------
    all_input_data : dict[str, xr.Dataset]
        Dictionary of all loaded input datasets keyed by filename
    return_available : bool [default False]
        If False, return the properties captured by the product description
        yml. If True, return a dict of all variables including intermediate 
        ones.

    Returns
    -------
    dict
        Dictionary containing processed science variables with sequential constants
        Keys should match the variable names in your product definition YAML

    Notes
    -----
    This function:
    - Validates that all input files were successfully opened
    - Creates constant arrays of size 123 for all output variables
    - Uses sequential values across all variables (Option B)
    """
    
    logger.info("Step 3: Calculating science data variables")
    
    # Calculate the interpolated radiances etc first.
    science_data = science.apply_adm(
        orbit_data, sw_adm_data, vis_adm_data, algo_config
    )
    
    # QC
    qc_data = qc.apply_qc(science_data, orbit_data, algo_config)

    # uncertainties
    uncert_data = uncertainty.irradiance_uncertainty(
        science_data=science_data, 
        orbit_data=orbit_data,
        sw_adm_data=sw_adm_data,
        vis_adm_data=vis_adm_data,
        algo_config=algo_config,
    )
    
    # combine to get all the available data, warn 
    if duplicates := (science_data.keys() & qc_data.keys() & uncert_data.keys() & orbit_data.keys()):
        logger.warning(f"Duplicate keys detected in outputs: {duplicates}, will result in overwriting")
    
    available_data = {
        **science_data, **qc_data, **uncert_data, **orbit_data
    }
    
    
    logger.info("Science calculations completed")
    
    if return_available:
        logger.info(f"Created variables: {list(available_data.keys())}")
        return available_data
    
    # if we haven't noped out, then build a processed_data containing only
    # the variables that will be saved to the output product file.
    processed_data = {}
    
    # The product config defines the output variables of the product files
    script_dir = Path(__file__).parents[2]
    product_config_file = script_dir / "config" / "toa_flux_cam_definition.yml"
    
    print(product_config_file)
    if not product_config_file.exists():
        raise FileNotFoundError(
            f"Product definition file not found: {product_config_file}\n"
            "Please ensure l2_ssw_toa_osse_definition.yml is in the data folder."
        )
    
    # 1. Load the product definition YAML
    with open(product_config_file, "r") as f:
        schema = yaml.safe_load(f)
    
    #  Automatically identify all required keys
    target_keys = ( 
        set(schema.get("variables", {}).keys()) 
        | set(schema.get("coordinates", {}).keys())
    )
    
    missing_vars = []
    
    for key in target_keys:
        if key in available_data:
            processed_data[key] = available_data[key]
        else:
            missing_vars.append(key)
    
    if missing_vars:
        logger.warning(f"Variables declared in schema but missing from pipeline execution: {missing_vars}")
    
    logger.info(f"Created variables: {list(processed_data.keys())}")

    return processed_data


def create_and_write_data_product(
        processed_data: dict,
        output_path: str | Path | S3Path
) -> AnyPath:
    """
    Steps 4: Store science data with metadata and write to output folder.

    This function creates a properly formatted NetCDF data product using libera_utils,
    which handles metadata management and file formatting according to Libera standards.

    Parameters
    ----------
    processed_data : dict
        Dictionary of processed science variables from calculate_science_data()
    output_path : str | Path | S3Path
        The location to write the output file

    Returns
    -------
    AnyPath
        Path to the written data product file

    Notes
    -----
    This function:
    - Loads the product definition from the data folder
    - Creates a DataProductConfig object with proper metadata
    - Adds the processed science data to each variable
    - Writes the data product with proper Libera naming conventions
    """
    logger.info("Steps 4: Creating and writing data product")

    # Get the product definition file path from the data folder
    # The product config defines the output variables of the product files
    script_dir = Path(__file__).parents[2]
    product_config_file = script_dir / "config" / "toa_flux_cam_definition.yml"
    
    print(product_config_file)
    if not product_config_file.exists():
        raise FileNotFoundError(
            f"Product definition file not found: {product_config_file}\n"
            "Please ensure l2_ssw_toa_osse_definition.yml is in the data folder."
        )
    
    # Step 5: Write the data product file
    logger.info("Step 5: Writing data product to environment specified file")
    logger.info(f"Saving to {output_path}")
    
    # 1. Load the product definition YAML
    with open(product_config_file, "r") as f:
        schema = yaml.safe_load(f)
    
    # 2. Collect all valid variable and coordinate names
    defined_vars = set(schema.get("variables", {}).keys()) | set(schema.get("coordinates", {}).keys())
    
    if len(defined_vars) > len(processed_data):
        logger.info("In output, processed data contained vars that were not defined in yaml")
        # 3. Filter processed_data to include ONLY keys present in the YAML schema
        data_to_write = {k: v for k, v in processed_data.items() if k in defined_vars}
    else:
        data_to_write = processed_data
    
    print(list(data_to_write))
    
    # TODO[LIBSDC-689]: Ensure write_libera_data_product uses the default variable encoding if none specified
    output_file_path = write_libera_data_product(
        data_product_definition=product_config_file,
        data=data_to_write,
        output_path=output_path,
        time_variable="RADIOMETER_TIME",
        strict=False, 
    )

    logger.info(f"Data product written to: {output_file_path}")

    return output_file_path



if __name__ == "__main__":
    main()