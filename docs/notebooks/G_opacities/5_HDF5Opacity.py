# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: pic312
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Resampled HDF5 opacities
#
# PICASO accepts SQLite and version 2 HDF5 for resampled opacities.
# For conversion, each molecule needs a complete grid of pressure and temperature pairs.

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from picaso import justdoit as jdi
from picaso import opacity_factory as opa
from picaso.opacity_hdf5 import convert_sqlite_to_hdf5

# %% [markdown]
# ## Convert a SQLite database
#
# This example uses the small test database bundled with PICASO. For science
# runs, supply your full database and a persistent output path. Conversion
# leaves the source intact and replaces the destination on success.
#
# The default `log10_uint16` quantizes each table independently. Choose
# `log10_float32` to store the logarithms directly.

# %%
source = (Path(os.environ["picaso_refdata"]) / "base_cases" / "retrieval_example"
          / "testing_file_only_H2O_CO2_example_opacities.db")
example = TemporaryDirectory()
output = Path(example.name) / "opacities.h5"
convert_sqlite_to_hdf5(source, output, storage_format="log10_uint16")

# %% [markdown]
# ## Inspect the tables
#
# Inspection returns the nearest tabulated values. Molecular and
# single-absorber cross sections are in cm² per molecule. Binary coefficients
# such as H₂–He are in cm⁵. Multiply a binary coefficient by both number
# densities in cm⁻³ to obtain the absorption coefficient in cm⁻¹.

# %%
molecules, pairs = opa.molecular_avail(output)
processes, temperatures = opa.continuum_avail(output)
print(molecules, processes)
water = opa.get_molecular(output, ["H2O"], [800.0], [1.0])
binary = opa.get_continuum(output, ["H2He"], [800.0])
print(water["H2O"].keys(), binary["H2He"].keys())

# %% [markdown]
# ## Open the file for a spectrum
#
# Pass the `.h5` or `.hdf5` path explicitly. The default query method is
# `nearest`. With `linear`, PICASO interpolates log opacity in inverse
# temperature and, for molecules, log pressure. Queries beyond the grid
# use the closest boundary.

# %%
opacities = jdi.opannection(filename_db=str(output), query_method="linear")
try:
    print(opacities.nwno, "spectral points")
finally:
    opacities.close()
    example.cleanup()
