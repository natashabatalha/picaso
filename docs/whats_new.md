# What's new

PICASO v5 is the biggest release yet: a browser app, TOML-driven runs, a retrieval framework, 3D transmission and much more. Upgrading from v4? Read the {doc}`migration guide <migration_v5>` first, since some defaults and results have changed. Every release is listed in the {doc}`changelog`.

## Highlights of v5

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {fas}`window-maximize` picaso-app
Set up retrievals, make spectra, run climate models, browse opacities and Sonora grids, and analyze retrievals, all in your browser.
:::

:::{grid-item-card} {fas}`file-code` TOML-driven runs
:link: notebooks/J_driver&retrievals/1_Driver_Tutorial
:link-type: doc

Describe a run in one TOML file and let the driver do the rest.
:::

:::{grid-item-card} {fas}`chart-area` Retrieval framework
:link: notebooks/J_driver&retrievals/4_Retrieval_Setup
:link-type: doc

Bayesian retrievals, including the Nautilus sampler.
:::

:::{grid-item-card} {fas}`earth-americas` 3D transmission
:link: notebooks/E_3dmodeling/9_3DTransmissionBenchmark
:link-type: doc

3D transmission spectroscopy, validated against TRIDENT.
:::

:::{grid-item-card} {fas}`circle-half-stroke` TLSE for transit spectroscopy
Transit spectra with TLSE, which also works within the retrieval tools.
:::

:::{grid-item-card} {fas}`cloud` Static clouds in climate
:link: notebooks/D_climate/11_StaticClouds
:link-type: doc

Hold a cloud fixed while the climate model converges.
:::

:::{grid-item-card} {fas}`scale-balanced` Energy budgets and radiative forcing
:link: notebooks/I_usefultools/Level_Fluxes
:link-type: doc

New `energy_budget` and `flux_analyzer` functions show heating and cooling, for example from leaving a molecule out of a climate run (see also {doc}`notebooks/D_climate/10_Exoplanet_ExcludeMol`).
:::

:::{grid-item-card} {fas}`sun` Bond albedo
:link: notebooks/A_basics/9_BondAlbedo
:link-type: doc

A Bond albedo function from Nagpal et al. (2026).
:::

:::{grid-item-card} {fas}`layer-group` One function for all Sonora grids
:link: notebooks/A_basics/8_SonoraModels
:link-type: doc

A single `sonora` function reads every Sonora grid, and a tutorial reproduces four major Sonora runs (adding Diamondback, Elf Owl and Flame Skimmer).
:::

:::{grid-item-card} {fas}`quote-right` Automatic citations
:link: notebooks/References
:link-type: doc

An `@cite` decorator tracks the functions you run and writes their citations into the output xarray.
:::

:::{grid-item-card} {fas}`download` Easy data downloads
:link: notebooks/Quickstart
:link-type: doc

`picaso-data` fetches the reference data and opacities in one command, and setting environment variables is now optional.
:::

:::{grid-item-card} {fas}`graduation-cap` Radiative Transfer 101
Models and tutorials that teach the radiative transfer behind PICASO.
:::

:::{grid-item-card} {fas}`vial-circle-check` Unit and integration tests
Tests that check PICASO's code and results.
:::

:::{grid-item-card} {fas}`book-open` Modern docs
A new look, with tutorials that run as part of the docs build.
:::

::::

## Minor but useful changes

- **Faster thermal emission:** big speed-ups to `get_thermal_1d`, which now skips per-level calculations when they aren't needed.
- **Faster opacities:** `compute_opacity` is sped up with numba.
- **Energy balance tools:** better tutorials, functions to compute radiative heating and cooling (useful for checking how far a retrieved profile is from radiative–convective equilibrium), and a fix to how level fluxes were returned for reflected light.
- **Spherical harmonics in level fluxes:** SH is now part of the level-flux calculation and benchmarked against Toon. It isn't plugged into climate yet, but that is now an easy addition for anyone who wants to try it.

## Changes to results

v5 changes some results relative to v4: PHOENIX is the default stellar grid, and the gravity, Boltzmann constant and CIA units have been fixed. Because this is a major version, other fixes that change results are in v5 too. Each one is listed in the {doc}`migration guide <migration_v5>`.
