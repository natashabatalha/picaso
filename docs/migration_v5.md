# Upgrading from v4 to v5

This page lists the changes in PICASO v5 that can change results or break code written for v4, and what to do about each one. Most v4 code runs unchanged.

Changes that can shift computed spectra or climate profiles:

- The default stellar grid is now PHOENIX
- Thermal emission is reported at the top of the atmosphere
- Collision-induced absorption uses the gravity of each layer
- One Stefan–Boltzmann constant everywhere
- Level fluxes from `spectrum()` match the climate energy budget
- Grid chemistry mixing ratios sum to 1

The other sections are about code that may need updating.

## Python 3.11 or newer is required

v4 declared support for Python 3.7 and later. v5 requires Python 3.11, because its dependencies (`virga-exo` 2.0.2 and current `astropy`) need it.

**What to do:** create an environment with Python 3.11 or newer (3.12 is recommended), for example `conda create -n picaso python=3.12`.

## The default stellar grid is now PHOENIX

In v4, `inputs.star(opa, temp, metal, logg)` used the Castelli & Kurucz (2004) `ck04models` grid unless you passed `database`. In v5 the default is `phoenix`, which is also what `picaso-data setup --bundle default-planet` downloads. The same default now applies to `load_planet` (`stellar_db`), to the driver when the TOML file does not set `star.grid.database`, and to `reference/input_tomls/driver.toml`.

**What changes:** spectra that use a stellar grid are computed with a PHOENIX spectrum, so reflected light and contrast (`fpfs_*`) spectra differ slightly from v4 results. Spectra of brown dwarfs, and of stars given with `star(filename=...)`, are unchanged.

**What to do:**

- To reproduce v4 results, pass the old grid explicitly: `star(opa, temp, metal, logg, database='ck04models')`.
- If you only downloaded `ck04models`, calls without `database` now raise a `FileNotFoundError` that lists the grids you have. Either pass `database='ck04models'`, or download PHOENIX (2.3 GB) with `picaso-data setup --bundle default-planet` or `picaso.data.get_data('stellar_grids', 'phoenix')`.

## Importing PICASO without reference data warns instead of failing

In v4, `import picaso.justdoit` raised an exception if `picaso_refdata` did not point to the reference data. In v5 the import succeeds with a warning that explains how to get the data, so that `picaso.data` can download it in the same session. The error now comes from `opannection()` and `inputs()`, as a `FileNotFoundError` with the same instructions.

PICASO also finds the data without environment variables: it looks at `picaso_refdata` and `PYSYN_CDBS` first, then the config file written by `picaso-data setup`, then the default PICASO data folder. Run `picaso-data where` to see what it found.

**What to do:** nothing, unless your code relied on the import failing (for example, a `try: import picaso.justdoit` check for whether the data is installed). Check with `picaso.data.check_environ(return_messages=True)` or `picaso-data check` instead.

## `get_data` no longer asks questions outside a notebook or terminal

In v4, `picaso.data.get_data()` asked for any argument you left out, using `input()`. In a script, a batch job or a pipeline nobody can answer, so it waited forever. In v5 it only asks in a notebook or an interactive terminal. Anywhere else:

- `category_download` and `target_download` are required, and a `ValueError` lists the options if one is missing;
- the data goes to its usual destination unless you pass `final_destination_dir`;
- an unknown category or target raises a `ValueError` that lists the options, in every mode.

**What to do:** in scripts, pass both names, for example `get_data('stellar_grids', 'phoenix')`, or use `picaso.data.setup(bundle=...)` for everything needed to compute spectra. `picaso-data list` shows every category and target.

## Thermal emission is reported at the top of the atmosphere

In v4, the Toon thermal solver (`get_thermal_1d`, `get_thermal_3d`) returned the upward flux at the midpoint of the top layer instead of at the top of the atmosphere. Light leaving the middle of the top layer has not yet crossed its upper half, so wherever the top layer has some optical depth the emission came out too bright, most toward the limb. In v5 the solver reports the top level (issue #443).

**What changes:** thermal spectra (`thermal`, `fpfs_thermal`, brightness temperatures) get slightly darker only where the top layer is not optically thin, which in practice means the cores of the strongest lines. For a brown dwarf on the full opacity database the bolometric flux changes by about 0.001% and the largest change in any wavelength bin is about 5%; most bins do not change. Converged climate profiles are not affected, because climate uses the level fluxes, which have not changed.

**What to do:** nothing. If you compare against v4 spectra, expect small differences in strong line cores. To limit how much the top layer matters in either version, put the top of your pressure grid where the atmosphere is optically thin.

## Collision-induced absorption uses the gravity of each layer

Collision-induced absorption (CIA, e.g. H2-H2 and H2-He) is tabulated per amagat², so PICASO converts it to an optical depth using the gas column in each layer, which depends on gravity. In v4 that conversion always used the single planet gravity (`atm.planet.gravity`), even when you gave a mass and radius and every other part of the calculation (column densities and altitudes) used GM/r² gravity that falls off with height. In v5 the CIA conversion uses the same layer gravity as everything else (issue #362). The conversion is also now done in cgs units throughout. That part changes no numbers: it only removes ad hoc factors.

**What changes:** only models with gravity set from mass and radius, for example `gravity(mass=..., radius=...)`. Gravity in a layer at height z above the reference radius R is lower by (R/(R+z))², so the CIA optical depth of that layer goes up by ((R+z)/R)². This matters most for puffy, low-gravity planets, in the upper atmosphere, and in the H2-H2 and H2-He windows of transmission and thermal spectra. Models set with a constant `gravity(gravity=...)` are unchanged. The 3D solvers also now use the gravity of each column.

**What to do:** nothing. If you compare v4 and v5 spectra of extended atmospheres, expect slightly stronger CIA features.

## One Stefan–Boltzmann constant everywhere

v4 used three values of the Stefan–Boltzmann constant: `5.6687e-5` (the internal heat flux for a given `T_int`, the energy-injection tidal flux, and the self-consistent Kzz), `5.67e-5` (the `effective_temperature` returned by thermal spectra) and astropy's value elsewhere. v5 uses the CODATA 2018 value, `fluxes.SIGMA_SB = 5.670374419e-5` erg cm⁻² s⁻¹ K⁻⁴, everywhere.

**What changes:** the internal flux for a given `T_int` is 0.03% higher, and the `effective_temperature` of a thermal spectrum is about 0.002% lower. Both are far below any real uncertainty, but converged climate profiles do not match v4 bit for bit.

**What to do:** nothing.

## Level fluxes from `spectrum()` match the climate energy budget

In v4, asking `spectrum()` for level fluxes (`approx(get_lvl_flux=True)`) also switched the thermal calculation to a bin-integrated blackbody with zero-width bins. That changed the thermal spectrum itself by a factor of about 10⁸, and the level fluxes could not be compared with the energy budget of `climate()`. Reflected-light level fluxes had two more problems: with correlated-k opacities (`ck` and `resortrebin`) only the last Gauss point was kept, which is about 1% of the flux, and the top-of-atmosphere flux came out as 2π/3·F0PI because of the disk averaging.

In v5:

- the thermal spectrum always uses the monochromatic blackbody, so requesting level fluxes no longer changes it;
- the new `approx(integrated_energy=True)` returns thermal level fluxes as energy per bin with the real bin widths, exactly as `climate()` computes them, and `star()` returns the per-bin stellar flux whenever `integrated_energy=True`;
- reflected level fluxes sum over every Gauss point and are averaged per unit area over the visible hemisphere;
- `phase_angle(0, num_gangle=1, num_tangle=1)` is a single plane-parallel column at μ₀ = 0.5, the geometry climate uses for starlight;
- `inputs(climate=True)` always turns on `get_lvl_flux` and `integrated_energy`.

If you call `fluxes.get_thermal_1d` directly, `calc_type` is replaced by two flags, `integrated_energy` (in the same argument position) and `get_lvl_flux`.

**What changes:** spectra computed without level fluxes are unchanged (the regression snapshot matches bit for bit). Level fluxes from `spectrum()`, and thermal spectra computed together with them, differ from v4.

**What to do:** to check energy balance, follow the [level fluxes tutorial](https://natashabatalha.github.io/picaso/notebooks/I_usefultools/Level_Fluxes.html) or use the new `inputs.energy_budget`. Replace `calc_type` with `integrated_energy` in direct calls to `get_thermal_1d`.

## Spherical harmonics level fluxes use `get_lvl_flux`

In v4, `approx(rt_method='SH', calculate_fluxes='on')` asked the spherical harmonics (SH) solver for fluxes, and `get_lvl_flux=True` returned level fluxes only for `rt_method='toon'`. In v5, `get_lvl_flux=True` returns the upward and downward fluxes at every level and layer midpoint (`flux_plus`, `flux_minus`, `flux_plus_mdpt`, `flux_minus_mdpt`) for both Toon and SH, in reflected light and thermal emission, following Rooney et al. 2023. `calculate_fluxes='on'` still works, but it warns that it is deprecated and sets `get_lvl_flux=True`. If you call `fluxes.get_reflected_SH` or `fluxes.get_thermal_SH` directly, their arguments have changed: `flx` is replaced by `get_toa_intensity` and `get_lvl_flux`, and the thermal solver also takes `delta_wno` and `integrated_energy`.

**What changes:** SH spectra are unchanged. SH runs with `get_lvl_flux=True` now also return level fluxes, which adds runtime.

**What to do:** replace `calculate_fluxes='on'` with `get_lvl_flux=True`. If you call the SH solvers directly, update their arguments. See the [level fluxes tutorial](https://natashabatalha.github.io/picaso/notebooks/H_radiativetransfer/4_LevelFluxesSH.html).

## `output_xarray` keeps the planet mass and radius, and user stellar files

In v4, `output_xarray` saved only the gravity when it was known, and dropped the planet mass and radius. A model read back with `input_xarray` then had constant gravity instead of GM/r², and could not compute `fpfs_*`. It also could not save a model whose star came from `star(filename=...)`: it raised an error about missing stellar parameters (issue #449).

In v5, `output_xarray` saves the mass and radius whenever both are known, as well as the gravity. A star from a user file is saved in the xarray itself, as the `stellar_flux` variable on a `stellar_wavelength` coordinate, so `input_xarray` can rebuild it without the original file.

**What to do:** nothing. xarray files written by v4 still load in v5.

## Grid chemistry mixing ratios sum to 1

The Visscher equilibrium chemistry grids (`chem_method='visscher'`, `'visscher_1060'`, or a custom `chemistry_table`) list only a subset of the species in the equilibrium calculation, and the condensates are left out. In v4 the interpolated mixing ratios were used as they were, so they summed to less than 1: by about 0.02% at solar metallicity and by up to about 2.5% at 100× solar. In v5 they are renormalized to sum to 1 in every level (issue #339). The ratio between any two species does not change. `chem_method='on-the-fly'` was already normalized.

**What changes:** every species is scaled up by the same small factor in each level, most at high metallicity. This shifts spectra and climate profiles slightly at high metallicity, and barely at all near solar.

Only gas-phase species from a chemistry table now reach `inputs['atmosphere']['profile']`. In v4, every column of the table was interpolated and copied into the profile, so the profile also had an `index` column (the row number stored in the preweighted tables) and the graphite condensate (`C-gr`, or `graphite` in the 1060 grid), both treated as gases. They are now left out. A custom `chemistry_table` with other columns that are not mixing ratios (for example `kz` or `mmw`) gets a warning naming them, and they no longer overwrite the profile's own columns.

**What to do:** nothing. To reproduce v4 results exactly, multiply the mixing-ratio columns of `inputs['atmosphere']['profile']` by their v4 sums after calling `atmosphere()`.

## Isotopologue names with dashes are recognized

PICASO names isotopologues by giving the mass number before each element, with a dash between the isotope groups: `12C-16O2`, `13C-18O2`, `1H2-16O`, or `12C-O2` to specify only one isotope. In v4 only the underscore form (`12C_16O2`) was actually parsed. A dash-named column in an atmosphere dataframe was dropped with an "Ignoring … not recognized molecule" warning, and `convert_to_simple('C_16O2')` returned `16` instead of `CO2`.

In v5 both forms work and give the same molecular weight, and `convert_to_simple` returns the parent molecule for both (`CO2`).

**What to do:** nothing. If you had dash-named isotopologue columns that were being ignored, they are now included in the atmosphere, so check that you meant to include them.

## The old `.npy` correlated-k tables are no longer read

v4 could read the per-molecule correlated-k tables used by `opannection(method='resortrebin')` in either the old `.npy` format (`{molecule}_1460.npy`) or HDF5 (`{molecule}_1460.hdf5`), and warned that `.npy` support would end in v5. In v5 only HDF5 is read. If a molecule has only a `.npy` table, `opannection` raises a `FileNotFoundError` naming the molecules and saying what to download. HDF5 tables are used as before, even if old `.npy` files are in the same folder.

**What to do:** download the HDF5 tables with `picaso-data get ck_tables by-molecule` (or `picaso.data.get_data('ck_tables', 'by-molecule')`), and point `ck_db` at that folder.

## References use bibtexparser 2

`picaso.references` now needs `bibtexparser>=2.0`, which has a different API from 1.x.

- `References().get_opa(...)` returns a `bibtexparser.Library` instead of a `BibDatabase`. Its entries are `bibtexparser.model.Entry` objects: `entry['ID']` and `entry['title']` still work, and `entry.key` and `entry.fields` are the 2.x way to read them.
- `References().bib_dict` maps each ID to an `Entry` instead of a dict.
- Each reference appears once in the returned library and in the `.bib` file that `create_bib` writes. Before, a reference shared by several molecules (e.g. the alkali line-shape papers) was written once per molecule.
- Months are written as BibTeX macros (`month = oct`) instead of full names (`month = {October}`). BibTeX shows the same thing either way.
- `get_opa` no longer fails for Li, Na, K, Rb or Cs (a typo in `reference_list.json` joined two IDs into one).
- `reference_list.json` no longer has the `methods` and `current` lists. The papers for each method now come from the functions your model used (see the [references tutorial](https://natashabatalha.github.io/picaso/notebooks/References.html)), and the new `always_cite` list holds the PICASO papers to cite for every model (PICASO 1, 3 and 4). Code that read `References().reflist['methods']` or `['current']` gets a `KeyError`; use `justdoit.display_references` instead.

## The `bond_albedo` spectrum output is renamed `flux_weighted_geometric_albedo`

In v4, reflected-light runs of `spectrum()` returned a key called `bond_albedo`. It was not a Bond albedo: it is the geometric albedo at the phase you requested, weighted by the stellar flux (eq. 18 of Batalha et al. 2019). That is the same as assuming a phase integral of $q = 1$. Cahoy et al. (2010) find $q \approx 1.2$–$1.8$ for Jupiter and Neptune analogs, so the old value underestimates the true Bond albedo. In v5 the key is called `flux_weighted_geometric_albedo`, and `spectrum()` no longer returns `bond_albedo`. The value is unchanged.

The true Bond albedo comes from the new `inputs.bond_albedo(opacityclass, n_phase=12)`. It computes reflected light at several phase angles and integrates over phase (Cahoy et al. 2010, Eqs. 4–6). It returns the Bond albedo plus the spherical albedo, phase integral and geometric albedo spectra. It costs `n_phase + 1` reflected-light calculations. See the [Bond albedo tutorial](https://natashabatalha.github.io/picaso/notebooks/A_basics/9_BondAlbedo.html) (Nagpal et al. 2026).

**What to do:** replace `out['bond_albedo']` with `out['flux_weighted_geometric_albedo']` if you want the same number as before. If you used it as a Bond albedo (for example, in an energy budget or for an equilibrium temperature), use `case.bond_albedo(opa)['bond_albedo']` instead.

## Deprecated functions are removed

These functions and classes were marked deprecated (their names end in `_deprecate`) and nothing in PICASO used them. They are removed in v5:

- `picaso.fluxes`: `get_reflected_1d_deprecate`, `get_reflected_1d_gfluxv_deprecate`, `get_thermal_1d_deprecate`, `get_thermal_1d_gfluxi_deprecate`, `set_bb_deprecate`, `blackbody_climate_deprecate`, `spline_deprecate`, `planck_cgs_deprecate`, `planck_rad_deprecate`
- `picaso.retrieval`: `Parameterize_deprecate`, `atlev_deprecate`, `picaso_format_deprecate`, `allowed_keys_deprecate`, `create_template_deprecate`, `remove_lines_with_markers_deprecate`, `remove_code_blocks_deprecate`, `get_evaluations_deprecate`, `get_chisq_max_deprecate`, `plot_spectra_bands_deprecate`, `plot_pressure_bands_deprecate`, `data_output_deprecate`
- `picaso.optics.RetrieveCKs`: `load_kcoeff_arrays_deprecate`, `mix_my_opacities_deprecate`, `get_gauss_pts_661_1460_deprecate`, `get_opacities_deq_deprecate`, `run_cia_spline_deprecate`, `run_cia_spline_661_deprecate` (the old Karilid disequilibrium method, replaced by mixing on the fly)
- `picaso.justdoit.inputs`: `premix_atmosphere_diseq_deprecate`, `premix_atmosphere_photochem_deprecate`
- `picaso.deq_chem`: `quench_level_deprecate`
- `picaso.analyze`: `plot_chi_posteriors_deprecate`
- `picaso.atmsetup.ATMSETUP`: `get_altitude_deprecate`
- the `picaso.WIP_justplotit` module, which only re-exported `picaso.justplotit`

Functions labelled legacy are kept, including `compute_opacity_legacy`, `t_start_legacy`, `get_legacy_data_1460` and `get_legacy_data_1060`, as is the 1060-grid code (`chem_method='visscher_1060'`).

**What to do:** if you call one of these, switch to its current version: `get_reflected_1d`, `get_thermal_1d`, `premix_atmosphere` / `premix_atmosphere_photochem`, `deq_chem.get_quench_levels`, `get_altitude`, the `picaso.retrieval` and `picaso.analyze` tools, and `picaso.justplotit` instead of `picaso.WIP_justplotit`.

## Driver files must give only two of gravity, mass and radius

In v4, the `[object]` section of a driver TOML could set `gravity`, `mass` and `radius` all at once, even though the three can disagree. In v5 that raises a `ValueError` ("Object gravity is over-specified"), in both spectrum and climate configs.

**What to do:** delete one of the three from `[object]`. Keep `mass` and `radius` if you want GM/r² gravity that changes with height (see "Collision-induced absorption uses the gravity of each layer" above).

## Climate outputs

- `fnet/fnetir`: where the net infrared flux is exactly zero, the ratio is now `nan` instead of `inf` (or `nan`) with a divide-by-zero warning (issue #326).
- `ptchem_df` now has a `kz` column holding the converged Kzz whenever a Kzz is computed (clouds, `diseq_chem=True` or `save_all_kzz=True`) (issue #405).
- `save_all_kzz=True` now returns `all_kzz` on its own. In v4 it also needed `save_all_profiles=True`.

**What to do:** if your code checks `fnet/fnetir` with `np.isinf`, check with `~np.isfinite` instead.

## Optional features are installed as extras

`pip install picaso` installs what you need to compute spectra and climate models. The driver, the retrieval samplers, picaso-app and the new Nimbus cloud model are optional extras with declared dependencies:

- `pip install "picaso[driver]"`: TOML-driven runs and retrievals (`picaso.driver`)
- `pip install "picaso[nautilus]"`, `"picaso[dynesty]"`, `"picaso[ultranest]"` or `"picaso[samplers]"`: retrieval samplers
- `pip install "picaso[app]"`: picaso-app (includes `driver`)
- `pip install "picaso[nimbus]"`: the Nimbus cloud model. MieNet is not on PyPI, so it is installed separately: `pip install git+https://github.com/MieNet-org/mienet.git`

`bibtexparser` is now version 2 (see "References use bibtexparser 2" above).

**What to do:** if `import picaso.driver` or a sampler fails with a missing module, install the matching extra.

## `zero_point='night_transit'` warns for reflected light

`atmosphere_4d(zero_point=...)` is kept in v5. The v4 message saying it would be deprecated is gone. Reflected light always uses `zero_point='secondary_eclipse'`, because its phase 0 is full phase. In v4, asking for `'night_transit'` in reflected light only printed a note when `verbose=True`. v5 raises a `UserWarning` and still uses `'secondary_eclipse'`, so results do not change.

**What to do:** pass `zero_point='secondary_eclipse'` for reflected-light phase curves to silence the warning.
