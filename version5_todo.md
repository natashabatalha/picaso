# PICASO v5.0 release plan

Release v5.0 from `gridtree`

## Highlights of v5

1. Driver functionality (TOML-driven runs)
2. Retrieval framework (including the Nautilus sampler)
3. 3D transmission spectroscopy with validation against trident
4. Radiative Transfer 101 models and tutorials
5. Unit tests and integration tests
6. picaso-app for: setting up retrievals, creating spectra, climate models, viewing opacities or sonora grids, analyzing retrievals
7. Easy data downloading (`picaso-data`)
8. Optional enviornment setting for easier setup
9. Modern docs 
10. Bond albedo function from Nagpal et al. 2026
11. Adds Static Clouds to climate runs
12. Adds direct energy_budget function and flux_analyzer function and tutorials that enable users to analyze radiative forcing (e.g., leaving a molecular opacity source from climate and checking heating/cooling). Checkout tutorials D_Climate/11_StaticClouds, D_Climate/10_Exoplanet_ExcludeMol.py and I_usefultools/Level_Fluxes.py
13. One top level `sonora` function that reads all sonora files. tutorial that shows how to reproduce four major sonora runs (adds diamondback, elf owl, and flameskimmer)
14. auto citation tracking for functions via @cite decorator. References.py tutorial updated. Citations automatically go into xarray now based on fucntions ran.
15. TLSE now for transit spectroscopy and works within retrieval tools. 

### Minor but useful changes 

1. big get_thermal_1d speed ups (by eliminating per level calcs when needed)
2. compute_opacity speed ups (by using numba decorators)
3. better energy balance tutorials (and bug fix in how level fluxes were returned for reflected light) and functions to compute radiative heating/cooling. will help diagnose how off RCE retrieved profiels are 
4. SH is now integrated into level fluxes and benchmarked against Toon. It is not yet in plugged into climate but that would be exceptionally easy now for someone who wants to look into it. 

v5 already changes results relative to v4 (PHOENIX default stellar grid, gravity / Boltzmann constant / CIA unit fixes). Because this is a major version, the other fixes that change results also go in v5. Each one gets an entry in `docs/migration_v5.md`.

---

## 0. Before merging `gridtree` → `dev` (for team review)

- [ ] Run the full test suite on `gridtree`: unit tests, `needs_full_data` integration tests, notebook tests (`picaso-notebooks`) and `test_readme_quickstart.py`. Many tutorials changed (`energy_budget`, `jpi.pt`, References, Sonora, TLSE, SH level fluxes)
- [x] `docs/migration_v5.md` finished: added CIA layer gravity (#362), Stefan–Boltzmann constant, level fluxes from `spectrum()` / `calc_type` → `integrated_energy`, driver gravity over-specification, climate outputs (#326, #405), optional extras, `zero_point` warning; removed the "still in development" note
- [x] `HISTORY.rst` 5.0 entry drafted, by category (driver/retrievals, picaso-app, data, climate, clouds, transit, RT, Sonora, chemistry, references, plotting, performance, tests, removed, bug fixes). Review wording and fill in the date when tagging
- [ ] Decide on the default opacity db (see section 2, "Default opacity db"), or flag it to the team as an open question
- `dev` has no commits that `gridtree` lacks, so the merge should be clean

## 1. Issues to address in v5

### Small 

- [x] **#326** Divide by zero when one net IR flux value is zero. `fnet/fnetir` is now nan where the net IR flux is exactly zero (`tests/test_climate_kzz.py`).
  - [x] Ask @logan-pearce for a reproducer, then close
- [x] **#405** The converged self-consistent Kzz is now the `kz` column of `ptchem_df` whenever a Kzz is computed (clouds, `diseq_chem` or `save_all_kzz`). Also fixed: `save_all_kzz=True` now returns `all_kzz` without `save_all_profiles=True` (`tests/test_climate_kzz.py`).
- [x] **#449** A star from `star(filename=...)` is now stored in the xarray (`stellar_flux` on `stellar_wavelength`) and rebuilt by `input_xarray`; duplicate lines removed. Also fixed: `output_xarray` now keeps planet mass and radius (it used to keep only gravity, so reloaded models lost GM/r² gravity and `fpfs`) (`tests/test_xarray_io.py`). Migration-guide entry added.
- [x] **#443** `get_thermal_1d` (both the spectrum and level-flux paths) and `get_thermal_3d` now report the top level. Toon now matches the exact non-scattering solution at the top (`tests/test_sh_vs_toon.py`); thermal regression snapshot regenerated (mini-db brown dwarf: median change 4e-9, max 1.5e-4; level fluxes unchanged). Migration-guide entry added.
  - [x] Brown dwarf snapshot on the full db (#181): `tests/test_thermal_regression_full_db.py`, clear and fsed=1 cloudy, 1–14 µm. Also checks the #443 change against the old midpoint value: never brighter, bolometric −3e-6 (clear) / −1.2e-5 (cloudy), 0.22% of bins >1%, largest −3.9%.
- [x] **#339** `chem_interp` renormalizes grid gas mixing ratios to sum to 1 (condensates like C-gr and the preweighted tables' `index` column are left out) (they were 0.976–0.990 at 100× solar) (`tests/test_chemistry_normalization.py`). Migration-guide entry added.

### Medium

- [x] **#344** Removed the 32 functions/classes labelled `_deprecate` (none were used) and the `WIP_justplotit` module; the old `.npy` k-tables now raise an error naming the HDF5 download. Kept everything labelled legacy (`compute_opacity_legacy`, `t_start_legacy`, `get_legacy_data_1460`, `get_legacy_data_1060`) and the 1060 code. Migration-guide sections added.
  - [x] `atmosphere_4d(zero_point='night_transit')`: kept. Dropped the "will be deprecated" message; reflected light now gets a real `UserWarning` and uses `secondary_eclipse` (`tests/test_zero_point.py`)
- [x] **#151 + #175 + #224** Sonora grids, see section 2.

### Under consideration: cloud-hosted opacities (#255)

Only if beta cloud resources come through in time. If not, move it to v5.1.

- [ ] Confirm cloud resources and the timeline
- [ ] Decide the access model: streaming queries against a hosted database vs. on-demand download of wavelength/molecule subsets. The HDF5 move (#403) probably makes chunked remote reads easier than SQLite.
- [ ] Make it usable through `opannection` / `picaso-data` without changing the user's code
- [ ] Document it, and add it to the "easy data downloading" highlight if it ships

### Close or tidy before tagging

- [ ] **#353** Close as wontfix (two people tested it and found no difference).
- [ ] **#355** Move "patchiness between cloud decks" to its own v5.x issue and close this one.
- [ ] **#352** `test_t_start.py` exists. Close the parts that are done and keep only `get_fluxes` / `find_strat` open.
- [ ] **#407** Ask @sirpetergao to retest with v5 damping parameter (PR #417 may have fixed it).
- [ ] **#181 / #447** Move these checklists to a v5.x milestone. Do one item now: **PICASO vs CDISORT thermal comparison** (files already in `reference/base_cases/testing/`). A comparison against an independent code is a strong point for the JOSS review.

### Open PRs

- [x] **#450** bibtexparser 1.4 → 2.1: see "References tools on bibtexparser 2.1" below. Merge (or close in favour of our own PR) once the port is done.
- [x] **#279** Fixed clouds: the PR can't be merged as is (see "Fixed clouds in climate" below). Close it with a note pointing to the v5 work, and credit @aditya-sengupta.
- [x] **#360** Optimize opacity reading: closed.
- [x] **#406** Nimbus integration: merged (`d644046`): optional `picaso[nimbus]` extra, nimbus in climate and the static-cloud example, `tests/test_nimbus_climate.py`

### Medium: fixed clouds in climate (from PR #279)

The goal: the user sets a cloud profile at the start of a climate run, and the cloud does not change while the climate calculation iterates (it is not recomputed with virga as the temperature profile changes). PR #279 adds this, but it also moves a lot of code to different files, so the feature can't be separated from that refactor. Re-implement it on `gridtree`, using #279 as the reference.

- [x] Read #279 and list what the fixed-cloud feature actually needs. It is small: put the user's cloud in the opacities once and skip every virga update. The rest of the PR (moving code into `grad.py`, `numerics.py`, `clouds.py`, `calculate_atm.py`) is the refactor that can't be merged.
- [x] API: no new flag. `inputs_climate()` → `clouds(p=, dp=, opd=, g0=, w0=)` or `clouds(df=...)` → `climate()`. Without `virga()`, `climate()` treats the cloud as fixed (`inputs._fixed_cloud`); `virga()` still means self-consistent clouds and takes precedence. The run header says `clouds: fixed`.
- [x] Skip the virga update when clouds are fixed: nothing to change, since `update_clouds` only runs when `cloudy` (virga) is on and `calculate_atm` already reads `inputs['clouds']` at every step. Patchy fixed clouds (`clouds(..., do_holes=True)`) are passed to the solver in `profile()`. The pressure grid does not change during a climate run, so instead of re-gridding, `inputs._check_fixed_cloud` raises a clear error if the cloud is not on the climate layers (e.g. `clouds()` called before `inputs_climate()`).
- [x] Return the cloud that was used in the climate output (`cld_df`)
- [x] Tests (`tests/test_fixed_clouds.py`): cloud unchanged after the run, zero-opacity cloud == cloud-free run (exactly; it needs `g0=w0=0` too, see note), opaque deck warms a brown dwarf below it, grid checks
- [x] Tutorial: `docs/notebooks/D_climate/11_StaticClouds.py` ("Static Clouds in Climate Model"). Climate page in picaso-app: not done
- [x] Tutorial uses picaso functions instead of in-notebook helpers: new `inputs.energy_budget` (level fluxes at fixed T, climate-output format), `jpi.pt` with several profiles, cloud hatching in `jpi.flux_analyzer`. `flux_analyzer` is still matplotlib only (a plotly backend would be a nice follow-up)
- [x] Level_Fluxes tutorial (I_usefultools) uses `energy_budget` (`flux_net_radiative`, `tint_computed`; the profile/cloud are set with `atmosphere(df=)` / `clouds()` / `clouds_reset()` beforehand, `energy_budget` never changes the bundle) and the new `jpi.equilibrium_check` instead of its own helper and matplotlib figure; same numbers as before. 10_ExcludeMol T(P) and brightness-temperature comparisons use `jpi.pt` / `jpi.spectrum` (plotly)
- [x] The other D_climate tutorials (1, 1b, 2, 2b, 4, 4b, 5, 6, 8, 9) now compare T(P) to Sonora/ERS/benchmark references with `jpi.pt` (plotly). `jpi.pt` takes any dict/DataFrame with `pressure` and `temperature` (Sonora profiles, condensation curves) and a per-line `line_dash`. Chemistry and spectrum comparisons are still matplotlib
- [x] Credit @aditya-sengupta in HISTORY.rst
- Note: `optics.py` uses the cloud `g0` as the layer asymmetry even where the cloud `opd` is 0, so a cloud with `opd=0, g0>0` changes the delta-Eddington scaling of the gas. Existing behaviour, not changed here.
- Fixed on the way: `profile()` unpacked the patchy-cloud clear opacities as `holes[0]` twice (no-delta-Eddington tuple should be `holes[1]`); affects patchy virga clouds in climate too.

### Medium: references tools on bibtexparser 2.1 (#450)

bibtexparser 2.x is a rewrite with a different API (`bibtexparser.load` / `BibTexWriter` / `BibDatabase` become `bibtexparser.parse_file` / `parse_string`, `Library`, `write_string`, and entries are `Entry` objects with `fields` instead of dicts). We've done this port before, so there are examples to follow.

- [ ] Collect the earlier port as the reference (skipped: worked from the installed 2.0.0 source instead; `gh` isn't installed here, so #450 wasn't pulled)
- [x] Port `picaso/references.py` (`cite()` and the bib-writing helpers) to the 2.x API
- [x] Check every caller of `picaso.references` (`justdoit` imports `cite`) and any notebooks that use it
- [x] Pin `bibtexparser>=2.0` in `pyproject.toml`
- [x] Unit test: parsing `reference/` bib data and writing citations gives the same entries as the 1.x version (`tests/test_references.py`)

### Medium: code-wide citation tracking with `@cite`

Right now `@cite` is used only in `parameterizations.py`, and only `driver.references()` and the app read it. `References` (and `docs/notebooks/References.py`) only knows about opacities and the hard-coded `methods`/`current` keys in `reference/references/reference_list.json`. The goal is one place to record citations (`@cite` DOIs on the function that implements the method) and one call that returns every reference a run needs (methods + opacities), as LaTeX and a `.bib` file. This should work for both the Python API and driver TOMLs.

Design rule: keep it zero overhead. `@cite` only adds metadata. Which references apply to a run is worked out from the config or the bundle state, the same way `driver.references()` already does it. Nothing is tracked at runtime, because wrapping the numba kernels in `fluxes.py` would add a cost to every call. (Checked: `@cite` placed above `@jit` works, and the numba dispatcher accepts the `.dois` attribute.)

**Step 0: fix the existing app export bug**
- [x] `format_references` printed function names as DOIs (`https://doi.org/pt_guillot`); now lists `func: DOIs` per section (`tests/test_references.py`)

**Step 1: make the registry safe to use across the codebase**
- [x] `CITATIONS` keyed by `module.qualname`; `get_citations('pt_guillot')` still works through a short-name index and raises if a short name is ambiguous
- [x] `import bibtexparser` moved inside `References` / `create_bib`
- [x] Convention: `@cite` always goes outermost (above `@jit`, `@staticmethod`, `@register_sampler`). Tested on numba dispatchers and staticmethods

**Step 2: decorate functions**
- [x] Proposed list written to `reference_list.json["specific_functions"]` (`{qualified name: {paper: DOI}}`, every DOI resolved and title-checked on doi.org / Crossref) and vetted
- [x] Vetted list applied as `@cite` to 38 functions in `analyze`, `climate`, `deq_chem`, `disco`, `driver`, `fluxes`, `fluxes_noalloc`, `justdoit`, `justplotit`, `optics`, `sonora` (`cloud_flex_fsed` already had it)
- [x] Tests keep code and list in sync: every `specific_functions` entry has exactly those DOIs in `@cite`, and every `@cite` outside `parameterizations.py` has an entry in the list (`tests/test_references.py`)
- Workflow for new citations: add `@cite(...)` **and** a `specific_functions` line in the same PR; the test fails if only one is done. `specific_functions` is retired once Step 3 gives every DOI a bib entry (the bib then supplies the paper names)
- [x] Second round after vetting: `justplotit.Analyzer.thermal_contribution` (Lothringer 2018), `driver.retrieve` (Mukherjee et al. 2021, was `current["retrievals"]`), `analyze.GridFitter` (JWST-TEC ERS 2023, was `current["grid search"]`); published DOIs for Nimbus (`10.3847/1538-4357/ae5101`) and the Wogan et al. 2025 CO2 fix (`10.3847/2515-5172/add407`)
- [x] All `pt_`/`chem_`/`cloud_` parameterizations added to `specific_functions` (56 entries), so the list is complete and the test has no exemptions
- [x] Every paper in `current` is now carried by an `@cite` (`test_current_references_are_covered_by_cite`), which let Step 5 retire `current`
- [x] Bib fixes: `Mukherjee2024`, `mukherjee22`, `JWSTERS_FirstLook` updated from arXiv to the published versions; new `Batalha2026virga` entry; `current["virga clouds"]` now points to it
- [x] Nimbus tutorial: arXiv link replaced with the DOI, "How to cite" note added
- [ ] Not yet cited, decide: `slab_decay`, `get_particle_dist`, `chem_xarray_grid`, `pt_xarray_grid`, `rayleigh.py` (Hohm 1993). `methods` (Toon 1989 + the original-code papers) stays as the "always cite" list; it is not tied to functions

**Step 3: link DOIs to bib entries**
- [x] Every DOI used in `@cite` has an entry in `references.bib`: 26 entries added (built from Crossref metadata in the file's ADS layout: journal macros, `eid`/`pages`, arXiv `eprint` where known; all-caps titles and Crossref name errors fixed by hand). No `adsurl`/`keywords`, since there was no ADS API token to export them
- [x] Duplicate keys removed (`Bittner2018Lis`, `GharibNezhad2021`, `Ryabchikova2015`, each an identical second copy)
- [x] `References.doi_index`, `bib_key(doi)` and `get_dois(dois)` → (`Library`, missing DOIs). All bib data stays in `reference/references/references.bib`; DOIs missing from older refdata come back in `missing` instead of raising, so callers can print them as https://doi.org/ links
- [x] Tests: every `@cite` DOI resolves to a bib entry, bib DOIs and keys are unique (`tests/test_references.py`)
- [ ] Not checked: compiling the new entries with BibTeX + AASTeX (no LaTeX on the machine used). `\psj` and `\nat` need AASTeX 6.3+
- [ ] PICASO v5 paper: once it has a DOI, add `@cite` to `driver.retrieve` (and other v5 features), its bib entry, `driver.retrieve` no longer cites Mukherjee et al. 2021
- New reference data (`references.bib`, `reference_list.json`) ships with the v5 refdata release (Phase E)

**Step 4: "which references apply to my run"**

Agreed design: `@cite` holds the DOIs (and now a `feature` label); a run only records *which functions it used*, by name, in `case.inputs['references']`; DOIs are looked up when references are requested. Method and opacity references are kept separate.

- [x] `@cite(..., feature='Category (variant)')` on all 54 cited functions (labels vetted); `references.get_feature`
- [x] Run record, always on, one dict write each, nothing in numba kernels or loops: `justdoit.picaso` writes one `spectrum|dimension|calculation|rt_method|raman|opacity_method` entry (turned into `get_reflected_1d` / `_SH` / `_3d`, `get_thermal_*`, `get_transit_*`, `compute_raman` for raman=0, on-the-fly mixing by `references.run_functions`); cited `inputs` and `Parameterize` setup methods write their own name; `climate` also records quenching (`diseq_chem=True`) and on-the-fly mixing; `sonora()` records Diamondback
- [x] `output_xarray(..., get_method_references=False, get_opa_references=False)` saves the rows as JSON in `ds.attrs`, so saved files carry their references; return type unchanged
- [x] `jdi.display_references(ds or case, show='all'|'methods'|'opacities')` → `ReferenceTable`: HTML table in notebooks (grouped by feature, DOI links), text elsewhere, `.table` (DataFrame), `.dois`, `.to_bib(filename)` (returns DOIs missing from older refdata)
- [x] `driver.display_references(driver_file|driver_dict)`: same table for a TOML config; `driver.references` unchanged (the app uses its dict)
- [x] Paper names from the bib (`references.paper_label`: "Toon et al. 1989"); DOI URLs in the bib normalised (`HUANG2014reliable`, `Wilzewski16`)
- [x] `References.opacity_ids` split out of `get_opa` (shared by `get_opa` and the opacity table)
- [x] Tests (`tests/test_references.py`, `tests/test_fixed_clouds.py`): every `@cite` has a feature, every cited setup method records itself, spectrum records map to cited functions, dedupe/order, output_xarray → netCDF → display round trip, `.to_bib`, climate run records itself
- [x] Tutorials: `References.py` (rewritten), `A_basics/1_GetStarted.py` (closing "What should I cite?"), `I_usefultools/ModelStorage.py` (saved with the file, new row after reuse), `D_climate/1_BrownDwarf_PreW.py` and `2_Exoplanet_PreW.py`, `J_driver&retrievals/1_Driver_Tutorial.py`
- [ ] (after v5.0) The record means "was called", not "still in effect". `virga()` then `clouds()` or `clouds_reset()` still lists Virga, because `clouds()` is not cited and records nothing. Possible fix: record by slot (e.g. `references['clouds'] = 'picaso.justdoit.inputs.virga'`), so `clouds()` / `clouds_reset()` overwrite or clear the cloud slot and `atmosphere()` / `guillot_pt()` / `chemeq_*` overwrite the P–T and chemistry slots. Decided to leave resets and reruns for v5.0
- Retrieval samplers stay out of `driver.references` for now (decided). The template config always has a `retrieval` section, so this needs a way to tell retrieval runs from spectrum runs
- [x] `optics.raman_pollack` (default Raman option 1) cites Pollack et al. 1986 (`feature='Raman scattering (Pollack approximation)'`); option 1 maps to it, option 0 to `compute_raman`
- [ ] Stellar grid (PHOENIX / CK04), Sonora grids other than Diamondback and the opacity db are chosen by data, not by function: not in the tables yet
- [x] `opacity_ids` / `get_opa`: H + e- now adds `H-ff` → Bell & Berrington 1987 (the source of `get_hminusff`); before, it overwrote `H-bf`, so John 1988 (H- bound-free) was dropped. The bibtexparser-1 snapshot's "many" case updated, with a note in its `_about`

**Step 5: `References` API**
- [x] `reference_list.json["always_cite"]` ({version: DOI}): the papers cited for every model, one per integer version (PICASO 1 Batalha+2019, PICASO 3 Mukherjee+2023, PICASO 4 Mang+2026; there was no PICASO 2). `references.always_cite_references`; `method_references(..., always_cite=True)` puts them first as a 'PICASO' section, so `output_xarray`, `display_references` (in `show='methods'`) and `driver.display_references` all show them. Older refdata without the key gives no PICASO rows
- [x] `methods` and `current` removed from `reference_list.json` (nothing in the code read them; noted in `migration_v5.md`). Replaced the `current` coverage test with `test_always_cite_is_one_paper_per_integer_picaso_version`. "Original code" papers: McKay et al. 1989 added to the 1D reflected solvers, Marley & McKay 1999 to `get_thermal_1d`, Cahoy et al. 2010 to `disco.compress_disco` (feature 'Reflected light (disk integration)', recorded for every reflected-light run); Fortney 2005 dropped for now
- [x] `ReferenceTable.to_latex()` (methods table + opacity table, `\citet` with the `to_bib` keys, doi.org links for papers missing from the bib) and `ReferenceTable.acknowledgement()` (a methods-section paragraph with the PICASO version), in place of `References.get_all`
- `References.get_methods`: dropped, `ReferenceTable` covers it
- [ ] PICASO v5 paper: add it to `always_cite` as "PICASO 5" too

**Step 6: update `docs/notebooks/References.py`**
- [x] Rewritten in Step 4; now also explains the PICASO table and shows `to_latex` / `acknowledgement`. Runs as a script with no errors
- [ ] Check it in the docs build (notebook execution)

**Step 7: tests, docs, app**
- [x] Tests: `driver.references` / `display_references` on `driver.toml` and `climate.toml`, `format_references` with the PICASO section, app downloads, `to_latex` / `acknowledgement`, `always_cite` (`tests/test_references.py`)
- [x] `docs/contribution.rst`: "Citing the papers behind your code" (`@cite`, `specific_functions`, bib entry, record line)
- [x] App: spectrum & retrieval page and climate page both have "Download references" (`references.txt`, PICASO papers first) and "Download .bib" (`config_ops.references_txt` / `references_bib`; DOIs missing from the refdata are added as comments)
- [x] `driver.references` now covers everything a config runs: a 'spectrum' section (the RT functions for `observation_type`, with the default `approx` settings the driver uses, via `references._spectrum_functions`) or a 'climate' section (`inputs.climate`, Toon thermal/reflected level fluxes, on-the-fly mixing), climate chemistry (`chemeq_visscher_2121` / `chemeq_on_the_fly`) and `cloudy=true` → `inputs.virga`. Python climate runs now also record `get_thermal_1d` (and `get_reflected_1d` when rfacv>0)
- [x] Sphinx hook (`docs/conf.py`, `autodoc-process-docstring` → `references.docstring_citation_lines`): every `@cite` function's API entry ends with a "Cite" list (feature, paper names, DOI links). `docs/picaso.rst` now also documents `analyze`, `climate`, `deq_chem`, `driver`, `fluxes_noalloc`, `references`, `sonora`
- [ ] Docstring rst warnings in the API docs (existing docstrings, e.g. `climate.find_strat`, `driver.log_likelihood`, `fluxes.chapman`, `sonora.read_sonora_spectrum`); not blocking, the build passes

### TLSE (transit light source effect)

- [x] `inputs.tlse(opa, fhet, thet, tphot)` following Rackham et al. 2018 (Eqn. 2); needs a stellar grid star
- [x] Works in the driver / retrieval tools; cited with `@cite`
- [x] Tests (`tests/test_tlse.py`)
- [x] Tutorial: section in `A_basics/6_AddingTransitSpectrum.py` (example after Moran et al.)
- [x] In `HISTORY.rst`
- [ ] Add it to the retrieval tutorials (`J_driver&retrievals/3_Parameterizations` or `4_Retrieval_Setup`) so people can find it there
- [ ] Spectrum page in picaso-app: expose `fhet` / `thet` (optional)

### SH level fluxes

- [x] SH returns level fluxes for reflected and thermal light (`get_lvl_flux=True`), benchmarked against Toon (`tests/test_sh_vs_toon.py`, `tests/test_sh_level_fluxes.py`)
- [x] `calculate_fluxes='on'` deprecated; migration-guide entry
- [x] Tutorial `H_radiativetransfer/4_LevelFluxesSH.py`; in `HISTORY.rst`
- SH in climate: moved to v5.1 (section 3)

---

## 2. Sonora grids + Sonora viewer in picaso-app (#151, #175, #224)

### Code

- [x] Elf Owl entry point in `sonora()` (#175): `sonora(path, teff, grid='elfowl', logkzz=, log_mh=, cto_relative=)`, grid auto-detected from the files; chemistry from the file by default (`chem='model'`)
- [x] Flame Skimmer entry point in `sonora()` (eq when `logkzz=None`, deq otherwise; quickstart R=3000 and full R=30000 files both read)
- [x] Diamondback support, including the `.pt` file format and cloud information (#224): `fsed=None` is cloud-free, `fsed=1..8` also loads the matching `.cld` (eddysed 196-wavenumber format) through `clouds()`
- [x] `jdi.sonora_grid_options(path)` lists the models on disk (for the app viewer)
- Interpolation to exact Teff / log g (#151): moved to v5.x (section 3). Nearest neighbour works for every grid.
- [x] Driver: `temperature.profile='sonora'` with a `[temperature.sonora]` block (`grid`, `teff`, `log_mh`, `cto_relative`, `logkzz`, `fsed`, `chem`) for all four grids; `sonora_bobcat` still read as the old name. New `chemistry.method='sonora'` keeps the model's abundances.
- [x] `diamondback-spectra` download target (spectra.zip, 8.6 GB, for the app only; not pulled with `diamondback`). Every Sonora target has a `size_gb`.
- [x] Make each grid downloadable with `picaso-data`: fixed the Elf Owl v2 URLs (were the v1 filenames, so they 404'd), added `diamondback`, `flameskimmer-quickstart`, `flameskimmer-eq`, `flameskimmer-deq-{Y,T,L}type`
- [x] Unit tests: each grid's file format parses, driver `sonora` option (`tests/test_sonora_grids.py`)
- [x] Tutorial `docs/notebooks/A_basics/8_SonoraModels.py` (in `tutorials.rst`): which model to use (from C. Morley's Exoclimes VI poster), download sizes, then Bobcat, Elf Owl, Diamondback, Flame Skimmer: load with `sonora()`, compute with PICASO, compare with the published spectrum; driver TOML example
- [ ] Default opacity db (`opacities_0.3_15_R15000.db`, v3.3) has only 10 molecules (no NH3, PH3, FeH, CrH, TiO, VO), so PICASO spectra of cold Sonora models miss the 8-15 µm NH3 bands. Decide: new default db with all molecules, or keep and document (the tutorial explains it)

### Web app: Sonora viewer (Explore section)

New page in the **Explore** group of `picaso/driver_ui/navigation.py`, next to "View opacities". Follow the same pattern as the opacities page (`views/opacities.py`, `core/opacities.py`, `templates/opacities/`).

- [x] `/sonora/` page (`views/sonora.py`, `core/sonora.py`, `templates/sonora/`); reads files through `picaso/sonora.py`, so it works without importing PICASO
- [x] Choose a grid (Bobcat, Elf Owl, Diamondback, Flame Skimmer) from the grids found in `$picaso_refdata/sonora_grids`
- [x] Choose grid parameters (Teff, log g, and M/H, C/O, Kzz, fsed where the grid has them), using nearest-neighbour
- [x] Plot pressure–temperature profiles, overlaying several models to compare them (comparison kept across grids)
- [x] Plot chemistry profiles, Diamondback clouds (opd, w0, g0 at a chosen wavelength), and published spectra (binned to R)
- [x] Show which parts of the grid exist (Teff-log g coverage map) and a table of every download: size, what is on disk, download button
- Tabled: "Use this profile" button that sends the profile into the spectrum or climate page as a P–T input or starting guess. Wait until someone asks for it
- [x] If no Sonora data is found, link to the download page
- [ ] Add a GIF of it (section 3, Phase C)

---

## 3. Leave for v5.1 or later

- Convergence: #110, #384, #407
- Memory and GPU: #263 (Nick's chunked branch `big_memory_fix`), #319
- HDF5 migration: #383, #403 (beyond removing deprecated code)
- Sonora grid interpolation to exact Teff / log g (#151), if users ask for it
- New physics: #342, #343, #349, #358 (bond albedo; merge if Vighnesh sends a PR), #415
- Cloud-hosted opacities #255, if it doesn't make v5
- SH in the climate solver (level fluxes are ready, see "SH level fluxes")
- Sonora viewer "Use this profile" button, if users ask for it
- `@cite` Steps 5–7 (`References.get_all`, retire `methods`/`current`, app `references.txt` with `.bib`), if not done before tagging

- [ ] Create a v5.1 milestone and assign these to it

---

## 4. Release phases

### Phase A: Code freeze prep (1–2 weeks)

- [x] Section 1 fixes on `gridtree`, each with a unit test (except the "Close or tidy" items)
- [x] Sonora grids + viewer (section 2); default opacity db still open
- [x] Fixed clouds in climate, bibtexparser 2.1 port, merge Nimbus (#406)
- [ ] Code-wide `@cite` tracking + `References.py` notebook update (section 1): Steps 0–4 done; Steps 5–7 open
- [ ] Run the full integration suite locally (`needs_full_data` tests), the notebook tests and `test_readme_quickstart.py`
- [ ] Clean-install check in a new Python 3.12 environment: `pip install "picaso[app]"` → `picaso-data setup --bundle default-planet` → `picaso-app`

### Phase B: Docs (about 1 week)

- [x] Finish `docs/migration_v5.md`: #443, #339, the deprecated-code removals, the gravity / Stefan–Boltzmann / CIA fixes, and remove the "still in development" note
- [x] `5.0` entry in `HISTORY.rst`, organized by category, with tutorial names (draft; turn the tutorial names into doc links and set the date at tagging)
- [ ] Check that each highlight has a tutorial page: driver, retrievals (incl. Nautilus), 3D transits, Radiative Transfer 101, running the tests, picaso-app, `picaso-data`, TLSE, SH level fluxes, Sonora, Bond albedo, static clouds, references
- [ ] README: list the highlights, show the hero GIF, link the migration guide

### Phase C: picaso-app GIFs (in parallel with B, a few days)

Script the recordings with Playwright so they can be regenerated with one command when the UI changes. Convert them to GIF with ffmpeg (`palettegen` / `paletteuse`), keep each under ~5 MB at ~1000 px wide, and save them in `docs/_static/gifs/`.

- [ ] Playwright recording script
- [ ] GIF 1, hero (README): home → planets → spectrum. Pull a planet from the NASA Exoplanet Archive, prefill the form, get a spectrum.
- [ ] GIF 2, get the data (refdata): download reference data and stellar grids from inside the app
- [ ] GIF 3, spectrum: switch between transmission / emission / reflected, add a cloud deck, unit conversion
- [ ] GIF 4, climate: live progress bar and convergence log (fast brown dwarf case, sped up)
- [ ] GIF 5, retrieval: upload data, pick free parameters and priors, choose a sampler (Nautilus)
- [ ] GIF 6, analysis: interactive corner plot
- [ ] GIF 7, information content: Jacobians and information statistics
- [ ] GIF 8, Sonora viewer: compare grid profiles across grids
- [ ] Hero GIF in the README; the others on their tutorial pages. Static screenshot for the JOSS paper.

### Phase D: JOSS paper (about 2 weeks of writing; submit soon after tagging)

- [ ] Add `paper/paper.md` and `paper/paper.bib`, plus the `openjournals-draft-action` workflow to build a draft PDF on every push
- [ ] Framing: PICASO is already described in Batalha et al. 2019 and Mukherjee et al. 2023. Present v5 as the new software contribution (driver/TOML interface, retrieval framework, 3D transits, picaso-app, data tooling, test suite), not "PICASO"
- [ ] Sections: Summary, Statement of need, State of the field (petitRADTRANS, TauREx, POSEIDON, PLATON, ...), v5 features, acknowledgements, references. About 1000 words and one figure (app screenshot or feature overview)
- [ ] Check the current JOSS submission requirements. They have changed recently and may now require a statement on generative AI use, which applies to this branch.
- [ ] JOSS checklist: OSI license ✓, `docs/contribution.rst` and `code_of_conduct.md` ✓, CI tests ✓, docs ✓, tagged release archived on Zenodo (Phase E)
- [ ] Decide the author list early (Sagnick, Nick, James, Sierra, Francisco, Aditya, Ben, ...) and collect ORCIDs and approvals

### Phase E: Tag and ship

- [ ] Bump `__version__` in `picaso/_version.py` **and** `version` in `reference/config.json` (they must change together)
- [ ] Update the version and date in `CITATION.cff`
- [ ] If `reference/` changed, publish a new reference-data release on Zenodo and point `picaso-data` at it
- [ ] Merge `gridtree` → `dev` → `master`, tag `v5.0.0`, create the GitHub release (Zenodo archives it with a DOI)
- [ ] Publish to PyPI, deploy the docs
- [ ] Submit to JOSS with the release DOI
- [ ] Announce with the hero GIF, linking the migration guide and the app tutorial
