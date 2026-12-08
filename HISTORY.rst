.. :changelog:

History
-------

5.0 (in development)
~~~~~~~~~~~~~~~~~~~~
v5 changes some results relative to v4 and removes deprecated code. Read the migration guide (``docs/migration_v5.md``, "Upgrading from v4 to v5") before comparing v4 and v5 models.

Driver and retrievals:

* TOML-driven runs with ``picaso.driver``: one config file describes a spectrum, a climate model or a retrieval. Tutorials: ``J_driver&retrievals/1_Driver_Tutorial`` and ``6_Climate``
* Retrieval framework: data parser, parameterizations, priors (including conditional priors), and the dynesty, UltraNest and new Nautilus samplers, installed as optional extras (``picaso[nautilus]``, ``picaso[samplers]``). Tutorials: ``J_driver&retrievals/2``–``5``
* The Sonora grids can be used as the T(P) profile (``temperature.profile='sonora'``) and chemistry (``chemistry.method='sonora'``) in driver files

picaso-app:

* ``picaso-app``: a local web app (``pip install "picaso[app]"``) to compute spectra, run climate models, set up and analyze retrievals (interactive corner plots), and compute Jacobians and information content
* Planets page: pull a planet from the NASA Exoplanet Archive and prefill the spectrum form
* Explore: view opacities, and a new Sonora viewer that compares T(P), chemistry, clouds and published spectra across Bobcat, Elf Owl, Diamondback and Flame Skimmer, with a map of grid coverage
* Reference data page: download reference data, stellar grids and Sonora grids from inside the app
* Climate runs show a live progress bar and convergence log
* Exported ``references.txt`` lists each function with its DOIs (it used to print function names as DOIs)

Data and installation:

* ``picaso-data`` command line tool: ``setup --bundle default-planet``, ``get``, ``list``, ``where`` and ``check``. Every Sonora grid can be downloaded (Elf Owl v2 URLs fixed; Diamondback and Flame Skimmer added), with download sizes listed
* PICASO finds its reference data without environment variables (``picaso_refdata``, then the ``picaso-data setup`` config file, then the default folder). ``import picaso.justdoit`` warns instead of failing when the data is missing
* ``get_data`` no longer waits for input in scripts and batch jobs
* Optional extras: ``driver``, ``app``, ``nautilus``, ``dynesty``, ``ultranest``, ``samplers``, ``nimbus``, ``test``, ``docs``. Python 3.11 or newer is required
* PHOENIX is the default stellar grid

Climate & Energy Budget:

* Static (fixed) clouds in climate: a cloud added with ``clouds()`` after ``inputs_climate()`` is held fixed while the climate converges (based on the work of @aditya-sengupta in #279). Patchy static clouds work too. Tutorial: ``D_climate/11_StaticClouds``
* ``inputs.energy_budget``: radiative energy budget (level fluxes, absorbed/outgoing flux, Bond albedo) of the atmosphere and cloud currently in the bundle, at a fixed temperature, in the format of ``climate()`` output so it works with ``jpi.flux_analyzer`` (e.g. the instantaneous radiative effect of a cloud). Set the profile and cloud first with ``atmosphere(df=...)``, ``clouds()`` or ``clouds_reset()``; the bundle is not changed. Returns the internal temperature computed from the net flux at each level (``tint_computed``), to check radiative-convective equilibrium. Tutorials: ``D_climate/10_Exoplanet_ExcludeMol`` (radiative forcing of a single molecule) and ``I_usefultools/Level_Fluxes``
* ``jpi.equilibrium_check``: plots T(P) and the computed internal temperature of ``energy_budget`` outputs against a target (``target_tint``, or that of the first budget), with the convective zones of a climate run shaded (matplotlib or plotly)
* Nimbus clouds can be used in climate runs (optional ``picaso[nimbus]``)
* Climate runs print a short summary and can be watched live (``verbose``, ``watch='plot'`` or a custom ``watch`` function)
* The converged Kzz is returned as the ``kz`` column of ``ptchem_df`` whenever a Kzz is computed (#405); ``save_all_kzz=True`` no longer needs ``save_all_profiles=True``
* ``fnet/fnetir`` is ``nan`` where the net IR flux is zero, instead of dividing by zero (#326)
* One Stefan–Boltzmann constant (CODATA 2018, ``fluxes.SIGMA_SB``) throughout the code

Clouds:

* Nimbus cloud model integration (#406, @James-Mang). Tutorial: ``C_clouds/3_RunningNimbusInPICASO``

Transit spectroscopy:

* 3D transmission spectra following the TRIDENT path-distribution approach, benchmarked against MacDonald & Lewis (2022). Tutorial: ``E_3dmodeling/9_3DTransmissionBenchmark``
* Transit light source effect from unocculted spots and faculae, ``inputs.tlse(opa, fhet, thet, tphot)`` (Rackham et al. 2018), also available as a retrieval parameter. Tutorial: ``A_basics/6_AddingTransitSpectrum``

Emission, reflected light and radiative transfer:

* ``inputs.bond_albedo``: true Bond albedo from reflected light integrated over phase (Cahoy et al. 2010; Nagpal et al. 2026). Tutorial: ``A_basics/9_BondAlbedo``. The old ``bond_albedo`` spectrum output is renamed ``flux_weighted_geometric_albedo``
* Spherical harmonics (SH) level fluxes for reflected and thermal light with ``get_lvl_flux=True``, benchmarked against Toon (Rooney et al. 2023); ``calculate_fluxes='on'`` is deprecated. SH is not yet used in climate. Tutorial: ``H_radiativetransfer/4_LevelFluxesSH``
* Thermal emission is reported at the top of the atmosphere instead of the middle of the top layer (#443)
* Collision-induced absorption uses the gravity of each layer (GM/r²) instead of a single planet gravity (#362)
* Radiative Transfer 101 tutorials: thermal emission, reflected light and transmission built up from limiting cases (``workshops/RadiativeTransfer101``)

Brown dwarfs and Sonora grids:

* One ``inputs.sonora()`` function reads Bobcat, Elf Owl, Diamondback (including its clouds, #224) and Flame Skimmer, and detects the grid from the files (#175). ``jdi.sonora_grid_options`` lists the models on disk
* Tutorial ``A_basics/8_SonoraModels``: which grid to use, and reproducing the published spectra of all four grids

Chemistry:

* Grid chemistry mixing ratios are renormalized to sum to 1, and non-gas columns are no longer copied into the atmosphere (#339)
* Isotopologue names with dashes (``12C-16O2``) are recognized

References and citations:

* ``@cite`` decorator on the functions that implement published methods (54 functions, each with a feature label), checked against ``references.bib`` by the tests
* Every run records which cited functions it used. ``jdi.display_references(case or xarray)`` shows the method and opacity references as a table, and ``.to_bib()`` writes a ``.bib`` file. ``output_xarray`` saves the references with the model, and ``driver.display_references`` does the same for a TOML file. Tutorial: ``References``
* ``picaso.references`` uses bibtexparser 2 (#450). The ``methods`` and ``current`` lists in ``reference_list.json`` are replaced by ``@cite`` and an ``always_cite`` list
* H⁻ free-free opacity cites Bell & Berrington 1987; Raman option 1 cites Pollack et al. 1986

Plotting and model storage:

* ``matplotlib`` and ``plotly`` backends for the ``justplotit`` functions (``backend=``). Tutorial: ``I_usefultools/PlottingBackends``
* ``jpi.pt`` plots several profiles (spectrum or climate outputs, or any table with pressure and temperature, such as a Sonora profile or a condensation curve) with a legend and per-line dash styles. The climate tutorials use it to compare against Sonora and published benchmarks
* ``jpi.flux_analyzer`` helps users understand level flux energy budget 
* ``output_xarray`` keeps the planet mass and radius and saves user stellar spectra (``star(filename=...)``), so ``input_xarray`` rebuilds them (#449)

Performance:

* ``get_thermal_1d`` skips the per-level calculations when level fluxes are not requested
* ``compute_opacity`` uses fused numba kernels (the old version is kept as ``compute_opacity_legacy``)

Tests:

* Unit tests that need no opacity data, plus integration tests on the full database (``needs_full_data``), regression snapshots, notebook tests (``picaso-notebooks``) and a README quickstart test

Removed:

* All 32 functions and classes labelled ``_deprecate``, the ``WIP_justplotit`` module, and reading of the old ``.npy`` correlated-k tables (#344)

Bug fixes:

* ``clouds_reset()`` no longer zeros the cloud dataframe in place (it was shared with outputs that saved it, e.g. a fixed-cloud ``climate()`` output)
* Patchy clouds in climate used the clear-sky delta-Eddington opacities twice (``holes[0]``) instead of the non-delta-Eddington ones (``holes[1]``)
* Level fluxes from ``spectrum()`` match the climate energy budget: requesting them no longer changes the thermal spectrum, reflected level fluxes keep every correlated-k Gauss point (only the last, about 1% of the flux, was kept) and are averaged per unit area, and the new ``approx(integrated_energy=True)`` returns per-bin energies as climate does
* ``get_opa`` failed for Li, Na, K, Rb and Cs


4.1 (2026-9-16)
~~~~~~~~~~~~~~~
Major functionality: 

* New funtionality to support Spectra diagnostics paper (Batalha & Wogan 2026, RASTI)
* Adds functionality to compute jacobians for any picaso class 
* Adds functionality to compute information statistics 
* Adds tutorial notebook 
* Chemeq on the fly from photochem

4.0.1 (2026-3-30)
~~~~~~~~~~~~~~~~~
Ehancements:

* Metallicity dependent in quench timescales 
* Notebook uniformity with how picaso, virga, and pandexo get input 
* Force new virga version because of hot fix for metallicity dependent pvaps 

4.0 (2026-2-25)
~~~~~~~~~~~~~~~~
Major functionality:

* Cloudy equilibrium
* Cloudy/clear photochemistry
* Patchy cloud climates
* New correlated-k format (bin files -> hdf5) and computed from OS code within picaso
* Run photochem to create a spectrum
* Correlated-K forward modeling
* Patchy clouds in forward modeling
* Some integration testing

Enhancements:

* Climate model has been completely restructured to improve workflow and readability (user input to climate code has changed dramatically for diseq and cloudy runs)
* Level fluxes output in forward modeling for diagnostics
* Leave one out climate modeling for individual molecule contributions
* New get data tutorial auto downloads data that you need incl sonora grids, ck tables, virga files, stellar files, opacities 
* Deprecates pysynphot in place of stsynphot
* Opacity files starting with v3 now has zenodo DOI in meta data.

3.3 (2024-11-12)
~~~~~~~~~~~~~~~~
* Reflected light phase curves 

3.2 (2024-7-8)
~~~~~~~~~~~~~~
* Disequilibrium climate modeling

3.1 (2023-3-23)
~~~~~~~~~~~~~~~
* SH harmonics documentation for reflected light 
* SH harmonics documentation for thermal emission 
* Added output xarray resources for model preservation and reusibility

3.0 (2022-10-25)
~~~~~~~~~~~~~~~~
* First version of climate code (Mukherjee et al. 2023)
* First version of grid fitting tools (JWST Transiting Exoplanet ERS et al. 2022)
* Code help for xarrays
* Reference/citation tools for opacities
* Resampling tutorials
* CK tutorials 
* Contribution functions 
* Better plotting tools 

2.3 (2022-5-27)
~~~~~~~~~~~~~~~
* fixes correlated k 3d runs 
* forces ref pressure to be in user grid for less sensitivity to layers
* reference pressure in docs  

2.3 (2022-4-06)
~~~~~~~~~~~~~~~
* lots of fun 3D functionality (Adams et al 2022)
* phase curves (Robbins-Blanche et al 2022)
* 3D tutorials with xarray
* clearer radiative transfer to be compatible with Toon 89
* Faster chemeq interpolation 
* opacity tables pull four nearest neighbors (though option for 1 remains)
* Improvements and additions to plotting functionality 
* Minor bug fixes  

2.2 (2021-7-12)
~~~~~~~~~~~~~~~~~~
* Add evolution tracks 
* Add ability to use pre mixed c-k tables 
* Expand chemistry to include new Visscher tables 
* Add ability to pull out contribution from individual species without running full RT
* Young planet table from ZJ Zhang. 
* Separate workshop notebooks for Sagan School 2020, 2021 and ERS 
* Add explicit "hard surface" term for thermal flux boundary condition for terrestrial calculations
* Minor bug fixes/improvements 

2.1 (2020-11-02)
~~~~~~~~~~~~~~~~~~

* Transit Spectroscopy added 
* Transit spectroscopy tutorial 
* FAQ notebook 
* Minor bug fixes/improvements

2.0.1 (2020-07-21)
~~~~~~~~~~~~~~~~~~

* Ability to load targets from exoplanet archive 

2.0 (2020-04-21)
~~~~~~~~~~~~~~~~~~

* Explicit Brown Dwarf tutorials 
* Coupling to brand new python cloud code `Virga`!!
* Ability to specify wave range in `opannection` and ability to resample (consult your local theorist before doing this)
* Added "Opacity Factor" so that users can easiy query opacity data without going through SQL 
* Removed opacity from git-lfs (was a bad system and users were having trouble)
* Fixed critical spherical integration bug and added more robust steps for 1d vs. 3d. Also added full tutorial to explain differences here. 
* Added notebook for surface reflectivity

1.0 (2020-2-7)
~~~~~~~~~~~~~~

* Thermal emission added 
* Changed the way the code output is returned to single dictionary. 
* Tutorials to map 3D input onto Gauss/Chebysev Angles 

0.0 (2019-4-19)
~~~~~~~~~~~~~~~

* Reflected light component only 
* added git-lfs opacity database from only 0.3-1 micron 
* made opacity database sqlite to speed up queries 
* tutorials added for initial setup, adding clouds, visualizations, analyzing approximations, and opacity queries
