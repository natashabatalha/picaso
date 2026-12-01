# ---
# jupyter:
#   jupytext:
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
# # What do I reference?
#
# PICASO keeps track of the papers behind each part of your model, so you can see what to cite for the model you actually ran. There are two kinds of references:
#
# 1. **Methods**: the papers behind the functions your model used, e.g. the radiative transfer for reflected light (Toon et al. 1989, Batalha et al. 2019) or the Virga cloud model (Batalha et al. 2026).
# 2. **Opacities**: the line lists behind the molecules in your model, e.g. H2O from Polyansky et al. 2018.
#
# This notebook shows you how to:
#
# - see the references for a model you ran, as a table of feature → function → paper → DOI
# - write them to a `.bib` file
# - get the references saved with your model file
# - get the references for a driver (TOML) run before running it
# - look up the papers for any PICASO function

# %%
import xarray as xr
from picaso import justdoit as jdi
import picaso.references as pref

# %% [markdown]
# ## References for a model you ran
#
# Let's set up a quick model so that we can see how the references work.

# %%
opa = jdi.opannection(wave_range=[0.3,1]) #lets just use all defaults
case = jdi.inputs()
case.phase_angle(0) #radians
case.gravity(gravity=25, gravity_unit=jdi.u.Unit('m/(s**2)')) #any astropy units available
case.star(opa, 5000,0,4.0) #opacity db, pysynphot database, temp, metallicity, logg
case.atmosphere(filename=jdi.jupiter_pt(), sep=r'\s+')
df = case.spectrum(opa, calculation='reflected', full_output=True)

# %% [markdown]
# `output_xarray` saves your model as an xarray (see the [model storage tutorial](https://natashabatalha.github.io/picaso/notebooks/I_usefultools/ModelStorage.html)). Add `get_method_references=True` and `get_opa_references=True` to save the references with it, then show them with `display_references`.

# %%
ds = jdi.output_xarray(df, case, get_method_references=True, get_opa_references=True)
refs = jdi.display_references(ds)
refs

# %% [markdown]
# The **Methods** table lists each feature of your model, the PICASO function that computed it, and the papers to cite for it. The **Opacity line lists** table lists the line lists for each molecule (and the collision-induced absorption pairs they imply).
#
# You can show one of the two tables at a time:

# %%
jdi.display_references(ds, show='methods')

# %% [markdown]
# ## Write a `.bib` file
#
# `to_bib` writes every paper in the table once. It returns any DOI that is not in your copy of the reference data (for example if your reference data is older than your PICASO code), so that you can add those by hand from https://doi.org/.

# %%
missing = refs.to_bib('picaso_references.bib')
missing

# %% [markdown]
# The table is also available as a `pandas.DataFrame` and as a list of DOIs:

# %%
refs.table.head()

# %%
refs.dois[0:3]

# %% [markdown]
# ## References are saved with your model
#
# Because the references are in the xarray attributes, a saved model file keeps them. Anyone you share the file with can see what to cite.

# %%
ds = jdi.output_xarray(df, case, get_method_references=True, get_opa_references=True,
                       savefile='model_with_references.nc')
reloaded = xr.load_dataset('model_with_references.nc')
jdi.display_references(reloaded, show='methods')

# %% [markdown]
# ## Without making an xarray
#
# You can also pass the `inputs` class you ran (`case` here). This shows the methods your model has used so far.

# %%
jdi.display_references(case)

# %% [markdown]
# ## References for a driver run
#
# If you run PICASO from a driver TOML file (see the [driver tutorial](https://natashabatalha.github.io/picaso/notebooks/J_driver&retrievals/1_Driver_Tutorial.html)), you can see the papers for the temperature, chemistry and cloud parameterizations in it before running anything.

# %%
import picaso.driver as go
config = go.load_template_config()
config['temperature']['profile'] = 'zj23'
go.display_references(driver_dict=config)

# %% [markdown]
# ## A LaTeX table of opacities
#
# For your paper, `References.get_opa` makes a LaTeX table of the line lists for the molecules in your model, and the `.bib` entries for it.

# %%
opa_refs = pref.References()
opa_latex, bibdb = opa_refs.get_opa(full_output=df['full_output'])
print(opa_latex)

# %%
pref.create_bib(bibdb, 'opacities.bib')

# %% [markdown]
# Or for a list of molecules:

# %%
opa_latex, bibdb = opa_refs.get_opa(molecules=['H2O','CO2'])
print(opa_latex)

# %% [markdown]
# ## Look up the papers for any PICASO function
#
# Every function that implements a published method is tagged with its papers using the `@cite` decorator. You can look one up by name:

# %%
pref.get_citations('picaso.justdoit.inputs.virga'), pref.get_feature('picaso.justdoit.inputs.virga')

# %% [markdown]
# Or see everything PICASO cites:

# %%
everything = pref.ReferenceTable(pref.method_references(sorted(pref.all_citations())))
everything

# %% [markdown]
# ## For developers: cite your new function
#
# If you add a function that implements a published method, tag it with `@cite`. `feature` is the label shown in the tables above, written as "Category (variant)":
#
# ```python
# from .references import cite
#
# @cite('10.1051/0004-6361/200913396', feature='P–T profile (Guillot)')
# def guillot_pt(self, ...):
#     ...
# ```
#
# Then:
#
# 1. add the function and its DOIs to `reference/references/reference_list.json` under `specific_functions`
# 2. add a `.bib` entry for each new DOI to `reference/references/references.bib`
# 3. if it is a setup method on `justdoit.inputs` (like `virga` or `guillot_pt`), add the one line that records its use, e.g. `self.inputs.setdefault('references', {})['picaso.justdoit.inputs.guillot_pt'] = True`
#
# `tests/test_references.py` checks all three.
