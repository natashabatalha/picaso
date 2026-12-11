# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Level Fluxes with Toon and Spherical Harmonics Radiative Transfer
#
# PICASO has three radiative transfer methods for reflected light and thermal emission:
#
# - `rt_method='toon'`: the two-stream method of [Toon et al. 1989](https://ui.adsabs.harvard.edu/abs/1989JGR....9416287T/abstract) (Toon89), the default
# - `rt_method='SH', stream=2`: two-term spherical harmonics (SH2)
# - `rt_method='SH', stream=4`: four-term spherical harmonics (SH4)
#
# Rooney et al. 2023 derive the spherical harmonics method for [reflected light](https://arxiv.org/abs/2304.04829) and for [thermal emission](https://arxiv.org/abs/2304.04830), and compare the spectra at the top of the atmosphere with Toon89 (see the tutorials on [reflected light](2_AnalyzingApproximationsReflectedLightSH.py) and [thermal emission](3_AnalyzingApproximationsThermal.py)). A climate model needs more than the spectrum, though: it needs the upward and downward fluxes at every level of the atmosphere, because the net flux through each layer sets whether that layer heats or cools.
#
# All three methods return those level fluxes with the same two settings:
#
# - `case.approx(get_lvl_flux=True)` adds the upward (`flux_plus`) and downward (`flux_minus`) fluxes at every level, and at each layer midpoint (`flux_plus_mdpt`, `flux_minus_mdpt`), to the full output.
# - `case.approx(integrated_energy=True)` makes each value the energy in its wavenumber bin (erg/cm$^2$/s), as the climate code uses them, so that summing over wavenumber gives the total flux at each level.
#
# See the [Level Fluxes tutorial](../I_usefultools/Level_Fluxes.py) for these settings and the geometry each calculation needs. Here we compare the level fluxes from the three methods for a Jupiter-like planet in reflected light and a hot Jupiter in thermal emission, each with and without clouds.
#
# **How each method computes level fluxes.** In reflected light, the level fluxes are the hemispheric fluxes of the two-stream (Toon89, SH2) or four-term (SH4) solution, plus the direct stellar beam going down. In thermal emission, all three methods use the source function technique: the solution gives the scattering source in each layer, and the intensity is integrated exactly along each outgoing angle, up and down. Without scattering there is nothing to approximate, so the three methods give the same level fluxes (PICASO's tests check this). They differ only through how each one treats scattering.

# %%
import numpy as np
from picaso import justdoit as jdi
from picaso import justplotit as jpi

# %% [markdown]
# ## 1. Reflected light: a Jupiter-like planet
#
# We use the Jupiter-like profile and cloud profile from the [reflected light tutorial](2_AnalyzingApproximationsReflectedLightSH.py) (`jdi.jupiter_pt()` and `jdi.jupiter_cld()`). As in the climate code, the starlight falls on a single column at $\mu_0 = 0.5$ (`phase_angle(0, num_gangle=1, num_tangle=1)`), so the downward flux at the top is half the incident stellar flux.

# %%
opa_reflected = jdi.opannection(wave_range=[0.3, 2.5])

jupiter = jdi.inputs()
jupiter.phase_angle(0, num_gangle=1, num_tangle=1)
jupiter.gravity(gravity=25, gravity_unit=jdi.u.Unit('m/(s**2)'))
jupiter.star(opa_reflected, 6000, 0.0122, 4.437, radius=1, radius_unit=jdi.u.Unit('R_sun'),
             semi_major=5.2, semi_major_unit=jdi.u.Unit('au'))
jupiter.atmosphere(filename=jdi.jupiter_pt(), sep=r'\s+')

# %% [markdown]
# ### Using `approx` to request level fluxes from each method
#
# The method is set with `rt_method` (and `stream` for SH), and the level fluxes with `get_lvl_flux` and `integrated_energy`. We also turn off Raman scattering, as the climate code does. The SH methods use their default phase functions (two-term Henyey-Greenstein with Rayleigh scattering throughout).
#
# We compute each method first without clouds, then add the cloud profile and compute them again.

# %%
methods = {'Toon89': dict(rt_method='toon'),
           'SH2': dict(rt_method='SH', stream=2),
           'SH4': dict(rt_method='SH', stream=4)}

reflected = {'clear': {}, 'cloudy': {}}
for name, method in methods.items():
    jupiter.approx(get_lvl_flux=True, integrated_energy=True, raman='none', **method)
    reflected['clear'][name] = jupiter.spectrum(opa_reflected, calculation='reflected', full_output=True)

jupiter.clouds(filename=jdi.jupiter_cld(), sep=r'\s+')
for name, method in methods.items():
    jupiter.approx(get_lvl_flux=True, integrated_energy=True, raman='none', **method)
    reflected['cloudy'][name] = jupiter.spectrum(opa_reflected, calculation='reflected', full_output=True)

# %% [markdown]
# ### Where the level fluxes are stored
#
# The level fluxes are in `full_output['level']`, next to the level pressures. Each one has a value for every level (or layer midpoint) and every wavenumber.

# %%
level = reflected['clear']['Toon89']['full_output']['level']
p_jupiter = level['pressure']
for key, value in level['reflected_fluxes'].items():
    print(key, np.shape(value))

# %% [markdown]
# Since we used `integrated_energy=True`, summing over wavenumber gives the total flux at each level. We divide by the incident flux at the top ($F^{\downarrow}$ at the first level). The fraction of starlight reflected back to space is then $F^{\uparrow}$ at the top, and the fraction absorbed by the atmosphere is the rest.

# %%
down, up = {}, {}
for sky in reflected:
    for name in methods:
        fluxes = reflected[sky][name]['full_output']['level']['reflected_fluxes']
        incident = np.sum(fluxes['flux_minus'][0])
        down[sky, name] = np.sum(fluxes['flux_minus'], axis=-1) / incident
        up[sky, name] = np.sum(fluxes['flux_plus'], axis=-1) / incident
        print(f"{sky:6s} {name:6s} reflected: {up[sky, name][0]:.3f}   absorbed: {1 - up[sky, name][0]:.3f}")

# %% [markdown]
# **Clear atmosphere.** The three methods agree on how much starlight the planet reflects and absorbs to within about 2%: molecular absorption and Rayleigh scattering are both handled well by all three methods.
#
# **Cloudy atmosphere.** The clouds are thick (optical depth up to ~30 per layer) and scatter strongly forward (median asymmetry $g_0 \approx 0.9$), and that is where the methods differ. Both SH methods reflect more and absorb less than Toon89, and SH4 more so than SH2. Part of the difference is the number of terms (SH2 vs SH4), and part is the phase functions: Toon89 uses a one-term Henyey-Greenstein phase function in its two-stream solution, while the SH methods use the two-term Henyey-Greenstein phase function with Rayleigh scattering throughout (Rooney et al. 2023; see the [reflected light tutorial](2_AnalyzingApproximationsReflectedLightSH.py) for each option).
#
# Here are the downward and upward fluxes at each level of the cloudy atmosphere. `jpi.spectrum` plots any set of lines, so we use it with pressure on the y axis.

# %%
names = list(methods)
# one color per method: Toon89 black, SH2 orange, SH4 blue
colors = ['black', '#E69F00', '#0072B2']
# for the comparisons: SH2 orange and SH4 blue, lighter without clouds and darker with clouds
compare_colors = ['#E69F00', '#56B4E9', '#D55E00', '#0072B2']

jpi.spectrum([down['cloudy', n] for n in names] + [up['cloudy', n] for n in names],
             [p_jupiter] * 6, wno_to_micron=False, palette=colors * 2,
             legend=[f'{n} down' for n in names] + [f'{n} up' for n in names],
             x_axis_label='Flux / incident flux', y_axis_label='Pressure (bar)',
             y_axis_type='log', y_range=[p_jupiter.max(), p_jupiter.min()],
             title='Jupiter-like, cloudy: reflected light', width=800, height=500, backend='plotly')

# %% [markdown]
# For reflected light the net flux is the downward minus the upward flux, $F_{\rm net} = F^{\downarrow} - F^{\uparrow}$: the starlight that has not yet been absorbed or reflected back to space. At the top it is the starlight the planet absorbs, and it drops to zero at depth once all of it has been absorbed. Each layer absorbs the drop in $F_{\rm net}$ across it, which heats that layer.
#
# Since $F_{\rm net}$ goes to zero at depth, we compare the SH net flux with Toon89 as a plain difference, in percent of the incident flux.

# %%
net = {key: down[key] - up[key] for key in down}
compare = [(sky, n) for sky in reflected for n in ['SH2', 'SH4']]

jpi.spectrum([100 * (net[sky, n] - net[sky, 'Toon89']) for sky, n in compare],
             [p_jupiter] * len(compare), wno_to_micron=False,
             legend=[f'{n}, {sky}' for sky, n in compare], palette=compare_colors,
             x_axis_label='Net flux minus Toon89 (% of incident flux)', y_axis_label='Pressure (bar)',
             y_axis_type='log', y_range=[p_jupiter.max(), p_jupiter.min()],
             title='Jupiter-like: SH vs Toon89', width=800, height=500, backend='plotly')

# %% [markdown]
# Without clouds the differences stay small at every level. With clouds, the SH methods leave less starlight to be absorbed below the cloud top, so a climate model would heat the cloudy layers less with SH than with Toon89.

# %% [markdown]
# ## 2. Thermal emission: a hot Jupiter
#
# For thermal emission we use the hot Jupiter profile and cloud profile (`jdi.HJ_pt()` and `jdi.HJ_cld()`), with the usual Gauss angles across the disk (`phase_angle(0)`), as the climate code does for thermal emission.

# %%
opa_thermal = jdi.opannection(wave_range=[0.6, 15])

hot_jupiter = jdi.inputs()
hot_jupiter.phase_angle(0)
hot_jupiter.gravity(gravity=10, gravity_unit=jdi.u.Unit('m/(s**2)'))
hot_jupiter.star(opa_thermal, 6000, 0.0122, 4.437, radius=1, radius_unit=jdi.u.Unit('R_sun'),
                 semi_major=0.05, semi_major_unit=jdi.u.Unit('au'))
hot_jupiter.atmosphere(filename=jdi.HJ_pt(), sep=r'\s+')

thermal = {'clear': {}, 'cloudy': {}}
for name, method in methods.items():
    hot_jupiter.approx(get_lvl_flux=True, integrated_energy=True, **method)
    thermal['clear'][name] = hot_jupiter.spectrum(opa_thermal, calculation='thermal', full_output=True)

hot_jupiter.clouds(filename=jdi.HJ_cld(), sep=r'\s+')
for name, method in methods.items():
    hot_jupiter.approx(get_lvl_flux=True, integrated_energy=True, **method)
    thermal['cloudy'][name] = hot_jupiter.spectrum(opa_thermal, calculation='thermal', full_output=True)

# %% [markdown]
# The thermal level fluxes are stored under `thermal_fluxes`. For thermal emission the net flux is the upward minus the downward flux, $F_{\rm net} = F^{\uparrow} - F^{\downarrow}$: the thermal energy the atmosphere loses through each level. At the top it is the emitted flux. Again we sum over wavenumber, over the wavelength range of the opacities.

# %%
p_hot_jupiter = thermal['clear']['Toon89']['full_output']['level']['pressure']

down, up = {}, {}
for sky in thermal:
    for name in methods:
        fluxes = thermal[sky][name]['full_output']['level']['thermal_fluxes']
        down[sky, name] = np.sum(fluxes['flux_minus'], axis=-1)
        up[sky, name] = np.sum(fluxes['flux_plus'], axis=-1)
net = {key: up[key] - down[key] for key in up}

for sky in thermal:
    for name in methods:
        largest = 100 * np.max(np.abs(net[sky, name] / net[sky, 'Toon89'] - 1))
        print(f"{sky:6s} {name:6s} emitted: {net[sky, name][0]:.4e} erg/cm2/s   "
              f"largest difference from Toon89: {largest:.2f}%")

# %% [markdown]
# **Clear atmosphere.** In the infrared a clear hot Jupiter barely scatters, so the three methods agree to better than 0.1% at every level, as they should without scattering.
#
# **Cloudy atmosphere.** The clouds scatter thermal radiation, and the methods now differ: SH2 and SH4 emit about 5% more than Toon89 at the top, and the net flux differs by up to about 20% at some levels inside the cloud. SH2 and SH4 are close to each other here. For Toon89, the scattering source in its source function technique comes from a hemispheric mean two-stream solution, while the SH methods use the moments of their own solution (Rooney et al. 2023, thermal emission).
#
# Here are the downward and upward fluxes of the cloudy hot Jupiter:

# %%
jpi.spectrum([down['cloudy', n] for n in names] + [up['cloudy', n] for n in names],
             [p_hot_jupiter] * 6, wno_to_micron=False, palette=colors * 2,
             legend=[f'{n} down' for n in names] + [f'{n} up' for n in names],
             x_axis_label='Flux (erg/cm2/s)', y_axis_label='Pressure (bar)', x_axis_type='log',
             y_axis_type='log', y_range=[p_hot_jupiter.max(), p_hot_jupiter.min()],
             title='Hot Jupiter, cloudy: thermal emission', width=800, height=500, backend='plotly')

# %% [markdown]
# and the SH net flux relative to Toon89, with and without clouds:

# %%
compare = [(sky, n) for sky in thermal for n in ['SH2', 'SH4']]

jpi.spectrum([100 * (net[sky, n] / net[sky, 'Toon89'] - 1) for sky, n in compare],
             [p_hot_jupiter] * len(compare), wno_to_micron=False,
             legend=[f'{n}, {sky}' for sky, n in compare], palette=compare_colors,
             x_axis_label='Net flux relative to Toon89 (%)', y_axis_label='Pressure (bar)',
             y_axis_type='log', y_range=[p_hot_jupiter.max(), p_hot_jupiter.min()],
             title='Hot Jupiter: SH vs Toon89', width=800, height=500, backend='plotly')

# %% [markdown]
# Since a climate model sets each layer's temperature from the net flux, these differences matter most for cloudy atmospheres.
#
# ## Summary
#
# - `get_lvl_flux=True` and `integrated_energy=True` work for all three methods: `rt_method='toon'`, and `rt_method='SH'` with `stream=2` or `stream=4`.
# - Without scattering, the three methods give the same level fluxes.
# - With scattering clouds the methods differ, in reflected light and in thermal emission, both at the top of the atmosphere and in the net flux at each level, which heats or cools each layer in a climate calculation.
