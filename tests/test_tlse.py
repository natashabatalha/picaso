"""
Tests for unocculted stellar heterogeneity, inputs.tlse(): the transit light source effect (TLSE)
of Rackham, Apai & Giampapa 2018 (ApJ 853, 122; doi:10.3847/1538-4357/aaa08c).

tlse() multiplies the transit depth by their Eqn. 2,

    epsilon = 1 / (1 - fhet * (1 - S_het / S_phot)),

with S_het and S_phot stellar grid spectra at thet and tphot.

Exact checks: fhet=0 changes nothing, the transit depth is multiplied by exactly Eqn. 2, and epsilon
never exceeds the 1/(1 - fhet) limit of a completely dark heterogeneity.

Benchmark: the spots-only contamination spectra of Rackham et al. 2018 Figure 6 (M0V and M5V, the
PHOENIX cases; M9V used DRIFT-PHOENIX). Their parameters are in Table 1 (Tphot, logg, Tspot =
0.86 Tphot, [Fe/H] = 0) and Table 3 (mean spot covering fraction for a 1% I-band variability). The
expected values were read by eye from a 250 dpi rendering of Figure 6, at wavelengths where the curves
are smooth. Rackham et al. used the PHOENIX-ACES grid (Husser et al. 2013) and stsynphot's 'phoenix'
grid is the older CDBS one, so molecular bands differ a little. PICASO agrees to within ~7% for M0V
and ~18% for M5V, so the tolerance is 25%. The averages over 0.3-5.5 um and M0V-M5V are checked
against the averages quoted in their Table 2 (over M0V-M9V) to 15%.

The stellar grids are too big for git, so everything is skipped when PYSYN_CDBS has no phoenix grid.
"""
import os
import types
import warnings

import numpy as np
import pandas as pd
import pytest

from picaso import justdoit as jdi

pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.path.join(os.environ.get('PYSYN_CDBS', ''), 'grid', 'phoenix')),
    reason='needs the phoenix stellar grid in PYSYN_CDBS (not in git)')

# Rackham et al. 2018 Table 1 (Tphot, logg; Tspot = 0.86 Tphot) and Table 3 (mean fspot, spots only)
RACKHAM_STARS = {
    'M0V': dict(tphot=3800, tspot=3268, logg=4.7, giant=0.011, solar=0.20),
    'M1V': dict(tphot=3600, tspot=3096, logg=4.7, giant=0.011, solar=0.17),
    'M2V': dict(tphot=3400, tspot=2924, logg=4.8, giant=0.011, solar=0.12),
    'M3V': dict(tphot=3250, tspot=2795, logg=4.9, giant=0.010, solar=0.10),
    'M4V': dict(tphot=3100, tspot=2666, logg=5.3, giant=0.008, solar=0.11),
    'M5V': dict(tphot=2800, tspot=2408, logg=5.4, giant=0.010, solar=0.11),
}
# Rackham et al. 2018 Figure 6: relative transit depth change (%) = 100 (epsilon - 1), read by eye
FIGURE6_WAVES = [0.5, 3.0, 4.0, 5.0]  # um
FIGURE6 = {
    ('M0V', 'giant'): [0.85, 0.41, 0.25, 0.25],
    ('M0V', 'solar'): [17.5, 7.9, 4.5, 4.7],
    ('M5V', 'giant'): [0.78, 0.50, 0.24, 0.37],
    ('M5V', 'solar'): [10.0, 6.0, 2.8, 4.6],
}
FIGURE6_TOLERANCE = 0.25
# Rackham et al. 2018 Table 2: average transit depth change (%) over 0.3-5.5 um, all M dwarf types
TABLE2_MEAN = {'giant': 0.4, 'solar': 5.0}
TABLE2_TOLERANCE = 0.15


# =======================================
# EXACT CHECKS (mini opacity db)
# =======================================
def transit_case(opacity, star_temp=4000):
    """A cloud-free isothermal hot Jupiter around a K/M dwarf, with water and CO2 (the mini db's gases)."""
    case = jdi.inputs()
    case.phase_angle(0)
    case.gravity(mass=1, mass_unit=jdi.u.Unit('M_jup'), radius=1.2, radius_unit=jdi.u.Unit('R_jup'))
    case.star(opacity, star_temp, 0.0, 4.5, radius=0.7, radius_unit=jdi.u.Unit('R_sun'))
    pressure = np.logspace(-6, 2, 60)
    case.atmosphere(df=pd.DataFrame({'pressure': pressure, 'temperature': 1000.0, 'H2O': 1e-3,
                                     'CO2': 1e-5, 'H2': 0.84, 'He': 0.159}))
    return case


def depth(case, opacity):
    return case.spectrum(opacity, calculation='transmission')['transit_depth']


def test_no_heterogeneity_leaves_the_transit_depth_unchanged(mini_opacity):
    case = transit_case(mini_opacity)
    true_depth = depth(case, mini_opacity)
    case.tlse(mini_opacity, fhet=0.0, thet=3000)
    np.testing.assert_array_equal(depth(case, mini_opacity), true_depth)
    case.tlse(mini_opacity, fhet=0.3, thet=4000, tphot=4000)
    np.testing.assert_array_equal(depth(case, mini_opacity), true_depth)


@pytest.mark.parametrize('fhet, thet', [(0.1, 3000), (0.3, 3500), (0.05, 4400)])  # spots and faculae
def test_transit_depth_is_multiplied_by_eqn2(mini_opacity, fhet, thet):
    tphot = 4000
    case = transit_case(mini_opacity, star_temp=tphot)
    true_depth = depth(case, mini_opacity)
    case.tlse(mini_opacity, fhet=fhet, thet=thet)

    spectrum = lambda temp: jdi._bin_stellar_spectrum(
        *jdi._grid_stellar_spectrum('phoenix', float(temp), 0.0, 4.5), mini_opacity.wno)
    epsilon = 1 / (1 - fhet * (1 - spectrum(thet) / spectrum(tphot)))
    np.testing.assert_allclose(depth(case, mini_opacity), true_depth * epsilon, rtol=1e-12)
    assert case.inputs['star']['tlse']['tphot'] == tphot  # defaults to the star() temperature


def test_epsilon_never_exceeds_the_dark_spot_limit(mini_opacity):
    case = transit_case(mini_opacity)
    fhet = 0.2
    case.tlse(mini_opacity, fhet=fhet, thet=2300)
    assert np.all(case.inputs['star']['tlse']['epsilon'] <= 1 / (1 - fhet))


def test_star_resets_and_tlse_needs_a_grid_star(mini_opacity, tmp_path):
    case = transit_case(mini_opacity)
    case.tlse(mini_opacity, fhet=0.1, thet=3000)
    case.star(mini_opacity, 4000, 0.0, 4.5, radius=0.7, radius_unit=jdi.u.Unit('R_sun'))
    assert case.inputs['star']['tlse'] is None

    with pytest.raises(ValueError, match='fhet'):
        case.tlse(mini_opacity, fhet=1.0, thet=3000)

    wave = np.linspace(0.3, 6, 500)
    np.savetxt(tmp_path / 'star.txt', np.column_stack([wave, np.ones_like(wave)]))
    case.star(mini_opacity, filename=str(tmp_path / 'star.txt'), w_unit='um', f_unit='erg/(cm2 s um)')
    with pytest.raises(Exception, match='grid'):
        case.tlse(mini_opacity, fhet=0.1, thet=3000)


def test_tlse_is_cited_whenever_it_runs(mini_opacity):
    key = 'picaso.justdoit.inputs.tlse'
    case = transit_case(mini_opacity)
    assert key not in case.inputs['references']
    case.tlse(mini_opacity, fhet=0.0, thet=3000)  # no heterogeneity, but the function ran
    assert case.inputs['references'][key]


def test_output_xarray_round_trip_keeps_tlse(mini_opacity):
    case = transit_case(mini_opacity)
    case.tlse(mini_opacity, fhet=0.1, thet=3000)
    df = case.spectrum(mini_opacity, calculation='transmission', full_output=True)
    ds = jdi.output_xarray(df, case)

    reloaded = jdi.input_xarray(ds, mini_opacity)
    tlse = reloaded.inputs['star']['tlse']
    assert (tlse['fhet'], tlse['thet'], tlse['tphot']) == (0.1, 3000, 4000)
    np.testing.assert_allclose(depth(reloaded, mini_opacity), df['transit_depth'], rtol=1e-6)


# =======================================
# BENCHMARK: Rackham et al. 2018 Figure 6
# =======================================
def contamination_percent(name, kind):
    """(wavelength um, 100 (epsilon - 1)) for a Rackham et al. 2018 star, at R=100 over 0.3-5.5 um."""
    star = RACKHAM_STARS[name]
    # tlse() only uses the opacity class for its wavenumber grid, and the mini db stops at 0.95 um
    wno = np.sort(1e4 / np.geomspace(0.3, 5.5, 3000))
    grid = types.SimpleNamespace(wno=wno)
    case = jdi.inputs()
    case.inputs['star'].update(temp=star['tphot'], metal=0.0, logg=star['logg'], database='phoenix',
                               flux=np.ones_like(wno), filename=None)  # what star() would set
    case.tlse(grid, fhet=star[kind], thet=star['tspot'], tphot=star['tphot'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wno_R100, epsilon = jdi.mean_regrid(wno, case.inputs['star']['tlse']['epsilon'], R=100)
    wave = 1e4 / wno_R100
    order = np.argsort(wave)
    return wave[order], 100 * (epsilon[order] - 1)


@pytest.mark.parametrize('name, kind', list(FIGURE6))
def test_reproduces_rackham_figure6(name, kind):
    wave, percent = contamination_percent(name, kind)
    np.testing.assert_allclose(np.interp(FIGURE6_WAVES, wave, percent), FIGURE6[(name, kind)],
                               rtol=FIGURE6_TOLERANCE)


@pytest.mark.parametrize('kind', ['giant', 'solar'])
def test_reproduces_rackham_table2_average(kind):
    linear = np.linspace(0.3, 5.5, 5000)
    means = []
    for name in RACKHAM_STARS:
        wave, percent = contamination_percent(name, kind)
        means.append(np.mean(np.interp(linear, wave, percent)))
    np.testing.assert_allclose(np.mean(means), TABLE2_MEAN[kind], rtol=TABLE2_TOLERANCE)
