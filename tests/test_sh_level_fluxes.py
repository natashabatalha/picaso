"""
Level fluxes (get_lvl_flux) from the spherical harmonics methods (Rooney et al. 2023; get_reflected_SH and
get_thermal_SH, 2 and 4 streams) against Toon et al. (1989) (get_reflected_1d, get_thermal_1d).

With no scattering there is nothing for the methods to approximate, so Toon, SH2 and SH4 must give the
same level fluxes:
- reflected light: the direct stellar beam going down, nothing coming up
- thermal emission: the formal solution of the transfer equation along each angle, which all three
  integrate exactly for a blackbody that is linear in optical depth within each layer

All inputs are synthetic (no opacity data).
"""
import numpy as np
import pytest

from picaso.disco import compress_thermal, compute_disco, get_angles_1d
from picaso.fluxes import get_reflected_SH, get_thermal_1d, get_thermal_SH
from picaso.fluxes_noalloc import get_reflected_1d

TTHG = (1., -1., 2., -0.5, 1.)  # default two-term HG parameters from reference/config.json
SH_FORMS = (0, 0, 0, 1, 1, 1)  # SH defaults from reference/config.json
METHODS = ['toon', 2, 4]  # Toon two-stream, SH 2-stream, SH 4-stream
W0_ABSORBING = 1e-6  # Toon's coefficients are 0/0 at exactly w0 = 0
KEYS = ['flux_minus', 'flux_plus', 'flux_minus_mdpt', 'flux_plus_mdpt']

WNO = np.array([500., 1000., 2000., 4000.])
NLAYER = 40
TEMPERATURE = np.linspace(600, 1800, NLAYER + 1)  # not isothermal, so the layers' slopes matter
PRESSURE = np.logspace(1, 7, NLAYER + 1)
DTAU_PROFILE = np.logspace(-5, 1.5, NLAYER)  # optically thin at the top, thick at the bottom


def geometry(phase=0.0):
    gangle, gweight, tangle, tweight = get_angles_1d(6)
    ubar0, ubar1, cos_theta, _, _ = compute_disco(len(gangle), len(tangle), gangle, tangle, phase)
    return ubar0, ubar1, cos_theta, gweight, tweight


def column(w0, cosb=0.0):
    nwno = len(WNO)
    dtau = np.repeat(DTAU_PROFILE[:, np.newaxis], nwno, axis=1)
    tau = np.vstack([np.zeros(nwno), np.cumsum(dtau, axis=0)])
    return dtau, tau, np.full_like(dtau, w0), np.full_like(dtau, cosb)


def thermal_level_fluxes(method, w0, cosb=0.0, integrated_energy=False):
    nwno, nlevel = len(WNO), NLAYER + 1
    _, ubar1, _, gweight, tweight = geometry()
    dtau, tau, w0, cosb = column(w0, cosb)
    surf, dwno = np.zeros(nwno), np.full(nwno, 10.)
    if method == 'toon':
        flux, lvl = get_thermal_1d(nlevel, WNO, nwno, *ubar1.shape, TEMPERATURE, dtau, w0, cosb, PRESSURE, ubar1,
                                   surf, 0, dwno, integrated_energy, get_lvl_flux=True)
    else:
        flux, lvl = get_thermal_SH(nlevel, WNO, nwno, *ubar1.shape, TEMPERATURE, dtau, tau, w0, cosb,
                                   dtau, tau, w0, w0, cosb, PRESSURE, ubar1, surf, method, 0,
                                   dwno=dwno, integrated_energy=integrated_energy, get_lvl_flux=True)
    return flux, dict(zip(KEYS, lvl)), gweight, tweight


def reflected_level_fluxes(method, w0, phase=0.0):
    nwno, nlevel = len(WNO), NLAYER + 1
    ubar0, ubar1, cos_theta, _, _ = geometry(phase)
    dtau, tau, w0, cosb = column(w0)
    ftau_cld, ftau_ray, gcos2 = np.ones_like(w0), np.zeros_like(w0), np.zeros_like(w0)
    F0PI, surf = np.ones(nwno), np.zeros(nwno)
    if method == 'toon':
        _, lvl = get_reflected_1d(nlevel, WNO, nwno, *ubar0.shape, dtau, tau, w0, cosb, gcos2, ftau_cld, ftau_ray,
                                  dtau, tau, w0, cosb, surf, ubar0, ubar1, cos_theta, F0PI, 3, 0, *TTHG,
                                  get_toa_intensity=0, get_lvl_flux=1, toon_coefficients=0, b_top=0.)
    else:
        _, lvl = get_reflected_SH(nlevel, nwno, *ubar0.shape, dtau, tau, w0, cosb, ftau_cld, ftau_ray,
                                  np.zeros_like(w0), dtau, tau, w0, cosb, surf, ubar0, ubar1, cos_theta, F0PI,
                                  *SH_FORMS, *TTHG, method, b_top=0, single_form=0,
                                  get_toa_intensity=0, get_lvl_flux=1)
    return dict(zip(KEYS, [np.asarray(x) for x in lvl])), ubar0, tau, F0PI


# ----------------------------------------------------------------------------------------------
# Thermal emission
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('integrated_energy', [False, True])
def test_thermal_level_fluxes_agree_without_scattering(integrated_energy):
    """Up and down, at every level and midpoint and for every angle, Toon = SH2 = SH4."""
    fluxes = {m: thermal_level_fluxes(m, W0_ABSORBING, integrated_energy=integrated_energy)[1] for m in METHODS}
    for key in KEYS:
        rows = slice(None) if 'mdpt' not in key else slice(0, NLAYER)  # midpoints fill the first nlayer rows
        toon = fluxes['toon'][key][:, :, rows, :]
        assert np.all(toon[:, :, 1:] > 0)
        for stream in [2, 4]:
            # rtol allows for the token w0 = 1e-6 scattering, which the methods treat differently
            np.testing.assert_allclose(fluxes[stream][key][:, :, rows, :], toon, rtol=2e-5, err_msg=f'{key} SH{stream}')


def test_integrated_energy_only_changes_the_blackbody():
    """Without scattering, the bin-integrated and monochromatic level fluxes differ only through the
    blackbody, so the two agree where the blackbody barely changes across a 10 cm-1 bin."""
    for stream in [2, 4]:
        mono = thermal_level_fluxes(stream, W0_ABSORBING)[1]['flux_plus']
        integ = thermal_level_fluxes(stream, W0_ABSORBING, integrated_energy=True)[1]['flux_plus']
        # per unit wavelength vs per unit wavenumber: F_lambda = F_nu * wno^2
        np.testing.assert_allclose(integ * WNO**2, mono, rtol=2e-3)


@pytest.mark.parametrize('stream', [2, 4])
@pytest.mark.parametrize('w0, cosb', [(W0_ABSORBING, 0.), (0.5, 0.), (0.9, 0.5)])
def test_sh_thermal_top_level_flux_is_the_spectrum(stream, w0, cosb):
    """The upward level flux at the top is the same source-function integral as the spectrum's flux at
    the top, also with scattering, and get_lvl_flux does not change the spectrum."""
    flux, lvl, _, _ = thermal_level_fluxes(stream, w0, cosb)
    np.testing.assert_allclose(lvl['flux_plus'][:, :, 0, :], flux, rtol=1e-10)
    nwno, nlevel = len(WNO), NLAYER + 1
    _, ubar1, _, _, _ = geometry()
    dtau, tau, w0_, cosb_ = column(w0, cosb)
    flux_only, empty = get_thermal_SH(nlevel, WNO, nwno, *ubar1.shape, TEMPERATURE, dtau, tau, w0_, cosb_,
                                      dtau, tau, w0_, w0_, cosb_, PRESSURE, ubar1, np.zeros(nwno), stream, 0)
    np.testing.assert_array_equal(flux_only, flux)
    assert all(x.size == 0 for x in empty)


@pytest.mark.parametrize('stream', [2, 4])
def test_sh_thermal_midpoints_lie_between_levels(stream):
    """In a profile that warms with depth, the upward flux at a layer midpoint lies between the upward
    fluxes at the levels above and below it (disk-integrated)."""
    _, lvl, gweight, tweight = thermal_level_fluxes(stream, 0.5)
    up = compress_thermal(len(WNO), lvl['flux_plus'], gweight, tweight)
    mid = compress_thermal(len(WNO), lvl['flux_plus_mdpt'], gweight, tweight)[:NLAYER]
    assert np.all(mid >= up[:-1] * (1 - 1e-10)) and np.all(mid <= up[1:] * (1 + 1e-10))


# ----------------------------------------------------------------------------------------------
# Reflected light
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('phase', [0.0, np.pi / 3])
def test_reflected_level_fluxes_without_scattering_are_the_direct_beam(method, phase):
    """Down: mu0 F0PI exp(-tau/mu0) at levels and midpoints. Up: nothing."""
    lvl, ubar0, tau, F0PI = reflected_level_fluxes(method, W0_ABSORBING, phase)
    mu0 = ubar0[:, :, np.newaxis, np.newaxis]
    taumid = 0.5 * (tau[:-1] + tau[1:])
    direct = mu0 * F0PI * np.exp(-tau / mu0)
    direct_mid = mu0 * F0PI * np.exp(-taumid / mu0)
    # atol: the diffuse terms are at the 1e-6 (w0) level, and deep down only roundoff is left
    np.testing.assert_allclose(lvl['flux_minus'], direct, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lvl['flux_minus_mdpt'][:, :, :NLAYER], direct_mid, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lvl['flux_plus'], 0, atol=1e-6)
    np.testing.assert_allclose(lvl['flux_plus_mdpt'], 0, atol=1e-6)


def test_reflected_level_fluxes_agree_without_scattering():
    fluxes = {m: reflected_level_fluxes(m, W0_ABSORBING)[0] for m in METHODS}
    for key in KEYS:
        for stream in [2, 4]:
            np.testing.assert_allclose(fluxes[stream][key], fluxes['toon'][key], rtol=1e-5, atol=1e-6,
                                       err_msg=f'{key} SH{stream}')


@pytest.mark.parametrize('stream', [2, 4])
def test_sh_reflected_conservative_scattering_conserves_energy(stream):
    """With no absorption and a black lower boundary, the net downward flux (direct beam included) is the
    same at every level and midpoint: whatever is not reflected leaves through the bottom."""
    lvl, _, _, _ = reflected_level_fluxes(stream, 1 - 1e-10)
    net = lvl['flux_minus'] - lvl['flux_plus']
    net_mid = (lvl['flux_minus_mdpt'] - lvl['flux_plus_mdpt'])[:, :, :NLAYER]
    bottom = net[:, :, -1:, :]
    assert np.all(bottom > 1e-3)  # a real amount of light reaches the bottom
    np.testing.assert_allclose(net, np.broadcast_to(bottom, net.shape), rtol=1e-5)
    np.testing.assert_allclose(net_mid, np.broadcast_to(bottom, net_mid.shape), rtol=1e-5)
