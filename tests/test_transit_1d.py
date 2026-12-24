import numpy as np

from picaso.atmsetup import ATMSETUP
from picaso.fluxes import get_transit_1d


def test_opaque_transit_depth_is_independent_of_reference_pressure():
    pressure = np.array([0.001, 0.01, 0.011, 1.0])
    gravity, temperature, molecular_weight = 980.0, 300.0, 28.0
    planet_radius, star_radius = 6.3781e8, 6.957e10
    atmosphere = ATMSETUP(
        {
            "disco": {
                "longitude": [0.0],
                "latitude": [0.0],
                "num_gangle": 1,
                "num_tangle": 1,
            }
        }
    )
    atmosphere.c.nlevel = len(pressure)
    atmosphere.planet.gravity = gravity
    atmosphere.level.update(
        pressure=pressure * 1e6,
        temperature=np.full(len(pressure), temperature),
        mmw=np.full(len(pressure), molecular_weight),
    )
    scale_height = (
        atmosphere.c.k_b * temperature / (molecular_weight * atmosphere.c.amu * gravity)
    )
    radii = planet_radius + scale_height * np.log(pressure[-1] / pressure)
    observed_depths = []

    for reference_index in (3, 2, 1, 0):
        atmosphere.planet.radius = radii[reference_index]
        atmosphere.get_altitude(
            p_reference=pressure[reference_index], constant_gravity=True
        )
        np.testing.assert_allclose(atmosphere.level["z"], radii, rtol=1e-14)
        np.testing.assert_allclose(
            atmosphere.level["dz"][1:], radii[:-1] - radii[1:], rtol=1e-14
        )
        observed_depths.append(
            get_transit_1d(
                atmosphere.level["z"],
                atmosphere.level["dz"],
                len(pressure),
                1,
                star_radius,
                np.full(len(pressure) - 1, molecular_weight),
                atmosphere.c.k_b,
                atmosphere.c.amu,
                atmosphere.level["pressure"],
                atmosphere.level["temperature"],
                np.diff(atmosphere.level["pressure"]) / gravity,
                np.full((len(pressure) - 1, 1), 1e6),
            )[0]
        )

    np.testing.assert_allclose(observed_depths, observed_depths[0], rtol=1e-12)
