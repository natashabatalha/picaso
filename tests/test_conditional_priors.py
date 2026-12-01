import numpy as np
import pytest

from picaso.driver import hypercube


def uniform(low, high, log=False):
    return dict(prior='uniform', uniform_kwargs=dict(min=low, max=high), log=log)


def test_slab_bound_preserves_parameter_order():
    base = 'clouds.cloud1.brewster_mie.slab_kwargs.ptop'
    priors = {'thickness': uniform(0, base + ' + 4'), base: uniform(-4, 4)}
    np.testing.assert_allclose(hypercube([0.5, 0.75], priors), [3, 2])


def test_chained_min_max_and_log_reference():
    priors = {'last': uniform('middle - 1', 'middle + 1e0'),
              'middle': uniform(0, 'first'), 'first': uniform(0, 2, log=True)}
    np.testing.assert_allclose(hypercube([0.5, 0.5, 0.5], priors), [5, 5, 10])


def test_numeric_priors_unchanged():
    np.testing.assert_allclose(hypercube([0, 1], {'a': uniform(-4, 4), 'b': uniform(-3, 2, True)}), [-4, 100])


@pytest.mark.parametrize('priors, message', [
    ({'a': uniform(0, 'missing + 4')}, 'Unknown parameter'),
    ({'a': uniform(0, 'b'), 'b': uniform(0, 'a')}, 'Circular'),
    ({'a': uniform(0, '__import__("os")')}, 'Invalid prior bound'),
    ({'a': uniform(2, 1)}, 'Invalid uniform prior bounds'),
])
def test_bad_bounds(priors, message):
    with pytest.raises(ValueError, match=message):
        hypercube(np.full(len(priors), 0.5), priors)
