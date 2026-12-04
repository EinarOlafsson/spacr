import numpy as np
import pytest

from spacr import ops_clusters as oc


@pytest.mark.parametrize("n", [4, 7, 10])
def test_p_is_never_below_the_exact_minimum(n):
    d = np.full(n, 12345.678901234)
    assert oc.signflip_exact(d) == pytest.approx(2.0 / 2 ** n, rel=0, abs=1e-15)
    assert oc.signflip_exact(d, one_sided=True) == pytest.approx(1.0 / 2 ** n, rel=0, abs=1e-15)


def test_float32_rounding_no_longer_gives_zero():
    rng = np.random.default_rng(3)
    for scale in (1e3, 1e5, 1e7):
        d = np.abs(rng.normal(scale, scale / 10, 8)) + 0.123456789
        assert oc.signflip_exact(d) >= 2.0 / 2 ** 8
        assert oc.signflip_exact(d, one_sided=True) >= 1.0 / 2 ** 8


def test_ordinary_cases_unchanged():
    d = np.array([1.0, -0.5, 2.0, 0.25, -1.0])
    import itertools
    means = np.array([np.mean(np.array(s) * d) for s in itertools.product([1, -1], repeat=5)])
    assert oc.signflip_exact(d) == np.mean(np.abs(means) >= abs(d.mean()) - 1e-12)
    assert oc.signflip_exact(np.zeros(5)) == 1.0
