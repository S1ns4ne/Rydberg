import numpy as np
import pytest
from scipy.integrate import simpson
from rydberg import numerov_u, R_analytic

CASES = [(1, 0), (2, 0), (2, 1), (3, 2), (10, 3), (30, 1), (60, 2)]


@pytest.mark.parametrize("n,l", CASES)
def test_norm(n, l):
    r, u = numerov_u(n, l)
    assert abs(simpson(u**2, x=r) - 1) < 1e-6


@pytest.mark.parametrize("n,l", CASES)
def test_matches_analytic(n, l):
    r, u = numerov_u(n, l)
    assert np.max(np.abs(u - r * R_analytic(n, l, r))) < 1e-5


@pytest.mark.parametrize("n,l", CASES)
def test_nodes(n, l):
    r, u = numerov_u(n, l)
    nodes = np.sum(np.diff(np.sign(u[np.abs(u) > 1e-8])) != 0)
    assert nodes == n - l - 1


@pytest.mark.parametrize("n,l", CASES)
def test_mean_radius(n, l):
    r, u = numerov_u(n, l)
    assert abs(simpson(r * u**2, x=r) - (3 * n**2 - l * (l + 1)) / 2) < 1e-3


def test_orthogonality_2s_3s():
    r, u2 = numerov_u(2, 0)
    _, u3 = numerov_u(3, 0)
    m = min(len(u2), len(u3))
    assert abs(simpson(u2[:m] * u3[:m], x=r[:m])) < 1e-5


def test_bad_l():
    with pytest.raises(ValueError):
        numerov_u(3, 3)
