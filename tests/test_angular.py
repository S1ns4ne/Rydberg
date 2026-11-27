import numpy as np
import pytest
from rydberg.angular import Y, sphere_integral, angular_element

sph_harm_y = getattr(__import__("scipy.special", fromlist=["x"]), "sph_harm_y", None)
LM = [(l, m) for l in range(0, 5) for m in range(-l, l + 1)]


def test_against_scipy():
    if sph_harm_y is None:
        pytest.skip("в этой версии scipy нет sph_harm_y (нужна >= 1.15)")
    th = np.linspace(0.1, 3.0, 7)[:, None]
    ph = np.linspace(0, 6.0, 9)[None, :]
    for l, m in LM:
        assert np.max(np.abs(Y(l, m, th, ph) - sph_harm_y(l, m, th, ph))) < 1e-12


def test_orthonormality_1_16():
    for l, m in LM:
        for l2, m2 in LM:
            val = sphere_integral(lambda t, p: np.conj(Y(l2, m2, t, p)) * Y(l, m, t, p))
            assert abs(val - (l == l2 and m == m2)) < 1e-12


def test_conjugation_1_17():
    th = np.linspace(0.2, 2.9, 5)[:, None]
    ph = np.linspace(0, 6.0, 7)[None, :]
    for l, m in LM:
        assert np.max(np.abs(np.conj(Y(l, m, th, ph)) - (-1) ** m * Y(l, -m, th, ph))) < 1e-12


def test_Y10_is_cos_theta():
    th = np.linspace(0.1, 3, 5)
    assert np.allclose(Y(1, 0, th, 0.0), np.sqrt(3 / (4 * np.pi)) * np.cos(th))


def test_known_angular_element():
    assert abs(angular_element(1, 0, 0, 0, 0) - 1 / np.sqrt(3)) < 1e-12


def test_selection_rules():
    assert angular_element(1, 1, 0, 0, 0) == 0.0      # m2 != m1 + q
    assert angular_element(2, 0, 0, 0, 0) == 0.0      # l2 - l1 = 2
    assert angular_element(1, 0, 1, 0, 0) == 0.0      # l2 = l1
    assert angular_element(41, 45, 40, 2, 1) == 0.0   # большая разница m (раньше давало ложный ненулевой результат)


@pytest.mark.parametrize("l1,l2", [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)])
def test_sum_over_final_states(l1, l2):
    # sum_{m2,q} |A|^2 = max(l1,l2)/(2 l1 + 1), не зависит от m1
    expected = max(l1, l2) / (2 * l1 + 1)
    for m1 in range(-l1, l1 + 1):
        s = sum(abs(angular_element(l2, m1 + q, l1, m1, q)) ** 2
                for q in (-1, 0, 1) if abs(m1 + q) <= l2)
        assert abs(s - expected) < 1e-12