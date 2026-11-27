import numpy as np
import pytest
from rydberg import dipole_element, dipole_squared_summed, radial_integral


def test_z_1s_2p_exact():
    # точное значение для водорода: <2p,m=0| z |1s> = 128*sqrt(2)/243
    assert abs(abs(dipole_element(1, 0, 0, 2, 1, 0, 0)) - 128 * np.sqrt(2) / 243) < 1e-4


def test_forbidden_is_zero():
    assert dipole_element(1, 0, 0, 2, 1, 1, 0) == 0.0     # m2 != m1 + q
    assert dipole_element(1, 0, 0, 3, 2, 0, 0) == 0.0     # l2 - l1 = 2


@pytest.mark.parametrize("n1,l1,n2,l2", [(1, 0, 2, 1), (2, 1, 3, 2), (3, 2, 2, 1), (10, 3, 11, 4)])
def test_sum_over_m_equals_radial_formula(n1, l1, n2, l2):
    R = radial_integral(n1, l1, n2, l2)
    expected = R**2 * max(l1, l2) / (2 * l1 + 1)
    assert abs(dipole_squared_summed(n1, l1, n2, l2) - expected) / expected < 1e-10


def test_sum_independent_of_m1():
    # изотропность: суммарная сила переходов одинакова для всех m1
    sums = [sum(dipole_element(3, 2, m1, 4, 3, m1 + q, q) ** 2 for q in (-1, 0, 1))
            for m1 in range(-2, 3)]
    assert np.ptp(sums) < 1e-8 * max(sums)