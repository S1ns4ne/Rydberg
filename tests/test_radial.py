import numpy as np
import pytest
from rydberg.radial import radial_integral, oscillator_strength


def test_1s_2p():
    assert abs(radial_integral(1, 0, 2, 1) - 1.2903) < 1e-3


@pytest.mark.parametrize("n,l", [(2, 1), (3, 2), (10, 4), (30, 5)])
def test_same_n_formula(n, l):
    exact = 1.5 * n * np.sqrt(n**2 - l**2)
    assert abs(abs(radial_integral(n, l, n, l - 1)) - exact) / exact < 1e-6


def test_symmetry():
    assert abs(radial_integral(2, 1, 3, 0) - radial_integral(3, 0, 2, 1)) < 1e-10


def test_selection_rule():
    with pytest.raises(ValueError):
        radial_integral(2, 0, 3, 0)


def test_oscillator_strengths_known_values():
    # табличные значения для водорода (поглощение из 1s)
    assert abs(oscillator_strength(1, 0, 2, 1) - 0.4162) < 1e-3
    assert abs(oscillator_strength(1, 0, 3, 1) - 0.0791) < 1e-3


def test_absorption_emission_sign():
    # излучение 2p -> 1s даёт отрицательную f: f(2p->1s) = -(1/3) f(1s->2p)
    f_abs = oscillator_strength(1, 0, 2, 1)
    f_em = oscillator_strength(2, 1, 1, 0)
    assert abs(f_em + f_abs / 3) < 1e-4