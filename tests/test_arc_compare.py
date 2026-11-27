"""Эталон для сверки с ARC: точные радиальные интегралы; сама сверка — если ARC установлен."""
import numpy as np
import pytest
from rydberg.arc_compare import radial_integral_exact, MU
from rydberg.radial import radial_integral


def test_exact_1s_2p():
    assert abs(radial_integral_exact(1, 0, 2, 1) - 128 * np.sqrt(6) / 243) < 1e-10


@pytest.mark.parametrize("pair", [(30, 0, 31, 1), (40, 0, 2, 1), (20, 2, 7, 3)])
def test_ours_vs_exact(pair):
    assert abs(radial_integral(*pair) / radial_integral_exact(*pair) - 1) < 1e-6


def test_arc_radial_with_reduced_mass():
    pytest.importorskip("arc")
    from rydberg.arc_compare import arc_radial
    # ARC: R = R_inf / mu; после умножения на mu совпадает с нашим до ~1e-4
    assert abs(arc_radial(30, 0, 31, 1) * MU / abs(radial_integral(30, 0, 31, 1)) - 1) < 1e-4
