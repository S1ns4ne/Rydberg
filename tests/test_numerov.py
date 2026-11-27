"""Ускоренные (numba) циклы Нумерова дают то же, что чистый Python."""
import numpy as np
import pytest
from rydberg import _numerov, wavefunction, continuum
from rydberg.radial import radial_integral

needs_numba = pytest.mark.skipif(not _numerov.USE_NUMBA, reason="numba не установлен")


@needs_numba
@pytest.mark.parametrize("n,l", [(1, 0), (2, 1), (10, 3), (30, 0), (30, 7), (80, 2)])
def test_bound_numba_equals_python(monkeypatch, n, l):
    x, u_fast = wavefunction.numerov_xu(n, l)
    monkeypatch.setattr(wavefunction, "inward", _numerov.inward_py)
    x2, u_py = wavefunction.numerov_xu(n, l)
    assert np.array_equal(x, x2)
    assert np.allclose(u_fast, u_py, rtol=0, atol=1e-13)


@needs_numba
@pytest.mark.parametrize("E,l", [(1e-7, 1), (1e-3, 0), (2e-2, 4)])
def test_continuum_numba_equals_python(monkeypatch, E, l):
    x = wavefunction.H_DEFAULT * np.arange(1, 4001)
    u_fast = continuum.continuum_u(E, l, x)
    monkeypatch.setattr(continuum, "outward", _numerov.outward_py)
    u_py = continuum.continuum_u(E, l, x)
    assert np.allclose(u_fast, u_py, rtol=1e-12, atol=0)


def test_python_fallback_kernel_matches_analytic():
    # чистый Python (без numba) по-прежнему даёт правильный радиальный интеграл
    x = wavefunction.x_grid(2)
    r = x**2
    E, l, h = -0.125, 1, wavefunction.H_DEFAULT
    f = 1 + h**2 * (4 * r * (2 * E + 2 / r - l * (l + 1) / r**2) - 3 / (4 * r)) / 12
    y = np.zeros_like(x)
    y[-2] = 1e-10
    _numerov.inward_py(f, x, r, y, l, 4 - 2 * np.sqrt(2))
    u = np.sqrt(x) * y
    u /= np.sqrt(np.sum(u**2 * 2 * x) * h)
    exact = 0.5 / np.sqrt(6) * r**2 * np.exp(-x**2 / 2) / np.sqrt(1)  # u_2p = r R_21
    exact /= np.sqrt(np.sum(exact**2 * 2 * x) * h)
    assert np.max(np.abs(u - exact)) < 1e-4
    assert abs(abs(radial_integral(1, 0, 2, 1)) - 128 * np.sqrt(6) / 243) < 1e-8


@needs_numba
@pytest.mark.parametrize("n,l,j2,kind", [(5, 0, 1, "model"), (5, 1, 3, "model"), (4, 2, 5, "model"),
                                         (30, 0, 1, "model"), (30, 1, 3, "coulomb"),
                                         (60, 3, 7, "model"), (80, 2, 5, "coulomb")])
def test_alkali_inward_cut_numba_equals_python(monkeypatch, n, l, j2, kind):
    # рубидий: обрыв у остова (_numerov.inward_cut), numba и чистый Python побитно одинаковы
    from rydberg import alkali
    x, u_fast = alkali.numerov_alkali(n, l, j2, kind)
    monkeypatch.setattr(alkali, "inward_cut", _numerov.inward_cut_py)
    x2, u_py = alkali.numerov_alkali(n, l, j2, kind)
    assert np.array_equal(x, x2) and np.array_equal(u_fast, u_py)
