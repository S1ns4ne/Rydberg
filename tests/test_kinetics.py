"""Кинетика населённостей: сохранение вероятности, начальный наклон, T = 0."""
import numpy as np
import pytest
from rydberg import radial
from rydberg.kinetics import populations, rate_matrix, basis, evolve, group_populations, SINKS
from rydberg.lifetime import decay_rates

N0, L0 = 10, 1
BASIS = dict(n_lo=1, n_hi=24, l_max=4)     # маленький базис, чтобы тесты шли быстро


@pytest.fixture(scope="module", autouse=True)
def _cache_in_tmp(tmp_path_factory):
    # тесты не пишут кэш в results/ проекта
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RYDBERG_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
        yield


@pytest.fixture(scope="module")
def warm():
    """Матрицы при 300 K (с ионизацией) и 0 K, считаются один раз на модуль."""
    return {T: rate_matrix(T, ionization=True, tail=True, **BASIS) for T in (0, 300)}


def tau_eff(T, **kw):
    return decay_rates(N0, L0, T, **kw).tau_eff


def test_labels_and_shape():
    tau = tau_eff(300)
    P, labels = populations(N0, L0, 300, [0, tau], ionization=False, **BASIS)
    levels = basis(1, 24, 4)
    assert P.shape == (2, len(levels) + 3)
    assert labels[-3:] == list(SINKS) and labels[0] == "1s" and "10p" in labels
    assert P[0, labels.index("10p")] == 1 and P[0].sum() == 1


def test_columns_sum_to_zero(warm):
    M = warm[300].M
    assert np.max(np.abs(M.sum(axis=0))) < 1e-9 * np.max(np.abs(M))
    off = M - np.diag(np.diag(M))
    assert np.all(off >= 0)


@pytest.mark.parametrize("T", [0, 300])
def test_probability_conserved_and_nonnegative(warm, T):
    rm = warm[T]
    tau = tau_eff(T, ionization=True)
    times = np.concatenate([[0], np.geomspace(1e-4, 50, 40) * tau])
    P = evolve(rm.M, rm.index(N0, L0), times)
    assert np.max(np.abs(P.sum(axis=1) - 1)) < 1e-10
    assert np.all(P >= 0)


@pytest.mark.parametrize("ion", [True, False])
@pytest.mark.parametrize("tail", [True, False])
def test_initial_slope_is_tau_eff(ion, tail):
    T = 300
    _, _, rm = populations(N0, L0, T, [0], ionization=ion, tail=tail,
                           return_matrix=True, **BASIS)
    i = rm.index(N0, L0)
    tau = tau_eff(T, ionization=ion, tail=tail)
    # диагональ матрицы = -1/tau_eff ровно (те же переходы, тот же n_max)
    assert abs(-rm.M[i, i] * tau - 1) < 1e-12
    # и численная производная решения
    dt = 1e-6 * tau
    P = evolve(rm.M, i, [dt])
    assert abs((1 - P[0, i]) / dt * tau - 1) < 1e-5


def test_short_time_exponential(warm):
    rm = warm[300]
    i = rm.index(N0, L0)
    tau = tau_eff(300, ionization=True)
    t = np.linspace(0, 0.01, 6) * tau
    P0 = evolve(rm.M, i, t)[:, i]
    assert np.max(np.abs(P0 - np.exp(-t / tau))) < 1e-4


def test_zero_temperature_no_upward(warm):
    rm = warm[0]
    i = rm.index(N0, L0)
    tau = tau_eff(0)
    P = evolve(rm.M, i, np.array([0.1, 1, 10]) * tau)
    for k, (n, l) in enumerate(rm.levels):
        if n > N0 or (n == N0 and l != L0):
            assert np.all(P[:, k] == 0), rm.labels[k]
    # нижние уровни при этом заселяются
    assert P[-1, rm.index(1, 0)] > 0.5


def test_zero_temperature_above_only_via_high_l():
    # при T = 0 сток 'above' заполняется только каскадом в l > l_max
    # (10p -> 9d -> 8f -> 7g -> 6h); если l_max >= n0 - 1, он пуст
    kw = dict(n_lo=1, n_hi=12, ionization=False)
    P, labels = populations(6, 1, 0, [1e-6, 1e-4], l_max=5, **kw)
    assert np.all(P[:, labels.index("above")] == 0)
    P, labels = populations(10, 1, 0, [1e-4], l_max=4, **kw)
    assert P[0, labels.index("above")] > 0


def test_zero_temperature_no_ionization(warm):
    rm = warm[0]
    P = evolve(rm.M, rm.index(N0, L0), [1e-7, 1e-6, 1e-3])
    assert np.all(P[:, rm.labels.index("ion")] == 0)
    assert np.all(rm.M[rm.labels.index("ion")] == 0)


def test_ionization_sink_fills_at_300K(warm):
    rm = warm[300]
    P = evolve(rm.M, rm.index(N0, L0), [10 * tau_eff(300, ionization=True)])
    assert P[0, rm.labels.index("ion")] > 0


def test_expm_agrees_with_bdf(warm):
    rm = warm[300]
    tau = tau_eff(300, ionization=True)
    times = np.array([0.1, 1, 3]) * tau
    a = evolve(rm.M, rm.index(N0, L0), times, method="expm")
    b = evolve(rm.M, rm.index(N0, L0), times, method="BDF")
    assert np.max(np.abs(a - b)) < 1e-6


def test_start_outside_basis():
    with pytest.raises(ValueError):
        populations(10, 5, 300, [0], ionization=False, **BASIS)


def test_disk_cache_gives_same_matrix(tmp_path, monkeypatch):
    monkeypatch.setenv("RYDBERG_CACHE_DIR", str(tmp_path))
    kw = dict(n_lo=1, n_hi=14, l_max=3)
    ref = rate_matrix(300, disk_cache=False, **kw).M
    radial._radial_cached.cache_clear()
    first = rate_matrix(300, **kw).M                   # считает и пишет кэш
    assert (tmp_path / "cache_radial.npz").exists() and (tmp_path / "cache_ion.npz").exists()
    radial._radial_cached.cache_clear()
    second = rate_matrix(300, **kw).M                  # читает кэш
    assert np.array_equal(ref, first) and np.array_equal(ref, second)


def test_groups_sum_to_one(warm):
    rm = warm[300]
    tau = tau_eff(300, ionization=True)
    P = evolve(rm.M, rm.index(N0, L0), np.array([0, 0.5, 2]) * tau)
    g = group_populations(P, rm, N0, L0)
    assert np.allclose(sum(g.values()), 1, atol=1e-10)
    assert g["10p"][0] == 1


def test_uniform_grid_stepping_matches_direct(warm):
    # на равномерной сетке P считается шагами expm(M dt); совпадает с expm(M t) для каждого t
    rm = warm[300]
    i = rm.index(N0, L0)
    tau = tau_eff(300, ionization=True)
    t = np.linspace(0, 5, 51) * tau
    a = evolve(rm.M, i, t)
    b = np.array([evolve(rm.M, i, [x])[0] for x in t])
    assert np.max(np.abs(a - b)) < 1e-12
    assert np.all(a >= 0) and np.max(np.abs(a.sum(axis=1) - 1)) < 1e-10
