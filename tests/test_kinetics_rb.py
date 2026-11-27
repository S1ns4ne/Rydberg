"""Кинетика для рубидия: базис (n, l, j2), те же проверки, что для водорода."""
import numpy as np
import pytest
from rydberg import alkali, atoms
from rydberg.kinetics import populations, rate_matrix, basis, evolve, group_populations, SINKS

START = (10, 0, 1)                         # 10S1/2
BASIS = dict(n_hi=18, l_max=3)             # маленький базис, чтобы тесты шли быстро


@pytest.fixture(scope="module", autouse=True)
def _cache_in_tmp(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RYDBERG_CACHE_DIR", str(tmp_path_factory.mktemp("cache_rb")))
        yield


@pytest.fixture(scope="module")
def warm():
    return {T: rate_matrix(T, atom="Rb", ionization=True, **BASIS) for T in (0, 300)}


def tau_eff(T, start=START, **kw):
    return alkali.decay_rates(*start, T, **kw).tau_eff


def test_basis_rb():
    lev = basis(None, 6, 3, atom="Rb")
    assert (5, 0, 1) in lev and (4, 2, 5) in lev and (4, 3, 7) in lev
    assert (4, 0, 1) not in lev and (4, 1, 1) not in lev and (5, 0, 3) not in lev
    assert all(n >= atoms.n_min(l) for n, l, _ in lev)


def test_labels(warm):
    rm = warm[300]
    assert rm.labels[rm.index(*START)] == "10S1/2" and "4D5/2" in rm.labels
    assert rm.labels[-3:] == list(SINKS) and rm.atom == "Rb" and rm.kind == "model"


def test_columns_sum_to_zero(warm):
    M = warm[300].M
    assert np.max(np.abs(M.sum(axis=0))) < 1e-9 * np.max(np.abs(M))
    assert np.all(M - np.diag(np.diag(M)) >= 0)


@pytest.mark.parametrize("T", [0, 300])
def test_probability_conserved_and_nonnegative(warm, T):
    rm = warm[T]
    tau = tau_eff(T, ionization=True)
    times = np.concatenate([[0], np.geomspace(1e-4, 50, 30) * tau])
    P = evolve(rm.M, rm.index(*START), times)
    assert np.max(np.abs(P.sum(axis=1) - 1)) < 1e-10
    assert np.all(P >= 0)


@pytest.mark.parametrize("kind", ["model", "coulomb"])
@pytest.mark.parametrize("ion,tail", [(True, True), (False, False)])
def test_initial_slope_is_tau_eff(kind, ion, tail):
    _, _, rm = populations(*START[:2], 300, [0], atom="Rb", j2=START[2], kind=kind,
                           ionization=ion, tail=tail, return_matrix=True, **BASIS)
    i = rm.index(*START)
    tau = tau_eff(300, kind=kind, ionization=ion, tail=tail)
    assert abs(-rm.M[i, i] * tau - 1) < 1e-12
    dt = 1e-6 * tau
    P = evolve(rm.M, i, [dt])
    assert abs((1 - P[0, i]) / dt * tau - 1) < 1e-5


def test_short_time_exponential(warm):
    rm = warm[300]
    i = rm.index(*START)
    tau = tau_eff(300, ionization=True)
    t = np.linspace(0, 0.01, 6) * tau
    assert np.max(np.abs(evolve(rm.M, i, t)[:, i] - np.exp(-t / tau))) < 1e-4


def test_zero_temperature_no_upward(warm):
    # у Rb уровни не упорядочены по n: «вверх» — по энергии
    rm = warm[0]
    i = rm.index(*START)
    E = rm.energies()
    P = evolve(rm.M, i, np.array([0.1, 1, 10]) * tau_eff(0))
    up = E > E[i]
    assert up.sum() > 0 and np.all(P[:, :rm.n_levels][:, up] == 0)
    assert np.all(P[:, rm.labels.index("ion")] == 0)
    assert P[-1, rm.index(5, 0, 1)] > 0.5          # основное состояние заселяется


def test_ionization_sink_fills_at_300K(warm):
    rm = warm[300]
    P = evolve(rm.M, rm.index(*START), [10 * tau_eff(300, ionization=True)])
    assert P[0, rm.labels.index("ion")] > 0


def test_groups_sum_to_one(warm):
    rm = warm[300]
    P = evolve(rm.M, rm.index(*START), np.array([0, 0.5, 2]) * tau_eff(300, ionization=True))
    g = group_populations(P, rm, 10, 0, j2=1)
    assert np.allclose(sum(g.values()), 1, atol=1e-10) and g["10S1/2"][0] == 1


def test_rb_requires_j2_and_valid_start():
    with pytest.raises(ValueError):
        populations(10, 0, 300, [0], atom="Rb", ionization=False, **BASIS)
    with pytest.raises(ValueError):
        populations(10, 0, 300, [0], atom="Rb", j2=3, ionization=False, **BASIS)


def test_hydrogen_interface_unchanged():
    P, labels = populations(5, 1, 300, [0, 1e-7], n_hi=10, l_max=3, ionization=False,
                            disk_cache=False)
    assert labels[0] == "1s" and P[0, labels.index("5p")] == 1
