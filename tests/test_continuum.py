"""Проверки континуума (фотоионизация тепловым излучением)."""
import numpy as np
from rydberg.continuum import radial_integral_continuum, ionization_rate
from rydberg.radial import radial_integral, energy


def test_threshold_continuity():
    # |R_E|^2 при E -> 0 совпадает с n'^3 |R_n'|^2 при n' -> inf
    # (экстраполяция по n' = 150, 300 с поправкой ~ 1/n'^2)
    a, b = [m**3 * radial_integral(10, 0, m, 1) ** 2 for m in (150, 300)]
    bound_limit = b + (b - a) / 3                    # A + B/m^2, m = 150, 300
    cont = radial_integral_continuum(10, 0, 1e-7, 1) ** 2
    assert abs(cont / bound_limit - 1) < 3e-3


def test_p2_sum_rule_10d():
    # правило сумм: sum_f w_fi^2 |<f|r|i>|^2 = <p^2> = 1/n^2  (связанные + континуум)
    n, l = 10, 2
    En, s = energy(n), 0.0
    for l2 in (1, 3):
        ang = max(l, l2) / (2 * l + 1)
        nm = 150
        s += sum(ang * (energy(m) - En) ** 2 * radial_integral(n, l, m, l2) ** 2
                 for m in range(l2 + 1, nm + 1) if m != n)
        s += ang * (energy(nm) - En) ** 2 * radial_integral(n, l, nm, l2) ** 2 * nm / 2
        q, wq = np.polynomial.legendre.leggauss(60)  # E = q^2, q in [0, sqrt(2)]
        q, wq = (q + 1) / np.sqrt(2), wq / np.sqrt(2)
        s += sum(w * 2 * qi * ang * (qi**2 - En) ** 2 *
                 radial_integral_continuum(n, l, qi**2, l2) ** 2 for qi, w in zip(q, wq))
    assert abs(s * n**2 - 1) < 2e-3


def test_ionization_positive_and_grows_with_T():
    a, b = ionization_rate(20, 0, 300, n_nodes=24), ionization_rate(20, 0, 600, n_nodes=24)
    assert 0 < a < b


def test_bound_function_not_recomputed(monkeypatch):
    # радиальный интеграл в континуум берёт u_nl из кэша radial._u,
    # а не пересчитывает Нумерова на каждом узле по энергии
    import rydberg.continuum as cont
    import rydberg.radial as rad
    calls = []
    orig = rad.numerov_xu
    monkeypatch.setattr(rad, "numerov_xu", lambda *a: calls.append(a) or orig(*a))
    rad._u.cache_clear()
    vals = [cont.radial_integral_continuum(7, 2, E, 3) for E in (1e-4, 1e-3, 1e-2)]
    assert len(calls) == 1 and all(v != 0 for v in vals)
