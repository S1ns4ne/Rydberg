"""Проверки скоростей переходов и времён жизни водорода."""
import pytest
from rydberg.rates import rate_coefficient, transitions, nbar, MU_H
from rydberg.radial import radial_integral, energy
from rydberg.lifetime import decay_rates, bbr_rate_cooke_gallagher

# NIST ASD / Wiese & Fuhr, J. Phys. Chem. Ref. Data 38, 565 (2009): A, с^-1
NIST_A = [
    ((2, 1, 1, 0), 6.2648e8), ((3, 0, 2, 1), 6.3143e6), ((3, 1, 1, 0), 1.6725e8),
    ((3, 1, 2, 0), 2.2449e7), ((3, 2, 2, 1), 6.4651e7), ((4, 1, 1, 0), 6.8186e7),
    ((4, 1, 2, 0), 9.6680e6), ((4, 1, 3, 0), 3.0650e6), ((4, 1, 3, 2), 3.4751e5),
    ((4, 2, 2, 1), 2.0625e7), ((4, 2, 3, 1), 7.0376e6), ((4, 3, 3, 2), 1.3788e7),
]


@pytest.mark.parametrize("tr,ref", NIST_A)
def test_einstein_A_vs_nist(tr, ref):
    assert abs(rate_coefficient(*tr) / ref - 1) < 2e-4


def test_reduced_mass_matters():
    # без приведённой массы расхождение с NIST 5.4e-4 — тест выше бы это поймал
    a = rate_coefficient(2, 1, 1, 0, mu=1.0)
    assert abs(a / 6.2648e8 - 1) > 5e-4


@pytest.mark.parametrize("n,l,tau_ns", [(2, 1, 1.5962), (3, 2, 15.468), (4, 3, 72.53)])
def test_radiative_lifetimes(n, l, tau_ns):
    assert abs(decay_rates(n, l, 0).tau_0 * 1e9 / tau_ns - 1) < 2e-4


def test_hogan_2016_30s_31p():
    # Hogan, arXiv:1603.04432: |<31p|r|30s>| = 316 a0, W(300 K) = 2436 с^-1 при nbar = 26.
    # Наш nbar = 26.45 (они округлили до 26), поэтому сравниваем W / nbar.
    assert abs(abs(radial_integral(30, 0, 31, 1)) - 316) < 0.5
    t = next(x for x in transitions(30, 0, 300) if (x.n, x.l) == (31, 1))
    assert abs(t.W / nbar(MU_H * t.w, 300) / (2436 / 26) - 1) < 5e-3


def test_zero_temperature_no_bbr():
    d = decay_rates(20, 1, 0)
    assert d.bbr == 0 and d.sp > 0


def test_bbr_grows_with_T():
    b = [decay_rates(30, 0, T).bbr for T in (77, 300, 600)]
    assert b[0] < b[1] < b[2]


def test_detailed_balance():
    # W(i->f) g_i = W(f->i) g_f для вынужденных переходов, g = 2l + 1
    T = 300
    up = next(x for x in transitions(30, 0, T) if (x.n, x.l) == (31, 1)).W
    down = next(x for x in transitions(31, 1, T) if (x.n, x.l) == (30, 0)).W
    assert abs(up * 1 / (down * 3) - 1) < 1e-10


def test_bound_sum_converged():
    # оценка хвоста n' > n_max: результат почти не зависит от n_max
    a = decay_rates(30, 0, 300).bbr_up
    b = decay_rates(30, 0, 300, n_max=200).bbr_up
    assert abs(a / b - 1) < 3e-3


def test_cooke_gallagher_is_upper_limit():
    # асимптотика Cooke-Gallagher включает континуум и предел kT >> w,
    # связанная часть должна быть ниже неё
    for n in (20, 40):
        assert decay_rates(n, 0, 300).bbr < bbr_rate_cooke_gallagher(n, 300)
