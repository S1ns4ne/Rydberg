"""Проверки для рубидия (atoms.py, alkali.py, wigner.py)."""
import pytest
from rydberg import atoms, alkali
from rydberg.wigner import sixj
from rydberg.alkali import angular_factor, rate_coefficient, decay_rates, transitions


@pytest.mark.parametrize("l,j2", [(0, 1), (1, 1), (1, 3), (2, 3), (2, 5), (3, 5), (3, 7)])
def test_angular_sum_over_j(l, j2):
    # сумма по j' возвращает множитель Lmax/(2l+1) без тонкой структуры
    for l2 in (l - 1, l + 1):
        if l2 < 0:
            continue
        s = sum(angular_factor(l, j2, l2, jj) for jj in (2 * l2 - 1, 2 * l2 + 1) if jj > 0)
        assert abs(s - max(l, l2) / (2 * l + 1)) < 1e-12


def test_sixj_known_value():
    # {1 1 1; 1 1 1} = 1/6
    assert abs(sixj(2, 2, 2, 2, 2, 2) - 1 / 6) < 1e-14


def test_quantum_defects_match_nist_at_8s():
    # формула с квантовыми дефектами и NIST сходятся уже к n = 8
    e_qd = -atoms.RYDBERG_CM / (8 - atoms.quantum_defect(8, 0, 1)) ** 2
    e_nist = -(atoms.IONIZATION_CM - atoms.NIST_LEVELS[(8, 0, 1)])
    assert abs(e_qd / e_nist - 1) < 2e-4


@pytest.mark.parametrize("upper,tau_ns,tol", [
    ((5, 1, 3), 26.24, 0.015),    # Rb D2, эксперимент (Volz & Schmoranzer 1996)
    ((5, 1, 1), 27.70, 0.015),    # Rb D1
])
def test_5p_lifetimes(upper, tau_ns, tol):
    tau = 1e9 / rate_coefficient(*upper, 5, 0, 1)
    assert abs(tau / tau_ns - 1) < tol


def test_6s_lifetime():
    # эксперимент 45.57 нс (Gomez et al. 2004)
    assert abs(decay_rates(6, 0, 1, 0).tau_0 * 1e9 / 45.57 - 1) < 0.02


def test_result_insensitive_to_inner_cutoff():
    ref = alkali.radial_integral(30, 0, 1, 5, 1, 3)
    old = atoms.R_INNER["model"]
    try:
        atoms.R_INNER["model"] = 0.2
        alkali._u.cache_clear(); alkali._radial.cache_clear()
        new = alkali.radial_integral(30, 0, 1, 5, 1, 3)
    finally:
        atoms.R_INNER["model"] = old
        alkali._u.cache_clear(); alkali._radial.cache_clear()
    assert abs(new / ref - 1) < 3e-3


def test_detailed_balance_fine_structure():
    T = 300
    tr, js = transitions(30, 0, 1, T)
    up = next(t.W for t, j in zip(tr, js) if (t.n, t.l, j) == (30, 1, 3))
    tr2, js2 = transitions(30, 1, 3, T)
    down = next(t.W for t, j in zip(tr2, js2) if (t.n, t.l, j) == (30, 0, 1))
    assert abs(up * 2 / (down * 4) - 1) < 1e-10      # g = 2j + 1


def test_zero_temperature():
    d = decay_rates(20, 1, 1, 0)
    assert d.bbr == 0 and d.sp > 0


def test_experiment_30s_300K():
    # Nascimento 2006: tau(30s, 300 K) = 14.3 +- 1 мкс; допуск 15% (точность модели ~5-10%)
    tau = decay_rates(30, 0, 1, 300).tau_eff * 1e6
    assert abs(tau / 14.3 - 1) < 0.15
