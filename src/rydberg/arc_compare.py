"""Сверка с ARC (Alkali Rydberg Calculator, класс Hydrogen) и с точными функциями водорода.

ARC — необязательная зависимость: pip install -e .[arc]. Импортируется при первом вызове.

Что важно знать про ARC для водорода (ARC 3.10, файл arc/alkali_atom_functions.py):
* Радиальный интеграл getRadialMatrixElement(n1,l1,j1, n2,l2,j2) считается Нумеровым
  с приведённой массой mu = (M - m_e)/M и энергиями -Ry_H/n^2 (n > 12; для n <= 12 —
  уровни NIST), поэтому R_ARC = R_inf / mu (в a0). У нас R — для бесконечно тяжёлого
  ядра, а mu входит в скорости (rates.MU_H). Сравнивать надо |R_ARC| * mu с нашим R.
  Шаг сетки ARC фиксирован (0.001 по sqrt(r)): для переходов в 1s, 2p это ошибка
  R ~1e-3, линейная по шагу (arc_radial_step).
* В зависимости от j радиальный интеграл ARC меняется только через спин-орбитальный
  член потенциала (~alpha^2), т.е. практически не зависит от j.
* getStateLifetime(n, l, j, T, includeLevelsUpTo) суммирует getTransitionRate по
  связанным уровням n' <= includeLevelsUpTo. Фотоионизации и оценки хвоста n' >
  includeLevelsUpTo нет. Сравнимая с ней наша величина —
  decay_rates(n, l, T, n_max=includeLevelsUpTo, tail=False, ionization=False).
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import simpson
from .wavefunction import R_analytic
from .rates import MU_H, default_n_max
from .lifetime import decay_rates


@lru_cache(maxsize=1)
def arc_hydrogen():
    from arc import Hydrogen                         # необязательная зависимость
    return Hydrogen()


def arc_version():
    from importlib.metadata import version
    return version("arc-alkali-rydberg-calculator")


def radial_integral_exact(n1, l1, n2, l2, h=0.0005):
    """R(n1 l1 -> n2 l2) по точным R_nl водорода (R_analytic), бесконечно тяжёлое ядро.
    Интеграл на мелкой сетке по x = sqrt(r) — эталон для обоих кодов."""
    nm = max(n1, n2)
    x = np.arange(h, np.sqrt(2 * nm * (nm + 15)) + h, h)
    r = x * x
    return float(simpson(R_analytic(n1, l1, r) * R_analytic(n2, l2, r) * r**3 * 2 * x, x=x))


def arc_radial(n1, l1, n2, l2, j1=None, j2=None):
    """|R| из ARC (a0) при j = l + 1/2 по умолчанию; без «литературных» значений."""
    j1 = l1 + 0.5 if j1 is None else j1
    j2 = l2 + 0.5 if j2 is None else j2
    return abs(arc_hydrogen().getRadialMatrixElement(n1, l1, j1, n2, l2, j2, useLiterature=False))


def arc_radial_step(n1, l1, n2, l2, step):
    """|R| по волновым функциям ARC (radialWavefunction, те же энергии, что в
    getRadialMatrixElement), но с заданным шагом сетки вместо фиксированного 0.001.
    Показывает, что расхождение для 1s, 2p — ошибка дискретизации ARC."""
    from scipy.integrate import trapezoid
    H = arc_hydrogen()
    hartree_ev = 27.211386245981
    psi = []
    for n, l in ((n1, l1), (n2, l2)):
        E = H.getEnergy(n, l, l + 0.5) / hartree_ev
        r, p = H.radialWavefunction(l, 0.5, l + 0.5, E, H.alphaC ** (1 / 3), 2 * n * (n + 15), step)
        psi.append((np.asarray(r), np.asarray(p)))
    m = min(len(psi[0][0]), len(psi[1][0]))
    r = psi[0][0][:m]
    return abs(trapezoid(psi[0][1][:m] * psi[1][1][:m] * r, x=r))


def arc_radial_j_spread(n1, l1, n2, l2):
    """Относительный разброс |R_ARC| по всем разрешённым парам (j1, j2)."""
    vals = [arc_radial(n1, l1, n2, l2, j1, j2)
            for j1 in {abs(l1 - 0.5), l1 + 0.5} for j2 in {abs(l2 - 0.5), l2 + 0.5}
            if abs(j1 - j2) <= 1 and j1 > 0 and j2 > 0]
    return (max(vals) - min(vals)) / np.mean(vals)


def arc_lifetime(n, l, j, T, n_max=None):
    """tau из ARC, с. При T > 0 переходы до includeLevelsUpTo = n_max (по умолчанию 2n + 30,
    как наш default_n_max)."""
    n_max = default_n_max(n) if n_max is None else n_max
    H = arc_hydrogen()
    if T > 0:
        return H.getStateLifetime(n, l, j, temperature=T, includeLevelsUpTo=n_max)
    return H.getStateLifetime(n, l, j)


def our_lifetime_like_arc(n, l, T, n_max=None):
    """Наша tau в определении ARC: только связанные уровни n' <= n_max, без хвоста и ионизации."""
    n_max = default_n_max(n) if n_max is None else n_max
    return decay_rates(n, l, T, n_max=n_max, tail=False, ionization=False).tau_eff


def our_lifetime_full(n, l, T):
    """Наша полная tau_eff: + хвост n' > n_max и фотоионизация."""
    return decay_rates(n, l, T, tail=True, ionization=True).tau_eff


MU = MU_H
