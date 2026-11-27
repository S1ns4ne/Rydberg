"""Сверка рубидия-87 с ARC (класс Rubidium87). ARC — необязательная зависимость (.[arc]).

Чем модели отличаются (ARC 3.10, arc/alkali_atom_functions.py и alkali_atom_data.py):

| | наше model | наше coulomb | ARC |
|---|---|---|---|
| потенциал в уравнении для u | модельный (Marinescu 1994) | -1/r | модельный (те же a1..a4, rc) + спин-орбита |
| внутренняя граница | 0.5 a0 | r_c = alpha_c^(1/3) | r_c = alpha_c^(1/3) |
| дипольный оператор | r (1 - alpha_c/r^3 (...)) | r | r |
| энергии | квантовые дефекты, NIST для 5s..8s | то же | квантовые дефекты, NIST для n < 8 |
| шаг сетки | 0.005 по sqrt(r) | то же | 0.001 по sqrt(r) |
| нижние переходы | считаются | считаются | литературные |d| для n, n' <= 8 |

Литературные значения ARC (rubidium_literature_dme.csv) есть только для пар, где оба
уровня из 5s..8s, 5p..8p, 4d..6d, 4f — на ридберговские уровни (n >= 10) они не влияют.
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import simpson
from . import alkali, atoms
from .wavefunction import H_DEFAULT

HARTREE_EV = 27.211386245981


@lru_cache(maxsize=1)
def arc_rb():
    from arc import Rubidium87                      # необязательная зависимость
    return Rubidium87()


def arc_energy(n, l, j2):
    """Энергия уровня в ARC относительно порога ионизации, хартри."""
    return arc_rb().getEnergy(n, l, j2 / 2) / HARTREE_EV


def arc_radial(n1, l1, j1, n2, l2, j2, use_literature=True):
    """|R| из ARC, a0 (j — удвоенные). use_literature=False — всегда численный интеграл."""
    return abs(arc_rb().getRadialMatrixElement(n1, l1, j1 / 2, n2, l2, j2 / 2,
                                               useLiterature=use_literature))


def arc_has_literature(n1, l1, j1, n2, l2, j2):
    """Есть ли для пары литературное значение в базе ARC."""
    a = (n1, l1, j1, n2, l2, j2)
    b = (n2, l2, j2, n1, l1, j1)
    c = arc_rb().conn.cursor()
    for s in (a, b):
        c.execute("SELECT dme FROM literatureDME WHERE n1=? AND l1=? AND j1_x2=? AND "
                  "n2=? AND l2=? AND j2_x2=?", s)
        if c.fetchone():
            return True
    return False


def radial_integral_bare(n1, l1, j1, n2, l2, j2, kind="model", h=H_DEFAULT):
    """Наш R с теми же волновыми функциями, но с оператором r (без поправки
    на поляризацию остова в дипольном операторе)."""
    a, b = sorted([(n1, l1, j1), (n2, l2, j2)])
    u1, u2 = alkali._u(*a, kind, h), alkali._u(*b, kind, h)
    m = min(len(u1), len(u2))
    x = h * np.arange(1, m + 1)
    return float(simpson(u1[:m] * u2[:m] * x**2 * 2 * x, x=x))


def arc_lifetime(n, l, j2, T, n_max=None):
    """tau из ARC, с; при T > 0 переходы до includeLevelsUpTo = n_max (по умолчанию 2n + 30)."""
    n_max = alkali.default_n_max(n) if n_max is None else n_max
    if T > 0:
        return arc_rb().getStateLifetime(n, l, j2 / 2, temperature=T, includeLevelsUpTo=n_max)
    return arc_rb().getStateLifetime(n, l, j2 / 2)


def our_lifetime(n, l, j2, T, kind="model", n_max=None):
    """Наша tau в определении ARC: связанные уровни n' <= 2n + 30, без хвоста и ионизации."""
    n_max = alkali.default_n_max(n) if n_max is None else n_max
    return alkali.decay_rates(n, l, j2, T, n_max=n_max, kind=kind, tail=False).tau_eff


def arc_rate(n, l, j2, n2, l2, jj2, T=0):
    """Скорость перехода (n l j) -> (n' l' j') в ARC, с^-1."""
    return arc_rb().getTransitionRate(n, l, j2 / 2, n2, l2, jj2 / 2, T)


def channels(n, l, j2, T=0, kinds=("model", "coulomb"), top=4):
    """Главные каналы распада (по нашей model) со скоростями наших моделей и ARC.
    Возвращает (список (n', l', j2', доля, {kind: rate}, arc_rate), {kind: total}, arc_total)."""
    rates = {}
    for kind in kinds:
        tr, js = alkali.transitions(n, l, j2, T, alkali.default_n_max(n), kind)
        rates[kind] = {(t.n, t.l, j): t.A + t.W for t, j in zip(tr, js)}
    keys = list(rates[kinds[0]])
    arc = {k: arc_rate(n, l, j2, *k, T) for k in keys}
    tot = {kind: sum(rates[kind].values()) for kind in kinds}
    order = sorted(keys, key=lambda k: -rates[kinds[0]][k])[:top]
    out = [(*k, rates[kinds[0]][k] / tot[kinds[0]], {kd: rates[kd][k] for kd in kinds}, arc[k])
           for k in order]
    return out, tot, sum(arc.values())


def radial_integral_variant(n1, l1, j1, n2, l2, j2, kind="model", r_inner=None, core_dipole=True,
                            h=H_DEFAULT):
    """Наш R с другой внутренней границей r_inner (a0) и/или без поправки на поляризацию
    остова в дипольном операторе. Для разложения разницы с ARC на вклады.
    atoms.R_INNER временно меняется и восстанавливается, кэши волновых функций сбрасываются."""
    old = atoms.R_INNER[kind]
    try:
        if r_inner is not None:
            atoms.R_INNER[kind] = r_inner
            alkali._u.cache_clear()
            alkali._radial.cache_clear()
        if core_dipole:
            return abs(alkali.radial_integral(n1, l1, j1, n2, l2, j2, kind, h))
        return abs(radial_integral_bare(n1, l1, j1, n2, l2, j2, kind, h))
    finally:
        if r_inner is not None:
            atoms.R_INNER[kind] = old
            alkali._u.cache_clear()
            alkali._radial.cache_clear()
