"""Полный дипольный матричный элемент <n2 l2 m2 | r_q | n1 l1 m1> = R * A (атомные единицы)."""
from .radial import radial_integral
from .angular import angular_element


def dipole_element(n1, l1, m1, n2, l2, m2, q):
    """Матричный элемент компоненты r_q (q = -1, 0, +1) между |n1 l1 m1> и |n2 l2 m2>.
    q = 0 соответствует z (поле вдоль оси z)."""
    A = angular_element(l2, m2, l1, m1, q)
    if A == 0.0:                       # запрещённый переход: радиальный интеграл не считаем
        return 0.0
    return radial_integral(n1, l1, n2, l2) * A


def dipole_squared_summed(n1, l1, n2, l2):
    """Сумма |<n2 l2 m2| r_q |n1 l1 m1>|^2 по всем m2 и q (не зависит от m1).
    Равна R^2 * max(l1,l2) / (2 l1 + 1) — то, что входит в вероятность перехода."""
    m1 = 0
    return sum(dipole_element(n1, l1, m1, n2, l2, m1 + q, q) ** 2
               for q in (-1, 0, 1) if abs(m1 + q) <= l2)