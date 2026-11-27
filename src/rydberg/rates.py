"""Шаг 3. Скорости переходов: спонтанные (Эйнштейн A) и вызванные тепловым излучением (BBR).

Формулы как у Beterov et al. 2009 (arXiv:0810.0339), уравнения (1)-(2):
    A(nl -> n'l') = 4 w^3 / (3 c^3) * Lmax / (2l + 1) * R^2      (только вниз, w > 0)
    W(nl -> n'l') = A_|w| * nbar(w, T),   nbar = 1 / (exp(w / kT) - 1)
Для перехода вверх берётся та же формула с |w| (множитель Lmax/(2l+1) относится
к НАЧАЛЬНОМУ уровню, вырождение конечного уже учтено) — это эквивалентно
W_up = nbar * A(f -> i) * (2l_f + 1) / (2l_i + 1).

Все расчёты в атомных единицах, на выходе скорости в с^-1.
Пока водород: E зависит только от n. Переходы внутри одного n (w = 0) не дают вклада.
Фотоионизация тепловым излучением (переходы в континуум) НЕ учтена.
"""
from dataclasses import dataclass
import numpy as np
from .radial import radial_integral, energy

# CODATA 2018
C_AU = 137.035999084            # скорость света, а.е. (= 1/alpha)
T_AU = 2.4188843265857e-17      # атомная единица времени, с
KB_AU = 3.166811563e-6          # постоянная Больцмана, хартри/К
HARTREE_CM = 219474.6313632     # 1 хартри в см^-1
# Поправка на приведённую массу водорода: w -> mu*w, R -> R/mu, поэтому A -> mu*A.
# Без неё все A систематически выше NIST на 5.4e-4. Для Rb поправка ~3e-6, ей можно пренебречь.
MU_H = 1 / (1 + 1 / 1836.15267343)


@dataclass(frozen=True)
class Transition:
    n: int              # конечный уровень
    l: int
    w: float            # E_f - E_i, хартри (<0 вниз, >0 вверх)
    A: float            # спонтанная скорость, с^-1 (0 для переходов вверх)
    W: float            # скорость под действием BBR, с^-1


def nbar(w, T):
    """Среднее число фотонов в моде с частотой |w| (а.е.) при температуре T (К)."""
    if T <= 0:
        return 0.0
    return 1.0 / np.expm1(abs(w) / (KB_AU * T))


def rate_coefficient(n1, l1, n2, l2, mu=MU_H):
    """4|w|^3/(3c^3) * Lmax/(2 l1 + 1) * R^2 в с^-1 — «A» для |w| перехода n1 l1 -> n2 l2.
    w и R считаются для бесконечно тяжёлого ядра, затем умножаем на mu."""
    w = energy(n2, l2) - energy(n1, l1)
    R = radial_integral(n1, l1, n2, l2)
    return mu * 4 * abs(w) ** 3 / (3 * C_AU**3) * max(l1, l2) / (2 * l1 + 1) * R**2 / T_AU


def default_n_max(n):
    """Верхняя граница n' в сумме (дальше добавляется оценка хвоста, см. transitions)."""
    return 2 * n + 30


def transitions(n, l, T, n_max=None, mu=MU_H):
    """Все дипольные переходы из (n, l): l' = l +- 1, n' от l'+1 до n_max (кроме n' = n)."""
    n_max = default_n_max(n) if n_max is None else n_max
    out = []
    for l2 in (l - 1, l + 1):
        if l2 < 0:
            continue
        for n2 in range(l2 + 1, n_max + 1):
            w = energy(n2, l2) - energy(n, l)
            if w == 0.0:                      # то же n у водорода: w = 0, вклада нет
                continue
            k = rate_coefficient(n, l, n2, l2, mu)
            out.append(Transition(n2, l2, w, k if w < 0 else 0.0, k * nbar(mu * w, T)))
    return out


def bound_tail(trs, n_max):
    """Оценка вклада уровней n' > n_max в BBR-возбуждение.
    При n' -> inf слагаемые ~ n'^-3, поэтому sum_{k>N} ~ W_N * N / 2."""
    return sum(t.W * t.n / 2 for t in trs if t.n == n_max and t.w > 0)
