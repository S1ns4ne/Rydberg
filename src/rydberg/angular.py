"""Угловая часть: сферические функции по Веселову (1.12)-(1.15) и угловые матричные элементы.

Углы: theta - полярный (от оси z), phi - азимутальный.
"""
from math import factorial
import numpy as np
from scipy.special import lpmv


def Y(l, m, theta, phi):
    """Сферическая функция Y_lm(theta, phi), формулы Веселова (1.12) и (1.15).

    (1.12), m >= 0:  Y = (-1)^m * sqrt((l-m)!(2l+1)/((l+m)! 4pi)) * P_l^m(cos theta) * exp(i m phi),
    где P_l^m из (1.13) БЕЗ фазового множителя (-1)^m.
    scipy.special.lpmv даёт присоединённый полином С фазой (-1)^m, поэтому
    (-1)^m * P_l^m(Веселов) = lpmv(m, l, x): двойной знак сокращается.
    (1.15), m < 0:   Y_{l,-|m|} = (-1)^m * conj(Y_{l,|m|}).
    """
    if abs(m) > l:
        return np.zeros(np.broadcast(theta, phi).shape, dtype=complex)
    ma = abs(m)
    norm = np.sqrt(factorial(l - ma) * (2 * l + 1) / (factorial(l + ma) * 4 * np.pi))
    y = norm * lpmv(ma, l, np.cos(theta)) * np.exp(1j * ma * phi)
    if m < 0:
        y = (-1) ** ma * np.conj(y)
    return y


# квадратура по сфере: Гаусс-Лежандр по cos(theta), равномерная по phi.
# Для произведения трёх сферических функций малых l интеграл по cos(theta) берётся точно.
_NX, _NPHI = 80, 40
_x, _wx = np.polynomial.legendre.leggauss(_NX)
_theta = np.arccos(_x)[:, None]
_phi = (2 * np.pi * np.arange(_NPHI) / _NPHI)[None, :]
_w = _wx[:, None] * (2 * np.pi / _NPHI) * np.ones((1, _NPHI))


def sphere_integral(f):
    """Интеграл по единичной сфере от функции f(theta, phi)."""
    return np.sum(f(_theta, _phi) * _w)


def angular_element(l2, m2, l1, m1, q):
    """A = sqrt(4pi/3) * integral conj(Y_{l2 m2}) Y_{1 q} Y_{l1 m1} dOmega.

    Дипольный элемент: <n2 l2 m2 | r_q | n1 l1 m1> = R(n1 l1 -> n2 l2) * A,
    r_q - сферические компоненты вектора r (q = -1, 0, +1).
    Ненулевой только при m2 = m1 + q и |l2 - l1| = 1.
    """
    # правила отбора проверяем явно: иначе равномерная сетка по phi
    # может дать ложный ненулевой результат при большой разнице m
    if m2 != m1 + q or abs(l2 - l1) != 1 or abs(m1) > l1 or abs(m2) > l2:
        return 0.0
    f = lambda th, ph: np.conj(Y(l2, m2, th, ph)) * Y(1, q, th, ph) * Y(l1, m1, th, ph)
    return float(np.real(np.sqrt(4 * np.pi / 3) * sphere_integral(f)))