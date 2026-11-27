"""Шаг 2. Радиальные дипольные интегралы R(n l -> n' l') (атомные единицы).

R = integral u_nl(r) * r * u_n'l'(r) dr = integral u1 u2 x^2 * 2x dx,  x = sqrt(r).
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import simpson
from .wavefunction import numerov_xu, H_DEFAULT


@lru_cache(maxsize=4096)
def _u(n, l, h):
    """Функция u на сетке x, посчитанная один раз (кэш хранит только u, не сетку)."""
    return numerov_xu(n, l, h)[1]


# дисковый кэш (rydberg.cache.use_radial_cache): None — выключен
_DISK_CACHE = None


@lru_cache(maxsize=None)
def _radial_cached(n1, l1, n2, l2, h):
    key = (n1, l1, n2, l2, h)
    if _DISK_CACHE is not None and key in _DISK_CACHE:
        return _DISK_CACHE.get(key)
    u1, u2 = _u(n1, l1, h), _u(n2, l2, h)
    m = min(len(u1), len(u2))                         # общий кусок сетки
    x = h * np.arange(1, m + 1)
    R = float(simpson(u1[:m] * u2[:m] * 2 * x**3, x=x))
    if _DISK_CACHE is not None:
        _DISK_CACHE[key] = R
    return R


def radial_integral(n1, l1, n2, l2, h=H_DEFAULT):
    """Радиальный интеграл между состояниями (n1,l1) и (n2,l2).
    Разрешены только переходы с |l1 - l2| = 1. Симметричен по перестановке."""
    if abs(l1 - l2) != 1:
        raise ValueError("дипольный переход требует |l - l'| = 1")
    a, b = sorted([(n1, l1), (n2, l2)])               # кэш не зависит от порядка
    return _radial_cached(*a, *b, h)


def energy(n, l=0, defect=0.0):
    """Энергия уровня, а.е.: E = -1/(2 n*^2), n* = n - defect.
    Для водорода defect = 0 и от l не зависит; для Rb сюда пойдут квантовые дефекты."""
    return -0.5 / (n - defect) ** 2


def oscillator_strength(n1, l1, n2, l2, h=H_DEFAULT):
    """Сила осциллятора f(1->2) = (2/3) * w * Lmax/(2 l1 + 1) * R^2, w = E2 - E1."""
    R = radial_integral(n1, l1, n2, l2, h)
    w = energy(n2, l2) - energy(n1, l1)
    return (2 / 3) * w * max(l1, l2) / (2 * l1 + 1) * R**2
