"""Циклы Нумерова на сетке x = sqrt(r), вынесенные из wavefunction и continuum.

Алгоритм тот же, что был в numerov_xu и continuum_u, построчно. Если установлен numba,
функции компилируются (ускорение ~100x); без него работает тот же код на чистом Python.
Отключить numba принудительно: переменная окружения RYDBERG_NO_NUMBA=1.
"""
import os
import numpy as np


def inward_py(f, x, r, y, l, r_in):
    """Интегрирование снаружи внутрь (связанные состояния), y меняется на месте.
    y[-1], y[-2] — стартовые значения. Под центробежным барьером (r < r_in, l > 0)
    при росте |u| или смене знака хвост обрезается: y[:i] = 0."""
    for i in range(len(x) - 2, 0, -1):
        y[i - 1] = ((12 - 10 * f[i]) * y[i] - f[i + 1] * y[i + 1]) / f[i - 1]
        if l > 0 and r[i - 1] < r_in and (
                y[i - 1] * y[i] <= 0 or
                abs(y[i - 1]) * np.sqrt(x[i - 1]) > abs(y[i]) * np.sqrt(x[i])):
            y[:i] = 0.0
            break


def outward_py(f, y):
    """Интегрирование изнутри наружу (континуум), y[0], y[1] заданы, y меняется на месте."""
    for i in range(1, len(y) - 1):
        y[i + 1] = ((12 - 10 * f[i]) * y[i] - f[i - 1] * y[i - 1]) / f[i + 1]


USE_NUMBA = False
inward, outward = inward_py, outward_py
if os.environ.get("RYDBERG_NO_NUMBA", "") not in ("1", "true", "yes"):
    try:
        from numba import njit
    except ImportError:                       # numba — необязательная зависимость
        pass
    else:
        inward = njit(cache=True)(inward_py)
        outward = njit(cache=True)(outward_py)
        USE_NUMBA = True


def inward_cut_py(f, x, y, check, i_stop):
    """Интегрирование снаружи внутрь до индекса i_stop (обрыв у остова, щелочные атомы).
    В точках, где check[i] != 0 (классически запрещённая область под барьером),
    рост |u| или смена знака означают нефизическое решение: обрезаем y[:i] = 0.
    Возвращает индекс, ниже которого y = 0."""
    for i in range(len(x) - 2, i_stop, -1):
        y[i - 1] = ((12 - 10 * f[i]) * y[i] - f[i + 1] * y[i + 1]) / f[i - 1]
        if check[i - 1] != 0 and (
                y[i - 1] * y[i] <= 0 or
                abs(y[i - 1]) * np.sqrt(x[i - 1]) > abs(y[i]) * np.sqrt(x[i])):
            y[:i] = 0.0
            return i
    y[:i_stop] = 0.0
    return i_stop


inward_cut = inward_cut_py
if USE_NUMBA:
    inward_cut = njit(cache=True)(inward_cut_py)
