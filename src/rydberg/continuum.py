"""Шаг 3б. Фотоионизация тепловым излучением: переходы в континуум (E > 0).

Волновая функция континуума нормирована на дельта-функцию по энергии:
на больших r  u_E(r) -> sqrt(2 / (pi k)) * sin(...),  k = sqrt(2E + 2/r - l(l+1)/r^2).
Амплитуду находим через ВКБ-инвариант  k u^2 + (du/dr)^2 / k = C^2  (= 2/pi после нормировки).

Скорость ионизации (Beterov et al. 2007, физика та же, что для связанных состояний):
    Gamma_ion = sum_{l'} integral dE  4 w^3/(3c^3) * Lmax/(2l+1) * |R(nl -> E l')|^2 * nbar(w, T),
    w = E - E_n > 0.
Проверка: при E -> 0 должно выполняться  |R_E|^2 = n'^3 |R(nl -> n'l')|^2  (n' -> inf),
т.е. континуум гладко продолжает ряд связанных уровней (tests/test_continuum.py).
"""
import numpy as np
from scipy.integrate import simpson
from .wavefunction import numerov_xu, H_DEFAULT
from .radial import energy
from .rates import nbar, MU_H, C_AU, T_AU, KB_AU


def continuum_u(E, l, x, h=H_DEFAULT):
    """u_E(r) на сетке x = sqrt(r), интегрирование изнутри наружу (регулярное решение)."""
    r = x**2
    Q = 4 * r * (2 * E + 2 / r - l * (l + 1) / r**2) - 3 / (4 * r)
    f = 1 + h**2 * Q / 12
    y = np.zeros_like(x)
    y[0], y[1] = x[0] ** (2 * l + 1.5), x[1] ** (2 * l + 1.5)   # u ~ r^(l+1) у нуля
    for i in range(1, len(x) - 1):
        y[i + 1] = ((12 - 10 * f[i]) * y[i] - f[i - 1] * y[i - 1]) / f[i + 1]
    u = np.sqrt(x) * y
    # нормировка по ВКБ-инварианту на внешней четверти сетки
    tail = slice(3 * len(x) // 4, len(x) - 2)
    k = np.sqrt(2 * E + 2 / r[tail] - l * (l + 1) / r[tail] ** 2)
    du_dr = (np.gradient(u, x) / (2 * x))[tail]
    C2 = np.mean(k * u[tail] ** 2 + du_dr**2 / k)
    return u * np.sqrt(2 / np.pi / C2)


def radial_integral_continuum(n, l, E, l2, h=H_DEFAULT):
    """R(nl -> E l') = integral u_nl r u_E dr, размерность a0 / sqrt(хартри)."""
    x, u = numerov_xu(n, l, h)
    # континуум считаем на сетке вдвое длиннее по x (в 4 раза по r):
    # так нормировка по ВКБ берётся дальше от ядра и точнее (~0.1%)
    x_ext = h * np.arange(1, 2 * len(x) + 1)
    uE = continuum_u(E, l2, x_ext, h)[:len(x)]
    return float(simpson(u * uE * 2 * x**3, x=x))


def ionization_rate(n, l, T, n_nodes=48, mu=MU_H, h=H_DEFAULT):
    """Скорость фотоионизации уровня (n, l) тепловым излучением, с^-1."""
    if T <= 0:
        return 0.0
    En = energy(n, l)
    kT = KB_AU * T / mu                         # в «немасштабированных» единицах
    E_max = 40 * kT                             # дальше nbar < e^-40
    t, wt = np.polynomial.legendre.leggauss(n_nodes)
    E = 0.5 * E_max * (t + 1)
    wt = 0.5 * E_max * wt
    total = 0.0
    for l2 in (l - 1, l + 1):
        if l2 < 0:
            continue
        ang = max(l, l2) / (2 * l + 1)
        for Ei, wi in zip(E, wt):
            w = Ei - En
            R = radial_integral_continuum(n, l, Ei, l2, h)
            total += wi * mu * 4 * w**3 / (3 * C_AU**3) * ang * R**2 * nbar(mu * w, T)
    return total / T_AU
