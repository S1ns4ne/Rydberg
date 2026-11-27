"""Щелочной атом (Rb-87): волновые функции, скорости переходов, времена жизни.

Отличия от водорода (wavefunction/radial/rates):
  1. Энергия уровня зависит от l и j (квантовые дефекты, нижние уровни — NIST).
  2. Потенциал: модельный (kind="model", по умолчанию) или кулоновский -1/r с
     энергией из квантовых дефектов (kind="coulomb" — кулоновское приближение,
     как у Farley & Wing / Zimmerman 1979).
  3. Интегрирование внутрь до r_inner (atoms.R_INNER), для kind="model" дипольный
     оператор с поправкой на поляризацию остова (atoms.dipole_operator).
  4. Уровни с тонкой структурой (n, l, j): угловой множитель с 6j-символом
        A(nlj -> n'l'j') = 4 w^3/(3 c^3) * Lmax * (2j'+1) * {l j 1/2; j' l' 1}^2 * R^2.
     Сумма по j' даёт прежний множитель Lmax/(2l+1) (tests/test_alkali.py).
Состояния задаются (n, l, j2), j2 = 2j.
"""
from functools import lru_cache
import numpy as np
from scipy.integrate import simpson
from . import atoms
from ._numerov import inward_cut, outward
from .wavefunction import x_grid, H_DEFAULT
from .rates import Transition, nbar, C_AU, T_AU, KB_AU
from .lifetime import DecayRates
from .wigner import sixj

KIND_DEFAULT = "model"


# ---------- 1. волновые функции ----------
def numerov_alkali(n, l, j2, kind=KIND_DEFAULT, h=H_DEFAULT):
    """Сетка x = sqrt(r) и нормированная u(r) для уровня (n, l, j2/2) Rb."""
    E = atoms.energy(n, l, j2)
    x = x_grid(n, h)
    r = x**2
    k2 = 2 * (E - atoms.potential(l, r, kind)) - l * (l + 1) / r**2
    f = 1 + h**2 * (4 * r * k2 - 3 / (4 * r)) / 12
    ns = atoms.n_star(n, l, j2)
    # проверка на нефизический рост — только под центробежным барьером во внутренней области
    check = ((k2 < 0) & (r < ns**2)).astype(np.int8)
    i_stop = int(np.searchsorted(r, atoms.R_INNER[kind]))
    y = np.zeros_like(x)
    y[-1], y[-2] = 0.0, 1e-10
    inward_cut(f, x, y, check, i_stop)
    u = np.sqrt(x) * y
    u /= np.sqrt(simpson(u**2 * 2 * x, x=x))
    return x, u


@lru_cache(maxsize=4096)
def _u(n, l, j2, kind, h):
    return numerov_alkali(n, l, j2, kind, h)[1]


# дисковый кэш (rydberg.cache.use_radial_cache(atom="Rb")): None — выключен;
# ключ (n1, l1, j1, n2, l2, j2, код модели, h)
_DISK_CACHE = None
_KIND_CODE = {"model": 0, "coulomb": 1}


@lru_cache(maxsize=None)
def _radial(a, b, kind, h):
    key = (*a, *b, _KIND_CODE[kind], h)
    if _DISK_CACHE is not None and key in _DISK_CACHE:
        return _DISK_CACHE.get(key)
    u1, u2 = _u(*a, kind, h), _u(*b, kind, h)
    m = min(len(u1), len(u2))
    x = h * np.arange(1, m + 1)
    d = atoms.dipole_operator(x**2, kind)
    R = float(simpson(u1[:m] * u2[:m] * d * 2 * x, x=x))
    if _DISK_CACHE is not None:
        _DISK_CACHE[key] = R
    return R


def radial_integral(n1, l1, j1, n2, l2, j2, kind=KIND_DEFAULT, h=H_DEFAULT):
    """R = <n1 l1 j1| r |n2 l2 j2>, a0 (j — удвоенные)."""
    if abs(l1 - l2) != 1:
        raise ValueError("дипольный переход требует |l - l'| = 1")
    a, b = sorted([(n1, l1, j1), (n2, l2, j2)])
    return _radial(a, b, kind, h)


# ---------- 2. скорости ----------
def angular_factor(l, j2, l2, jj2):
    """Lmax * (2j'+1) * {l j 1/2; j' l' 1}^2 (моменты j удвоенные)."""
    return max(l, l2) * (jj2 + 1) * sixj(2 * l, j2, 1, jj2, 2 * l2, 2) ** 2


def rate_coefficient(n, l, j2, n2, l2, jj2, kind=KIND_DEFAULT):
    """4|w|^3/(3c^3) * angular * R^2, с^-1 (спонтанная скорость при w < 0)."""
    w = atoms.energy(n2, l2, jj2) - atoms.energy(n, l, j2)
    R = radial_integral(n, l, j2, n2, l2, jj2, kind)
    return 4 * abs(w) ** 3 / (3 * C_AU**3) * angular_factor(l, j2, l2, jj2) * R**2 / T_AU


def final_states(l, j2):
    """Разрешённые (l', j2') для дипольного перехода из (l, j2)."""
    out = []
    for l2 in (l - 1, l + 1):
        if l2 < 0:
            continue
        for jj2 in (2 * l2 - 1, 2 * l2 + 1):
            if jj2 > 0 and abs(jj2 - j2) <= 2:
                out.append((l2, jj2))
    return out


def default_n_max(n):
    return 2 * n + 30


def transitions(n, l, j2, T, n_max=None, kind=KIND_DEFAULT):
    """Все дипольные переходы из (n, l, j2) в (n', l', j2'), n' <= n_max.
    В Transition поле l — это l'; j2' возвращается вторым списком той же длины."""
    n_max = default_n_max(n) if n_max is None else n_max
    out, js = [], []
    for l2, jj2 in final_states(l, j2):
        for n2 in range(atoms.n_min(l2), n_max + 1):
            w = atoms.energy(n2, l2, jj2) - atoms.energy(n, l, j2)
            k = rate_coefficient(n, l, j2, n2, l2, jj2, kind)
            out.append(Transition(n2, l2, w, k if w < 0 else 0.0, k * nbar(w, T)))
            js.append(jj2)
    return out, js


# ---------- 3. континуум ----------
def _continuum_u(E, l, x, h):
    """u_E(r) в модельном потенциале, нормировка на дельта-функцию по энергии."""
    r = x**2
    V = atoms.potential(l, r, "model")
    f = 1 + h**2 * (4 * r * (2 * (E - V) - l * (l + 1) / r**2) - 3 / (4 * r)) / 12
    y = np.zeros_like(x)
    y[0], y[1] = x[0] ** (2 * l + 1.5), x[1] ** (2 * l + 1.5)
    outward(f, y)
    u = np.sqrt(x) * y
    tail = slice(3 * len(x) // 4, len(x) - 2)
    k = np.sqrt(2 * (E - V[tail]) - l * (l + 1) / r[tail] ** 2)
    du_dr = (np.gradient(u, x) / (2 * x))[tail]
    C2 = np.mean(k * u[tail] ** 2 + du_dr**2 / k)
    return u * np.sqrt(2 / np.pi / C2)


def ionization_rate(n, l, j2, T, kind=KIND_DEFAULT, n_nodes=48, h=H_DEFAULT):
    """BBR-фотоионизация уровня (n, l, j2), с^-1. Континуум всегда в модельном потенциале
    (для j' суммирование уже выполнено: множитель Lmax/(2l+1))."""
    if T <= 0:
        return 0.0
    En = atoms.energy(n, l, j2)
    u = _u(n, l, j2, kind, h)
    x = h * np.arange(1, len(u) + 1)
    x_ext = h * np.arange(1, 2 * len(u) + 1)
    t, wt = np.polynomial.legendre.leggauss(n_nodes)
    E_max = 40 * KB_AU * T
    E, wt = 0.5 * E_max * (t + 1), 0.5 * E_max * wt
    total = 0.0
    for l2 in (l - 1, l + 1):
        if l2 < 0:
            continue
        ang = max(l, l2) / (2 * l + 1)
        for Ei, wi in zip(E, wt):
            uE = _continuum_u(Ei, l2, x_ext, h)[:len(u)]
            R = simpson(u * uE * atoms.dipole_operator(x**2, kind) * 2 * x, x=x)
            w = Ei - En
            total += wi * 4 * w**3 / (3 * C_AU**3) * ang * R**2 * nbar(w, T)
    return total / T_AU


# ---------- 4. времена жизни ----------
def decay_rates(n, l, j2, T, n_max=None, kind=KIND_DEFAULT, tail=True, ionization=False):
    """Скорости ухода из (n, l, j2) при температуре T (как lifetime.decay_rates)."""
    n_max = default_n_max(n) if n_max is None else n_max
    tr, _ = transitions(n, l, j2, T, n_max, kind)
    up = sum(t.W for t in tr if t.w > 0)
    if tail:                                   # слагаемые ~ n'^-3: хвост ~ W_N * N / 2
        up += sum(t.W * t.n / 2 for t in tr if t.n == n_max and t.w > 0)
    return DecayRates(sp=sum(t.A for t in tr),
                      bbr_down=sum(t.W for t in tr if t.w < 0),
                      bbr_up=up,
                      ion=ionization_rate(n, l, j2, T, kind) if ionization else 0.0)
