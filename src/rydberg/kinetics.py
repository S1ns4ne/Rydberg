"""Шаг 5. Кинетика населённостей: P(t) после старта из одного уровня.

Базис: уровни (n, l), n_lo <= n <= n_hi, 0 <= l <= min(l_max, n - 1), и три стока:
    below — уход на n' < n_lo,
    above — уход на n' > n_hi или l' > l_max (в том числе оценка хвоста n' > n_max),
    ion   — фотоионизация тепловым излучением.

Уравнение dP/dt = M P, где
    M[f, i] = Gamma(i -> f) = A + W   (rates.transitions),
    M[i, i] = -sum_f Gamma(i -> f)    (сумма включает стоки).
Столбцы M в сумме дают ноль, поэтому sum P = 1 сохраняется. Стоки поглощающие
(их столбцы нулевые).

Для каждого уровня переходы считаются до n_max = max(default_n_max(n), n_hi), так что
диагональ M[i, i] совпадает с -decay_rates(n, l, T, n_max).total (с теми же флагами
tail / ionization): начальный наклон dP0/dt = -1/tau_eff.

Все скорости в с^-1, время в с.

Производительность: радиальные интегралы и скорости ионизации кэшируются на диске
(results/cache_radial.npz, results/cache_ion.npz; disk_cache=False отключает).
Первый расчёт 30s (l_max = 6, 300 K, с ионизацией) ~1.5 мин с numba,
повторный — секунды.
"""
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from .rates import transitions, bound_tail, default_n_max
from .continuum import ionization_rate
from .wavefunction import H_DEFAULT
from .rates import MU_H
from .cache import DiskCache, cache_dir, use_radial_cache

L_LETTERS = "spdfghiklmnoqrtuv"
SINKS = ("below", "above", "ion")


def level_label(n, l):
    """Метка уровня: 30s, 31p, 12g, ..."""
    return f"{n}{L_LETTERS[l]}" if l < len(L_LETTERS) else f"{n}l{l}"


def default_n_hi(n0):
    """Верхняя граница базиса по умолчанию: 2 n0 + 20."""
    return 2 * n0 + 20


def basis(n_lo, n_hi, l_max):
    """Список уровней (n, l) в порядке возрастания n, затем l."""
    return [(n, l) for n in range(n_lo, n_hi + 1) for l in range(min(l_max, n - 1) + 1)]


@dataclass(frozen=True)
class RateMatrix:
    M: np.ndarray       # [N + 3, N + 3], с^-1
    levels: list        # [(n, l)] длины N, порядок как в M
    labels: list        # метки уровней и стоков, длины N + 3

    @property
    def n_levels(self):
        return len(self.levels)

    def index(self, n, l):
        return self.levels.index((n, l))


def _ionization_cached(n, l, T, store):
    """continuum.ionization_rate с параметрами по умолчанию, через дисковый кэш."""
    if store is None:
        return ionization_rate(n, l, T)
    key = (n, l, T, H_DEFAULT, MU_H)
    if key not in store:
        store[key] = ionization_rate(n, l, T)
    return store.get(key)


def rate_matrix(T, n_lo=1, n_hi=40, l_max=6, ionization=True, tail=True, disk_cache=True):
    """Матрица скоростей M для базиса (n_lo..n_hi, l <= l_max) + 3 стока."""
    if not (1 <= n_lo <= n_hi) or l_max < 0:
        raise ValueError("нужно 1 <= n_lo <= n_hi и l_max >= 0")
    if disk_cache:
        ion_store = DiskCache(cache_dir() / "cache_ion.npz") if ionization and T > 0 else None
        with use_radial_cache():
            rm = _rate_matrix(T, n_lo, n_hi, l_max, ionization, tail, ion_store)
        if ion_store is not None:
            ion_store.save()
        return rm
    return _rate_matrix(T, n_lo, n_hi, l_max, ionization, tail, None)


def _rate_matrix(T, n_lo, n_hi, l_max, ionization, tail, ion_store):
    levels = basis(n_lo, n_hi, l_max)
    N = len(levels)
    idx = {lev: i for i, lev in enumerate(levels)}
    BELOW, ABOVE, ION = N, N + 1, N + 2
    M = np.zeros((N + 3, N + 3))
    for i, (n, l) in enumerate(levels):
        n_max = max(default_n_max(n), n_hi)
        tr = transitions(n, l, T, n_max)
        for t in tr:
            g = t.A + t.W
            if g == 0.0:
                continue
            f = idx.get((t.n, t.l))
            if f is None:
                f = BELOW if t.n < n_lo else ABOVE
            M[f, i] += g
        if tail:
            M[ABOVE, i] += bound_tail(tr, n_max)
        if ionization:
            M[ION, i] += _ionization_cached(n, l, T, ion_store)
        M[i, i] = -M[:, i].sum()
    labels = [level_label(n, l) for n, l in levels] + list(SINKS)
    return RateMatrix(M, levels, labels)


def reachable(M, start):
    """Индексы состояний, достижимых из start по ненулевым M[f, i] (поиск в ширину).
    Остальные состояния имеют P = 0 точно при любом t."""
    seen = {start}
    queue = deque([start])
    while queue:
        i = queue.popleft()
        for f in np.flatnonzero(M[:, i]):
            if f not in seen:
                seen.add(f)
                queue.append(f)
    return np.array(sorted(seen))


def evolve(M, start, times, method="expm", rtol=1e-10, atol=1e-14):
    """P(t) для dP/dt = M P, P(0) = e_start. Возвращает массив [len(times), len(M)].

    method="expm": P(t) = expm(M t) e_start (каждый момент отдельно — без накопления ошибки);
    method="BDF" или "Radau": solve_ivp для жёстких систем.
    Решается только подсистема достижимых из start состояний."""
    times = np.asarray(times, dtype=float)
    if np.any(times < 0):
        raise ValueError("времена должны быть >= 0")
    sub = reachable(M, start)
    Ms = M[np.ix_(sub, sub)]
    p0 = np.zeros(len(sub))
    p0[np.searchsorted(sub, start)] = 1.0
    if method == "expm":
        Ps = np.array([expm(Ms * t) @ p0 for t in times])
    elif method in ("BDF", "Radau"):
        order = np.argsort(times)
        sol = solve_ivp(lambda t, p: Ms @ p, (0.0, times.max()), p0, method=method,
                        t_eval=times[order], jac=Ms, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        Ps = np.empty((len(times), len(sub)))
        Ps[order] = sol.y.T
    else:
        raise ValueError("method: 'expm', 'BDF' или 'Radau'")
    P = np.zeros((len(times), len(M)))
    P[:, sub] = Ps
    return P


def populations(n0, l0, T, times, n_lo=1, n_hi=None, l_max=6, ionization=True, tail=True,
                method="expm", return_matrix=False, disk_cache=True):
    """Населённости P(t) после старта из (n0, l0) при температуре T.

    times — моменты времени, с. Возвращает (P, labels):
    P[k, i] — вероятность найти электрон в состоянии labels[i] в момент times[k];
    первые N меток — уровни (n, l) в порядке basis(), последние три — стоки
    'below', 'above', 'ion'. С return_matrix=True третьим элементом — RateMatrix."""
    n_hi = default_n_hi(n0) if n_hi is None else n_hi
    if not (n_lo <= n0 <= n_hi and 0 <= l0 <= min(l_max, n0 - 1)):
        raise ValueError("стартовый уровень вне базиса")
    rm = rate_matrix(T, n_lo, n_hi, l_max, ionization, tail, disk_cache)
    P = evolve(rm.M, rm.index(n0, l0), times, method)
    return (P, rm.labels, rm) if return_matrix else (P, rm.labels)


def group_populations(P, rm, n0, l0, max_dn=2):
    """Суммы населённостей для графиков. Возвращает dict метка -> массив [len(times)]:
    стартовый уровень, остальные l при n0, n0±1 .. n0±max_dn, n < n0-max_dn,
    n > n0+max_dn и три стока. Сумма всех групп = 1."""
    ns = np.array([n for n, _ in rm.levels])
    N = rm.n_levels
    lev = P[:, :N]
    i0 = rm.index(n0, l0)
    out = {rm.labels[i0]: lev[:, i0]}
    out[f"n = {n0}, другие l"] = lev[:, ns == n0].sum(axis=1) - lev[:, i0]
    for dn in range(1, max_dn + 1):
        out[f"n = {n0}±{dn}"] = lev[:, np.abs(ns - n0) == dn].sum(axis=1)
    out[f"n < {n0 - max_dn}"] = lev[:, ns < n0 - max_dn].sum(axis=1)
    out[f"n > {n0 + max_dn}"] = lev[:, ns > n0 + max_dn].sum(axis=1)
    for k, name in enumerate(SINKS):
        out[name] = P[:, N + k]
    return out
