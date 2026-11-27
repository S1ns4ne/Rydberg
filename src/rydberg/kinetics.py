"""Шаг 5. Кинетика населённостей: P(t) после старта из одного уровня.

Два атома (параметр atom):
  "H"  — уровни (n, l), скорости rates.transitions, ионизация continuum.ionization_rate;
  "Rb" — уровни (n, l, j2) с тонкой структурой, скорости alkali.transitions,
         ионизация alkali.ionization_rate, модель волновых функций kind="model"|"coulomb".
По умолчанию для H: n_lo = 1, l_max = 6; для Rb: n от atoms.n_min(l) (5s, 5p, 4d, 4f, 5g),
l_max = 4. n_hi = 2 n0 + 20.

Базис: уровни n_lo <= n <= n_hi, l <= l_max, и три стока:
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
from . import alkali, atoms

ATOMS = ("H", "Rb")
KIND_CODE = {"model": 0, "coulomb": 1}       # для ключей дискового кэша

L_LETTERS = "spdfghiklmnoqrtuv"
SINKS = ("below", "above", "ion")


def level_label(n, l, j2=None):
    """Метка уровня: 30s, 31p, 12g, ... (H) или 50S1/2, 4D5/2 (Rb, j2 = 2j)."""
    letter = L_LETTERS[l] if l < len(L_LETTERS) else f"l{l}"
    if j2 is None:
        return f"{n}{letter}"
    return f"{n}{letter.upper()}{j2}/2"


def default_n_hi(n0):
    """Верхняя граница базиса по умолчанию: 2 n0 + 20."""
    return 2 * n0 + 20


def basis(n_lo, n_hi, l_max, atom="H"):
    """Список уровней в порядке возрастания n, затем l (и j).
    H: (n, l), 1 <= n_lo <= n; Rb: (n, l, j2), n >= max(n_lo, atoms.n_min(l));
    для Rb n_lo=None означает «все уровни от n_min(l)»."""
    if atom == "H":
        return [(n, l) for n in range(n_lo, n_hi + 1) for l in range(min(l_max, n - 1) + 1)]
    if atom == "Rb":
        lo = 1 if n_lo is None else n_lo
        return [(n, l, j2) for n in range(lo, n_hi + 1) for l in range(l_max + 1)
                for j2 in (2 * l - 1, 2 * l + 1)
                if j2 > 0 and n >= atoms.n_min(l)]
    raise ValueError(f"atom: {ATOMS}")


@dataclass(frozen=True)
class RateMatrix:
    M: np.ndarray       # [N + 3, N + 3], с^-1
    levels: list        # [(n, l)] (H) или [(n, l, j2)] (Rb) длины N, порядок как в M
    labels: list        # метки уровней и стоков, длины N + 3
    atom: str = "H"
    kind: str = None    # модель волновых функций Rb

    @property
    def n_levels(self):
        return len(self.levels)

    def index(self, *state):
        return self.levels.index(tuple(state))

    def energies(self):
        """Энергии уровней базиса, хартри (для Rb — с тонкой структурой)."""
        if self.atom == "H":
            return np.array([-0.5 / n**2 for n, _ in self.levels])
        return np.array([atoms.energy(*lev) for lev in self.levels])


def _ionization_cached(n, l, T, store):
    """continuum.ionization_rate с параметрами по умолчанию, через дисковый кэш."""
    if store is None:
        return ionization_rate(n, l, T)
    key = (n, l, T, H_DEFAULT, MU_H)
    if key not in store:
        store[key] = ionization_rate(n, l, T)
    return store.get(key)


def _ionization_cached_rb(n, l, j2, T, kind, store):
    """alkali.ionization_rate с параметрами по умолчанию, через дисковый кэш."""
    if store is None:
        return alkali.ionization_rate(n, l, j2, T, kind)
    key = (n, l, j2, T, KIND_CODE[kind], H_DEFAULT)
    if key not in store:
        store[key] = alkali.ionization_rate(n, l, j2, T, kind)
    return store.get(key)


def _defaults(atom, n_lo, l_max):
    if atom not in ATOMS:
        raise ValueError(f"atom: {ATOMS}")
    if l_max is None:
        l_max = 6 if atom == "H" else 4
    if n_lo is None and atom == "H":
        n_lo = 1
    return n_lo, l_max


def rate_matrix(T, n_lo=None, n_hi=40, l_max=None, ionization=True, tail=True, disk_cache=True,
                atom="H", kind="model"):
    """Матрица скоростей M для базиса (n_lo..n_hi, l <= l_max) + 3 стока.
    atom="H" (по умолчанию n_lo = 1, l_max = 6) или "Rb" (n от n_min(l), l_max = 4)."""
    n_lo, l_max = _defaults(atom, n_lo, l_max)
    if (n_lo is not None and not 1 <= n_lo <= n_hi) or l_max < 0:
        raise ValueError("нужно 1 <= n_lo <= n_hi и l_max >= 0")
    if atom == "Rb" and kind not in KIND_CODE:
        raise ValueError(f"kind: {tuple(KIND_CODE)}")
    build = _rate_matrix if atom == "H" else _rate_matrix_rb
    args = (T, n_lo, n_hi, l_max, ionization, tail)
    if atom == "Rb":
        args += (kind,)
    if disk_cache:
        name = "cache_ion.npz" if atom == "H" else "cache_ion_Rb.npz"
        ion_store = DiskCache(cache_dir() / name) if ionization and T > 0 else None
        with use_radial_cache(atom=atom):
            rm = build(*args, ion_store)
        if ion_store is not None:
            ion_store.save()
        return rm
    return build(*args, None)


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


def _rate_matrix_rb(T, n_lo, n_hi, l_max, ionization, tail, kind, ion_store):
    """Rb: уровни (n, l, j2). Для каждого уровня переходы до n_max = max(2n + 30, n_hi),
    как в alkali.decay_rates; хвост — та же оценка W_N * N / 2."""
    levels = basis(n_lo, n_hi, l_max, "Rb")
    N = len(levels)
    idx = {lev: i for i, lev in enumerate(levels)}
    lo = 1 if n_lo is None else n_lo
    BELOW, ABOVE, ION = N, N + 1, N + 2
    M = np.zeros((N + 3, N + 3))
    for i, (n, l, j2) in enumerate(levels):
        n_max = max(alkali.default_n_max(n), n_hi)
        tr, js = alkali.transitions(n, l, j2, T, n_max, kind)
        for t, jj2 in zip(tr, js):
            g = t.A + t.W
            if g == 0.0:
                continue
            f = idx.get((t.n, t.l, jj2))
            if f is None:
                f = BELOW if t.n < lo else ABOVE
            M[f, i] += g
        if tail:
            M[ABOVE, i] += bound_tail(tr, n_max)
        if ionization:
            M[ION, i] += _ionization_cached_rb(n, l, j2, T, kind, ion_store)
        M[i, i] = -M[:, i].sum()
    labels = [level_label(*lev) for lev in levels] + list(SINKS)
    return RateMatrix(M, levels, labels, "Rb", kind)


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
        dt = np.diff(times)
        if len(times) > 2 and times[0] == 0 and dt[0] > 0 and np.allclose(dt, dt[0], rtol=1e-12, atol=0):
            # равномерная сетка от нуля: P(t_k+1) = expm(M dt) P(t_k), одна экспонента вместо len(times)
            step = expm(Ms * dt[0])
            Ps = np.empty((len(times), len(sub)))
            Ps[0] = p0
            for k in range(1, len(times)):
                Ps[k] = step @ Ps[k - 1]
        else:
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


def populations(n0, l0, T, times, n_lo=None, n_hi=None, l_max=None, ionization=True, tail=True,
                method="expm", return_matrix=False, disk_cache=True, atom="H", j2=None,
                kind="model"):
    """Населённости P(t) после старта из (n0, l0) (для Rb — (n0, l0, j2)) при температуре T.

    times — моменты времени, с. Возвращает (P, labels):
    P[k, i] — вероятность найти электрон в состоянии labels[i] в момент times[k];
    первые N меток — уровни в порядке basis(), последние три — стоки
    'below', 'above', 'ion'. С return_matrix=True третьим элементом — RateMatrix."""
    n_lo, l_max = _defaults(atom, n_lo, l_max)
    n_hi = default_n_hi(n0) if n_hi is None else n_hi
    start = (n0, l0) if atom == "H" else (n0, l0, j2)
    if atom == "Rb" and j2 is None:
        raise ValueError("для Rb нужен j2 = 2j стартового уровня")
    if start not in basis(n_lo, n_hi, l_max, atom):
        raise ValueError("стартовый уровень вне базиса")
    rm = rate_matrix(T, n_lo, n_hi, l_max, ionization, tail, disk_cache, atom, kind)
    P = evolve(rm.M, rm.index(*start), times, method)
    return (P, rm.labels, rm) if return_matrix else (P, rm.labels)


def group_populations(P, rm, n0, l0, max_dn=2, j2=None):
    """Суммы населённостей для графиков. Возвращает dict метка -> массив [len(times)]:
    стартовый уровень, остальные уровни при n0, n0±1 .. n0±max_dn, n < n0-max_dn,
    n > n0+max_dn и три стока. Сумма всех групп = 1. Для Rb стартовый уровень (n0, l0, j2)."""
    ns = np.array([lev[0] for lev in rm.levels])
    N = rm.n_levels
    lev = P[:, :N]
    i0 = rm.index(n0, l0) if rm.atom == "H" else rm.index(n0, l0, j2)
    out = {rm.labels[i0]: lev[:, i0]}
    other = "другие l" if rm.atom == "H" else "другие (l, j)"
    out[f"n = {n0}, {other}"] = lev[:, ns == n0].sum(axis=1) - lev[:, i0]
    for dn in range(1, max_dn + 1):
        out[f"n = {n0}±{dn}"] = lev[:, np.abs(ns - n0) == dn].sum(axis=1)
    out[f"n < {n0 - max_dn}"] = lev[:, ns < n0 - max_dn].sum(axis=1)
    out[f"n > {n0 + max_dn}"] = lev[:, ns > n0 + max_dn].sum(axis=1)
    for k, name in enumerate(SINKS):
        out[name] = P[:, N + k]
    return out
