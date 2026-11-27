"""Рубидий-87: каскад населённостей после старта из 50S1/2 и 50P3/2 при T = 300 К.

Запуск: python scripts/cascade_Rb.py
    (первый раз — несколько минут с numba; дальше из кэша results/cache_*_Rb.npz)
Базис: (n, l, j), n от n_min(l) (5s, 5p, 4d, 4f, 5g) до 2*50 + 20 = 120, l <= 4,
модель волновых функций kind="model", с фотоионизацией и хвостом n' > n_max.
Выход в results/: fig_cascade_Rb.png, cascade_Rb.csv
"""
import csv
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rydberg import alkali
from rydberg.kinetics import rate_matrix, evolve, group_populations, default_n_hi

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
T = 300
N0 = 50
STARTS = [(N0, 0, 1), (N0, 1, 3)]          # 50S1/2, 50P3/2
L_MAX = 4
KIND = "model"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
SINK_COL = {"above": "#ec4647", "ion": "#008a17"}

t0 = time.time()
rm = rate_matrix(T, n_hi=default_n_hi(N0), l_max=L_MAX, atom="Rb", kind=KIND)
print(f"матрица: {rm.n_levels} уровней (n <= {default_n_hi(N0)}, l <= {L_MAX}), "
      f"{time.time() - t0:.0f} с")
E = rm.energies()
E5s = E[rm.index(5, 0, 1)]

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10})
fig, axes = plt.subplots(2, 3, figsize=(16, 9.6))
rows = []
for k, (n0, l0, j0) in enumerate(STARTS):
    i0 = rm.index(n0, l0, j0)
    tau = -1 / rm.M[i0, i0]
    d = alkali.decay_rates(n0, l0, j0, T, n_max=max(alkali.default_n_max(n0), default_n_hi(N0)),
                           ionization=True, kind=KIND)
    assert abs(d.tau_eff / tau - 1) < 1e-12              # диагональ = -1/tau_eff
    s = np.linspace(0, 5, 201)
    t1 = time.time()
    P = evolve(rm.M, i0, s * tau)
    g = group_populations(P, rm, n0, l0, j2=j0)
    lev = P[:, :rm.n_levels]
    g_low = {"5S1/2 (основное)": lev[:, rm.index(5, 0, 1)],
             "5P1/2 + 5P3/2": lev[:, rm.index(5, 1, 1)] + lev[:, rm.index(5, 1, 3)],
             "4D, 6S, 6P, 5D … (E < E(10S))": lev[:, (E < E[rm.index(10, 0, 1)])].sum(axis=1)
             - lev[:, rm.index(5, 0, 1)] - lev[:, rm.index(5, 1, 1)] - lev[:, rm.index(5, 1, 3)]}
    name = rm.labels[i0]
    print(f"{name}: tau_eff = {tau * 1e6:.2f} мкс, evolve {time.time() - t1:.0f} с")
    print("   t = 5 tau:", ", ".join(f"{nm}: {v[-1]:.3g}" for nm, v in {**g, **g_low}.items()))
    for j in range(len(s)):
        rows.append({"start": name, "t_over_tau": s[j], "t_us": s[j] * tau * 1e6,
                     **{nm: v[j] for nm, v in g.items()}, **{nm: v[j] for nm, v in g_low.items()}})

    ax = axes[k, 0]
    names = [nm for nm in g if nm not in ("below", "above", "ion")]
    for c, nm in zip(PALETTE, names):
        ax.semilogy(s, np.maximum(g[nm], 1e-12), color=c, label=nm)
    ax.semilogy(s, np.exp(-s), ":", color="0.35", lw=1.5, label="exp(−t/τ_eff)")
    ax.set(ylim=(1e-4, 1.5), xlabel="t / τ_eff", ylabel="вероятность",
           title=f"Rb {name}, {T} K: по n (τ_eff = {tau * 1e6:.1f} мкс)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

    ax = axes[k, 1]
    for c, (nm, v) in zip(PALETTE, g_low.items()):
        ax.semilogy(s, np.maximum(v, 1e-12), color=c, label=nm)
    ax.set(ylim=(1e-7, 1.5), xlabel="t / τ_eff", ylabel="вероятность",
           title=f"{name}: нижние уровни")
    ax.legend(fontsize=8, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

    ax = axes[k, 2]
    for nm, c in SINK_COL.items():
        ax.plot(s, g[nm], color=c, label={"above": f"above (n > {default_n_hi(N0)} или l > {L_MAX})",
                                          "ion": "ion (фотоионизация)"}[nm])
    ax.set(ylim=(0, None), xlabel="t / τ_eff", ylabel="вероятность",
           title=f"{name}: стоки (below = 0)")
    ax.legend(fontsize=8, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

fig.tight_layout()
fig.savefig(OUT / "fig_cascade_Rb.png", dpi=150)
with open(OUT / "cascade_Rb.csv", "w", newline="") as f:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=keys, restval="")
    w.writeheader()
    w.writerows(rows)
print(f"готово за {time.time() - t0:.0f} с:", OUT / "fig_cascade_Rb.png")
