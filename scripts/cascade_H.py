"""Водород: каскад населённостей после старта из 30s и 50s при T = 300 К.

Запуск: python scripts/cascade_H.py
    (первый раз ~2 мин для 30s и ~6 мин для 50s с numba; дальше — из кэша results/cache_*.npz)
Выход в results/:
    fig_cascade_H.png   — P(t) стартового уровня, суммы по n0, n0±1, n0±2, ... и стоки
    cascade_H.csv       — те же группы в таблице (t в единицах tau_eff)
"""
import csv
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rydberg.kinetics import populations, group_populations, default_n_hi
from rydberg.lifetime import decay_rates

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
T = 300
STARTS = [(30, 0), (50, 0)]
L_MAX = 6
# категориальные цвета в фиксированном порядке (как в hydrogen_validation.py)
# (слоты 1-5 и 7 — уровни; 6 и 8 — стоки ion и above)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
SINK_COL = {"above": "#ec4647", "ion": "#008a17"}

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10})
fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))
rows = []
for k, (n0, l0) in enumerate(STARTS):
    t0 = time.time()
    tau = decay_rates(n0, l0, T, ionization=True).tau_eff
    s = np.linspace(0, 5, 201)                     # t / tau_eff
    P, labels, rm = populations(n0, l0, T, s * tau, l_max=L_MAX, return_matrix=True)
    g = group_populations(P, rm, n0, l0)
    print(f"{n0}{'spd'[l0]}: tau_eff = {tau * 1e6:.2f} мкс, базис {rm.n_levels} уровней "
          f"(n = 1..{default_n_hi(n0)}, l <= {L_MAX}), {time.time() - t0:.0f} с")
    print("   t = 5 tau:", ", ".join(f"{name}: {v[-1]:.3g}" for name, v in g.items()))
    for j in range(len(s)):
        rows.append({"start": labels[rm.index(n0, l0)], "t_over_tau": s[j], "t_us": s[j] * tau * 1e6,
                     **{name: v[j] for name, v in g.items()}})

    ax = axes[k, 0]
    names = [nm for nm in g if nm not in ("below", "above", "ion")]
    for c, name in zip(PALETTE, names):
        ax.semilogy(s, np.maximum(g[name], 1e-12), color=c, label=name)
    ax.semilogy(s, np.exp(-s), ":", color="0.35", lw=1.5, label="exp(−t/τ_eff)")
    ax.set(ylim=(1e-4, 1.5), xlabel="t / τ_eff", ylabel="вероятность",
           title=f"Старт {labels[rm.index(n0, l0)]}, T = {T} K: связанные уровни "
                 f"(τ_eff = {tau * 1e6:.1f} мкс)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

    ax = axes[k, 1]
    for name, c in SINK_COL.items():
        ax.plot(s, g[name], color=c, label={"above": f"above (n > {default_n_hi(n0)} или l > {L_MAX})",
                                            "ion": "ion (фотоионизация)"}[name])
    ax.set(ylim=(0, None), xlabel="t / τ_eff", ylabel="вероятность",
           title=f"Старт {labels[rm.index(n0, l0)]}: стоки (below = 0: n_lo = 1)")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)

fig.tight_layout()
fig.savefig(OUT / "fig_cascade_H.png", dpi=150)
with open(OUT / "cascade_H.csv", "w", newline="") as f:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=keys, restval="")
    w.writeheader()
    w.writerows(rows)
print("готово:", OUT / "fig_cascade_H.png")
