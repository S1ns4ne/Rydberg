"""Водород: времена жизни при T = 0, 77, 300, 600 К и сверка с литературой.

Запуск: python scripts/hydrogen_validation.py      (~5-10 минут)
Выход в results/:
    lifetimes_H.csv        — таблица скоростей и времён жизни
    validation_H.md        — таблицы сверки
    fig_lifetimes_H.png    — tau_0 и tau_eff от n
    fig_bbr_vs_cg_H.png    — BBR-скорость / асимптотика Cooke-Gallagher
    fig_rates_30s_H.png    — аналог рис. 1 из Beterov 2009 для водорода 30s
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rydberg.lifetime import decay_rates, bbr_rate_cooke_gallagher
from rydberg.rates import transitions, rate_coefficient, nbar, MU_H
from rydberg.radial import radial_integral
from rydberg.continuum import ionization_rate

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
NS = list(range(10, 81, 5))
LS = {0: "s", 1: "p", 2: "d"}
TS = (77, 300, 600)
COL = {0: "#257de0", 1: "#f47230", 2: "#00b894"}          # фиксированный порядок цветов
TCOL = {77: "#257de0", 300: "#f47230", 600: "#00b894"}

# ---------- 1. скан ----------
rows = []
for l in LS:
    for n in NS:
        row = {"n": n, "l": LS[l], "tau0_us": decay_rates(n, l, 0).tau_0 * 1e6}
        for T in TS:
            d = decay_rates(n, l, T)
            ion = ionization_rate(n, l, T)
            row[f"bbr_bound_{T}"] = d.bbr
            row[f"ion_{T}"] = ion
            row[f"tau_eff_{T}_us"] = 1e6 / (d.total + ion)
            row[f"cg_{T}"] = bbr_rate_cooke_gallagher(n, T)
        rows.append(row)
        print(n, LS[l], f"tau0={row['tau0_us']:.2f} us  tau300={row['tau_eff_300_us']:.2f} us")

with open(OUT / "lifetimes_H.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ---------- 2. сверка ----------
md = ["# Водород: сверка с литературой\n"]
md.append("## 1. Коэффициенты Эйнштейна vs NIST (Wiese & Fuhr 2009)\n")
md.append("| переход | наш A, с⁻¹ | NIST, с⁻¹ | расхождение |\n|---|---|---|---|")
nist = [((2, 1, 1, 0), 6.2648e8, "2p→1s"), ((3, 0, 2, 1), 6.3143e6, "3s→2p"),
        ((3, 1, 1, 0), 1.6725e8, "3p→1s"), ((3, 2, 2, 1), 6.4651e7, "3d→2p"),
        ((4, 1, 1, 0), 6.8186e7, "4p→1s"), ((4, 2, 3, 1), 7.0376e6, "4d→3p"),
        ((4, 3, 3, 2), 1.3788e7, "4f→3d")]
for tr, ref, name in nist:
    a = rate_coefficient(*tr)
    md.append(f"| {name} | {a:.4e} | {ref:.4e} | {100 * (a / ref - 1):+.3f}% |")

md.append("\n## 2. Hogan 2016 (arXiv:1603.04432), водород 30s, 300 K\n")
R = abs(radial_integral(30, 0, 31, 1))
t = next(x for x in transitions(30, 0, 300) if (x.n, x.l) == (31, 1))
nb = nbar(MU_H * t.w, 300)
d30 = decay_rates(30, 0, 300)
md.append("| величина | наша | Hogan | комментарий |\n|---|---|---|---|")
md.append(f"| ⟨31p\\|r\\|30s⟩, a₀ | {R:.1f} | 316 | |")
md.append(f"| n̄(232 ГГц) | {nb:.2f} | 26 | у них округлено |")
md.append(f"| W(30s→31p), с⁻¹ | {t.W:.0f} | 2436 | при n̄=26 у нас {t.W / nb * 26:.0f} |")
md.append(f"| Γ_BBR(30s) связ., с⁻¹ | {d30.bbr:.0f} | ~12400 | у них «~», сумма по соседям |")

md.append("\n## 3. Скейлинг τ₀ ∝ n^γ (Saffman RMP ур. 9: γ ≈ 3)\n")
md.append("| серия | γ (фит n=30–80) |\n|---|---|")
for l in LS:
    nn = np.array([r["n"] for r in rows if r["l"] == LS[l] and r["n"] >= 30])
    tt = np.array([r["tau0_us"] for r in rows if r["l"] == LS[l] and r["n"] >= 30])
    md.append(f"| n{LS[l]} | {np.polyfit(np.log(nn), np.log(tt), 1)[0]:.3f} |")

md.append("\n## 4. BBR-скорость / Cooke–Gallagher 4α³kT/(3n²) при 300 K\n")
md.append("| n | s: связ. | s: +ион. | p: +ион. | d: +ион. |\n|---|---|---|---|---|")
for n in (10, 20, 30, 50, 80):
    r = {LS[l]: next(x for x in rows if x["n"] == n and x["l"] == LS[l]) for l in LS}
    q = lambda rr, ion=True: (rr["bbr_bound_300"] + (rr["ion_300"] if ion else 0)) / rr["cg_300"]
    md.append(f"| {n} | {q(r['s'], False):.3f} | {q(r['s']):.3f} | {q(r['p']):.3f} | {q(r['d']):.3f} |")
(OUT / "validation_H.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------- 3. графики ----------
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10})

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for l in LS:
    sel = [r for r in rows if r["l"] == LS[l]]
    ax[0].loglog([r["n"] for r in sel], [r["tau0_us"] for r in sel], "o-", ms=4,
                 color=COL[l], label=f"n{LS[l]}, T = 0")
    ax[0].loglog([r["n"] for r in sel], [r["tau_eff_300_us"] for r in sel], "s--", ms=4,
                 color=COL[l], label=f"n{LS[l]}, T = 300 K")
ax[0].set(xlabel="n", ylabel="τ, мкс", title="Водород: радиационное и эффективное τ")
ax[0].legend(fontsize=8)
sel = [r for r in rows if r["l"] == "s"]
ax[1].loglog([r["n"] for r in sel], [r["tau0_us"] for r in sel], "k-", label="T = 0")
for T in TS:
    ax[1].loglog([r["n"] for r in sel], [r[f"tau_eff_{T}_us"] for r in sel], "o-", ms=4,
                 color=TCOL[T], label=f"T = {T} K")
ax[1].set(xlabel="n", ylabel="τ_eff, мкс", title="Водород nS: зависимость от температуры")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_lifetimes_H.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 4.2))
for l in LS:
    sel = [r for r in rows if r["l"] == LS[l]]
    ax.plot([r["n"] for r in sel], [(r["bbr_bound_300"] + r["ion_300"]) / r["cg_300"] for r in sel],
            "o-", ms=4, color=COL[l], label=f"n{LS[l]}: связанные + континуум")
    ax.plot([r["n"] for r in sel], [r["bbr_bound_300"] / r["cg_300"] for r in sel],
            ":", color=COL[l], label=f"n{LS[l]}: только связанные")
ax.axhline(1, color="0.4", lw=1)
ax.set(xlabel="n", ylabel="Γ_BBR / Γ_Cooke–Gallagher", ylim=(0, 1.1),
       title="T = 300 K: численный расчёт vs асимптотика")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_bbr_vs_cg_H.png", dpi=150)

fig, ax = plt.subplots(figsize=(6, 4.2))
tr = [x for x in transitions(30, 0, 300) if x.l == 1]
down = [x for x in tr if x.w < 0]
ax.semilogy([x.n for x in down], [x.A for x in down], "o-", ms=4, color=COL[0], label="спонтанные")
ax.semilogy([x.n for x in tr if x.n <= 60], [x.W for x in tr if x.n <= 60], "s-", ms=4,
            color=COL[1], label="BBR, 300 K")
ax.set(xlabel="n′ (конечный уровень n′p)", ylabel="скорость, с⁻¹", ylim=(1, 1e5),
       title="Водород 30s → n′p (ср. рис. 1 Beterov 2009 для Rb)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig_rates_30s_H.png", dpi=150)
print("готово:", OUT)
