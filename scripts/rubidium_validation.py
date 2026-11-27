"""Рубидий-87: времена жизни ридберговских уровней и сверка с Beterov 2009 и экспериментом.

Запуск: python scripts/rubidium_validation.py     (~10-20 мин без numba)
Вход:  data/beterov2009_tableVII_Rb.txt, data/experiment_Rb_300K.txt
Выход: results/lifetimes_Rb.csv, results/validation_Rb.md, results/fig_*_Rb.png

Две модели волновых функций:
  model   — модельный потенциал Marinescu 1994 + поляризация остова в дипольном операторе;
  coulomb — кулоновское приближение (энергии из квантовых дефектов, обрыв у остова).
Для сравнения с Beterov считаем в их определении: только связанные уровни, без
фотоионизации (её вклад оценён отдельно).
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rydberg import alkali

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
STATES = {"S1/2": (0, 1), "P1/2": (1, 1), "P3/2": (1, 3), "D3/2": (2, 3), "D5/2": (2, 5)}
TS = (0, 77, 300, 600)
KINDS = ("model", "coulomb")
COL = {"S1/2": "#257de0", "P1/2": "#f47230", "P3/2": "#f2a600", "D3/2": "#00b894", "D5/2": "#008a17"}

# ---------- данные ----------
bet = {}
for line in open(ROOT / "data/beterov2009_tableVII_Rb.txt"):
    if line.startswith("#") or not line.strip():
        continue
    v = line.split()
    n, T = int(v[0]), int(v[1])
    for name, val in zip(STATES, v[2:]):
        bet[(name, n, T)] = float(val)
exp = {"S": [], "P": [], "D": []}
for line in open(ROOT / "data/experiment_Rb_300K.txt"):
    if line.startswith("#") or not line.strip():
        continue
    s, n, t = line.split()
    exp[s].append((int(n), float(t)))


def tau_us(name, n, T, kind):
    l, j2 = STATES[name]
    return alkali.decay_rates(n, l, j2, T, kind=kind).tau_eff * 1e6


# ---------- 1. скан и сравнение с таблицей VII ----------
rows = []
for n in range(10, 81, 5):
    for name in STATES:
        for T in TS:
            row = {"n": n, "state": name, "T": T, "beterov_us": bet[(name, n, T)]}
            for kind in KINDS:
                row[f"{kind}_us"] = tau_us(name, n, T, kind)
            rows.append(row)
    print("n =", n, "готово")
with open(OUT / "lifetimes_Rb.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ---------- 2. эксперимент при 300 K ----------
expcmp = {}
for s, pts in exp.items():
    for n, t in pts:
        for name in STATES:
            if name[0] == s:
                for kind in KINDS:
                    expcmp[(name, n, kind)] = tau_us(name, n, 300, kind)

# ---------- 3. фотоионизация (оценка вклада) ----------
ion = []
for n in (20, 40, 60, 80):
    for name in ("S1/2", "P3/2", "D5/2"):
        l, j2 = STATES[name]
        d = alkali.decay_rates(n, l, j2, 300, ionization=True)
        ion.append((n, name, d.ion, d.ion / d.total))

# ---------- отчёт ----------
md = ["# Рубидий-87: сверка с Beterov 2009 и экспериментом\n"]
md.append("Модели: **model** — модельный потенциал + поляризация остова; "
          "**coulomb** — кулоновское приближение. Определение τ как у Beterov: "
          "связанные уровни, без фотоионизации.\n")
md.append("## 1. Отношение τ(наше) / τ(Beterov, табл. VII), n = 10…80\n")
md.append("| состояние | T, K | model: мин…макс | model: n ≥ 30 | coulomb: мин…макс | coulomb: n ≥ 30 |")
md.append("|---|---|---|---|---|---|")
for name in STATES:
    for T in TS:
        sel = [r for r in rows if r["state"] == name and r["T"] == T]
        cells = []
        for kind in KINDS:
            q = np.array([r[f"{kind}_us"] / r["beterov_us"] for r in sel])
            q30 = np.array([r[f"{kind}_us"] / r["beterov_us"] for r in sel if r["n"] >= 30])
            cells += [f"{q.min():.3f}…{q.max():.3f}", f"{q30.mean():.3f}"]
        md.append(f"| {name} | {T} | " + " | ".join(cells) + " |")

md.append("\n## 2. Эксперимент, 300 K (Nascimento 2006: nS, nD; de Oliveira 2002: nP)\n")
md.append("Среднее отношение τ(теория)/τ(эксперимент) и среднеквадратичное отклонение, "
          "в скобках — число точек.\n")
md.append("| серия | model | coulomb | Beterov (их кривая) |\n|---|---|---|---|")
for name in STATES:
    pts = exp[name[0]]
    cells = []
    for kind in KINDS:
        q = np.array([expcmp[(name, n, kind)] / t for n, t in pts])
        cells.append(f"{q.mean():.3f} ± {q.std():.3f} ({len(q)})")
    qb = [bet[(name, n, 300)] / t for n, t in pts if (name, n, 300) in bet]
    cells.append(f"{np.mean(qb):.3f} ({len(qb)})" if qb else "—")
    md.append(f"| {name} | " + " | ".join(cells) + " |")

md.append("\n## 3. Вклад фотоионизации тепловым излучением, 300 K (model)\n")
md.append("| n | состояние | Γ_ion, с⁻¹ | доля в 1/τ_eff |\n|---|---|---|---|")
for n, name, g, fr in ion:
    md.append(f"| {n} | {name} | {g:.0f} | {100 * fr:.2f}% |")
(OUT / "validation_Rb.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------- графики ----------
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, T in zip(ax, (0, 300)):
    for name in STATES:
        sel = [r for r in rows if r["state"] == name and r["T"] == T]
        a.plot([r["n"] for r in sel], [r["model_us"] / r["beterov_us"] for r in sel], "o-",
               ms=3, color=COL[name], label=f"{name} model")
        a.plot([r["n"] for r in sel], [r["coulomb_us"] / r["beterov_us"] for r in sel], "--",
               color=COL[name], lw=1.5, label=f"{name} coulomb")
    a.axhline(1, color="0.4", lw=1)
    a.set(xlabel="n", title=f"T = {T} K")
ax[0].set_ylabel("τ(наше) / τ(Beterov 2009)")
ax[1].legend(fontsize=7, ncol=2)
fig.suptitle("Rb: сравнение с таблицей VII Beterov 2009 (сплошные — модельный потенциал, "
             "пунктир — кулоновское приближение)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_vs_beterov_Rb.png", dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, s in zip(ax, "SPD"):
    nn = [n for n, _ in exp[s]]
    a.plot(nn, [t for _, t in exp[s]], "ks", ms=5, label="эксперимент")
    a.errorbar(nn, [t for _, t in exp[s]], yerr=1.0, fmt="none", ecolor="k", lw=1)
    for name in STATES:
        if name[0] != s:
            continue
        a.plot(nn, [expcmp[(name, n, "model")] for n in nn], "-", color=COL[name],
               label=f"{name} model")
        a.plot(nn, [expcmp[(name, n, "coulomb")] for n in nn], "--", color=COL[name], lw=1.5,
               label=f"{name} coulomb")
        bn = [n for n in range(25, 50, 5) if min(nn) - 1 <= n <= max(nn) + 1]
        a.plot(bn, [bet[(name, n, 300)] for n in bn], "o", mfc="none", color=COL[name], ms=7,
               label=f"{name} Beterov")
    a.set(xlabel="n", ylabel="τ_eff, мкс", title=f"Rb n{s}, T = 300 K")
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_vs_experiment_Rb.png", dpi=150)

fig, a = plt.subplots(figsize=(6, 4.2))
tr, js = alkali.transitions(30, 0, 1, 300)
for jj, mk in ((1, "o"), (3, "s")):
    sel = [t for t, j in zip(tr, js) if j == jj and t.n <= 45]
    a.plot([t.n for t in sel if t.w < 0], [t.A for t in sel if t.w < 0], mk + "-", ms=4,
           color="#257de0", label=f"спонтанные → n′P{jj}/2")
    a.plot([t.n for t in sel], [t.W for t in sel], mk + "--", ms=4, color="#f47230",
           label=f"BBR 300 K → n′P{jj}/2")
a.set(xlabel="n′", ylabel="скорость, с⁻¹", ylim=(0, None),
      title="Rb 30S → n′P (ср. рис. 1 Beterov 2009)")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_rates_30s_Rb.png", dpi=150)
print("готово:", OUT)
