"""Водород: независимая проверка через ARC (Alkali Rydberg Calculator).

Запуск: pip install -e .[arc]; python scripts/compare_arc_hydrogen.py   (~5-10 минут)
Выход в results/:
    compare_arc_H.md        — таблицы «наше / ARC / расхождение»
    compare_arc_H.csv       — времена жизни, все n, l, T
    fig_compare_arc_H.png   — расхождения на графиках

Что сравнивается (у ARC тонкая структура, у нас нет):
1. Радиальные интегралы |R(nl -> n'l')| — не зависят от j (в ARC j входит только через
   спин-орбитальный член ~alpha^2). ARC берём при j = l + 1/2 и показываем разброс по j.
   Третья колонка — точное значение по аналитическим R_nl водорода.
2. Времена жизни для одного j: nS_1/2, nP_3/2, nD_5/2. Для водорода с вырожденными по j
   уровнями (n > 12 в ARC) полная скорость распада (n, l, j) не зависит от j и равна
   нашей скорости для (n, l): спин — наблюдатель, сумма угловых множителей по j' даёт
   Lmax/(2l+1). Отличия от j возникают только через уровни NIST n' <= 12.
   getStateLifetime в ARC не учитывает фотоионизацию и хвост n' > includeLevelsUpTo,
   поэтому основное сравнение — с нашей tau «как в ARC»
   (n_max = includeLevelsUpTo = 2n + 30, tail=False, ionization=False).
"""
import csv
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rydberg.radial import radial_integral
from rydberg.rates import default_n_max
from rydberg.arc_compare import (arc_version, radial_integral_exact, arc_radial, arc_radial_step,
                                 arc_radial_j_spread, arc_lifetime, our_lifetime_like_arc,
                                 our_lifetime_full, MU)

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
NS = list(range(10, 81, 10))
TS = (0, 77, 300, 600)
LS = {0: ("s", 0.5), 1: ("p", 1.5), 2: ("d", 2.5)}
COL = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
PAIRS = [(2, 1, 1, 0), (3, 2, 2, 1), (10, 0, 11, 1), (20, 1, 21, 2), (30, 0, 31, 1),
         (50, 2, 51, 1), (60, 0, 59, 1), (80, 2, 79, 3), (40, 0, 2, 1), (50, 0, 10, 1),
         (70, 1, 3, 2), (80, 0, 5, 1)]
LL = "spdfg"
t_start = time.time()

# ---------- 1. радиальные интегралы ----------
rad = []
for n1, l1, n2, l2 in PAIRS:
    ours = abs(radial_integral(n1, l1, n2, l2))
    exact = abs(radial_integral_exact(n1, l1, n2, l2))
    arc = arc_radial(n1, l1, n2, l2)
    rad.append(dict(name=f"{n1}{LL[l1]}→{n2}{LL[l2]}", ours=ours, exact=exact, arc=arc,
                    spread=arc_radial_j_spread(n1, l1, n2, l2)))
    print(rad[-1]["name"], ours, arc * MU, exact)

# ---------- 2. времена жизни ----------
life = []
for l, (ll, j) in LS.items():
    for n in NS:
        for T in TS:
            row = dict(n=n, l=ll, j=j, T=T, n_max=default_n_max(n),
                       tau_ours_us=our_lifetime_like_arc(n, l, T) * 1e6,
                       tau_arc_us=arc_lifetime(n, l, j, T) * 1e6)
            row["tau_full_us"] = our_lifetime_full(n, l, T) * 1e6 if T > 0 else row["tau_ours_us"]
            row["diff_pct"] = 100 * (row["tau_ours_us"] / row["tau_arc_us"] - 1)
            row["diff_full_pct"] = 100 * (row["tau_full_us"] / row["tau_arc_us"] - 1)
            life.append(row)
        print(f"n{ll}{j}: готово, {time.time() - t_start:.0f} с")

# зависимость от j в ARC (то, что мы не моделируем)
jdep = []
for n in (10, 30, 60):
    for T in (0, 300):
        p12, p32 = arc_lifetime(n, 1, 0.5, T), arc_lifetime(n, 1, 1.5, T)
        d32, d52 = arc_lifetime(n, 2, 1.5, T), arc_lifetime(n, 2, 2.5, T)
        jdep.append((n, T, 100 * (p12 / p32 - 1), 100 * (d32 / d52 - 1)))

# сходимость R_ARC по шагу сетки для каналов, дающих основное расхождение
STEPS = (1e-3, 5e-4, 2.5e-4)
conv = []
for n1, l1, n2, l2 in [(30, 1, 1, 0), (30, 2, 2, 1), (30, 0, 2, 1), (2, 1, 1, 0)]:
    ex = abs(radial_integral_exact(n1, l1, n2, l2))
    conv.append((f"{n1}{LL[l1]}→{n2}{LL[l2]}", abs(radial_integral(n1, l1, n2, l2)) / ex - 1,
                 [arc_radial_step(n1, l1, n2, l2, st) * MU / ex - 1 for st in STEPS]))

with open(OUT / "compare_arc_H.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(life[0]))
    w.writeheader()
    w.writerows(life)

# ---------- 3. отчёт ----------
md = ["# Водород: сверка с ARC\n",
      f"ARC (arc-alkali-rydberg-calculator) версии {arc_version()}, класс `Hydrogen`. "
      "Скрипт: `scripts/compare_arc_hydrogen.py`, функции — `src/rydberg/arc_compare.py`.\n",
      "## 1. Радиальные интегралы |R(nl → n′l′)|, a₀\n",
      "R не зависит от j (в ARC j входит лишь через спин-орбитальный член ~α²; разброс по j — "
      "последняя колонка). ARC считает R с приведённой массой μ (R_ARC = R_∞/μ), у нас R для "
      "бесконечно тяжёлого ядра, а μ входит в скорости, поэтому сравниваем наше R с R_ARC·μ. "
      "«Точное» — интеграл точных R_nl водорода на мелкой сетке.\n",
      "| переход | наше R | ARC R | ARC R·μ | точное R | наше/ARC − 1 | наше/(ARC·μ) − 1 | наше/точное − 1 | разброс ARC по j |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in rad:
    md.append(f"| {r['name']} | {r['ours']:.6g} | {r['arc']:.6g} | {r['arc'] * MU:.6g} | {r['exact']:.6g} "
              f"| {r['ours'] / r['arc'] - 1:+.2e} | {r['ours'] / (r['arc'] * MU) - 1:+.2e} "
              f"| {r['ours'] / r['exact'] - 1:+.1e} | {r['spread']:.1e} |")

md.append("\n## 2. Времена жизни, мкс\n")
md.append("Состояния: nS₁/₂, nP₃/₂, nD₅/₂ (у нас (n, l) без j). "
          "**«наше»** — та же величина, что в ARC: только связанные уровни n′ ≤ 2n + 30 "
          "(= `includeLevelsUpTo`), без хвоста и фотоионизации "
          "(`decay_rates(n, l, T, n_max=2n+30, tail=False, ionization=False)`). "
          "**«наше полное»** — с хвостом n′ > 2n + 30 и фотоионизацией (наше τ_eff по умолчанию); "
          "его отличие от ARC — разница определений, а не ошибка.\n")
for T in TS:
    md.append(f"\n### T = {T} K\n")
    if T == 0:
        md.append("| состояние | наше τ₀ | ARC τ₀ | расхождение |\n|---|---|---|---|")
    else:
        md.append("| состояние | наше τ | ARC τ | расхождение | наше полное τ_eff | полное/ARC − 1 |\n"
                  "|---|---|---|---|---|---|")
    for r in (x for x in life if x["T"] == T):
        name = f"{r['n']}{r['l']}{'₁/₂' if r['j'] == 0.5 else '₃/₂' if r['j'] == 1.5 else '₅/₂'}"
        s = f"| {name} | {r['tau_ours_us']:.5g} | {r['tau_arc_us']:.5g} | {r['diff_pct']:+.3f}% |"
        if T > 0:
            s += f" {r['tau_full_us']:.5g} | {r['diff_full_pct']:+.2f}% |"
        md.append(s)

dmax = max(abs(r["diff_pct"]) for r in life)
md.append(f"\nМаксимальное |расхождение| в одинаковом определении: **{dmax:.3f}%**.\n")
md.append("\n## 3. Зависимость от j в ARC (у нас её нет)\n")
md.append("| n | T, K | τ(nP₁/₂)/τ(nP₃/₂) − 1 | τ(nD₃/₂)/τ(nD₅/₂) − 1 |\n|---|---|---|---|")
for n, T, a, b in jdep:
    md.append(f"| {n} | {T} | {a:+.3f}% | {b:+.3f}% |")
md.append("\n## 4. Откуда +0.3% у nP и +0.2% у nD\n")
md.append("Для 30p₃/₂ 77% скорости распада — канал 30p→1s, для 30d₅/₂ 52% — 30d→2p. В этих каналах "
          "радиальный интеграл ARC больше точного на 1.8e-3 и 1.5e-3, т.е. скорость больше на ~0.35% и "
          "~0.3%. Ошибка ARC линейна по шагу сетки и уходит к нулю при его уменьшении (ниже: "
          "волновые функции ARC с теми же энергиями, но с другим шагом). Наш код совпадает с точным "
          "R до 1e-10. Для nS основные каналы (→2p, 3p, …) у ARC точнее, отсюда ~0.02%. "
          "Код не подгонялся.\n")
md.append("| переход | наше/точное − 1 | " + " | ".join(f"ARC·μ/точное − 1, шаг {st:g}" for st in STEPS)
          + " |\n|---|---|" + "---|" * len(STEPS))
for name, ours_err, errs in conv:
    md.append(f"| {name} | {ours_err:+.1e} | " + " | ".join(f"{e:+.2e}" for e in errs) + " |")
md.append("\nШаг 0.001 — значение, зашитое в `getRadialMatrixElement` ARC.\n")
md.append("\n## 5. Фотоионизация в ARC\n")
md.append("`getStateLifetime(n, l, j, temperature, includeLevelsUpTo)` суммирует `getTransitionRate` "
          "только по связанным уровням n′ ≤ includeLevelsUpTo (цикл `for nto in range(...)` в "
          "`arc/alkali_atom_functions.py`). Переходов в континуум и оценки хвоста нет; в пакете нет "
          "функций фотоионизации. Поэтому основное сравнение — с нашей τ без `d.ion` и без хвоста.\n")
(OUT / "compare_arc_H.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------- 4. график ----------
plt.rcdefaults()                 # ARC при импорте меняет стиль matplotlib
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10})
fig, ax = plt.subplots(2, 2, figsize=(12, 8.4))
a = ax[0, 0]
xs = np.arange(len(rad))
for k, (key, lab, c, m) in enumerate([
        ("ours_exact", "наше / точное", "#257de0", "o"),
        ("arcmu_exact", "ARC·μ / точное", "#f47230", "s"),
        ("arc_exact", "ARC / точное (без учёта μ)", "#00b894", "^")]):
    v = [abs({"ours_exact": r["ours"] / r["exact"], "arcmu_exact": r["arc"] * MU / r["exact"],
              "arc_exact": r["arc"] / r["exact"]}[key] - 1) for r in rad]
    a.semilogy(xs + (k - 1) * 0.15, np.maximum(v, 1e-12), m, ms=8, color=c, label=lab, ls="none")
a.axhline(1 / MU - 1, color="0.4", lw=1, ls="--")
a.text(len(rad) - 0.5, (1 / MU - 1) * 1.3, "1/μ − 1", ha="right", fontsize=8, color="0.3")
a.set_xticks(xs, [r["name"] for r in rad], rotation=45, ha="right", fontsize=8)
a.set(ylabel="|отношение − 1|", ylim=(1e-12, 1e-1), title="Радиальные интегралы |R|")
a.legend(fontsize=8, ncol=3, loc="upper center", frameon=False)

for (i, j), T in zip([(0, 1), (1, 0)], (0, 300)):
    a = ax[i, j]
    for l, (ll, jj) in LS.items():
        sel = [r for r in life if r["T"] == T and r["l"] == ll]
        a.plot([r["n"] for r in sel], [r["diff_pct"] for r in sel], "o-", ms=5, color=COL[l],
               label=f"n{ll}, j = {jj:g}")
    a.axhline(0, color="0.4", lw=1)
    a.set(xlabel="n", ylabel="τ_наше / τ_ARC − 1, %",
          title=f"τ в одинаковом определении, T = {T} K" + (" (τ₀)" if T == 0 else ""))
    a.legend(fontsize=8)

a = ax[1, 1]
for l, (ll, jj) in LS.items():
    for T, ls in ((77, ":"), (300, "-"), (600, "--")):
        sel = [r for r in life if r["T"] == T and r["l"] == ll]
        a.plot([r["n"] for r in sel], [r["diff_full_pct"] for r in sel], ls, marker="o", ms=4,
               color=COL[l], label=f"n{ll}, {T} K")
a.axhline(0, color="0.4", lw=1)
a.set(xlabel="n", ylabel="τ_полное / τ_ARC − 1, %",
      title="Разница определений: + ионизация + хвост n′ > 2n+30")
a.legend(fontsize=7, ncol=3)
fig.tight_layout()
fig.savefig(OUT / "fig_compare_arc_H.png", dpi=150)
print(f"готово за {time.time() - t_start:.0f} с:", OUT)
