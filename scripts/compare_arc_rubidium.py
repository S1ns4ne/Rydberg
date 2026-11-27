"""Рубидий-87: сверка с ARC (Rubidium87) и экспериментом.

Запуск: pip install -e .[arc]; python scripts/compare_arc_rubidium.py
    (первый раз ~10 мин: ARC считает свои матричные элементы и кладёт их в ~/.arc-data)
Выход в results/: compare_arc_Rb.md, compare_arc_Rb.csv, fig_compare_arc_Rb.png

Что сравнивается:
1. Энергии (n, l, j), n = 5..80, l = 0..3: atoms.energy и Rubidium87().getEnergy.
2. Радиальные интегралы для шести пар: наши model (с поляризацией остова в дипольном
   операторе и с оператором r), coulomb; ARC с литературными |d| и без них.
   Разложение разницы model - ARC: дипольный оператор + внутренняя граница r_inner.
3. tau(nS1/2, nP1/2, nP3/2, nD3/2, nD5/2), n = 10..80, T = 0 и 300 K, в определении ARC:
   связанные уровни n' <= 2n + 30, без хвоста и фотоионизации.
4. 300 K: наше model / наше coulomb / ARC / эксперимент.
5. Каналы распада 30S, 30P3/2, 30D5/2: откуда разница.
"""
import csv
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rydberg import atoms, alkali
from rydberg.arc_compare import arc_version
from rydberg.arc_compare_rb import (arc_energy, arc_radial, arc_has_literature, arc_lifetime,
                                    our_lifetime, radial_integral_variant, channels)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
HARTREE_GHZ = 6579683.920502
LL = "SPDFG"
STATES = {"S1/2": (0, 1), "P1/2": (1, 1), "P3/2": (1, 3), "D3/2": (2, 3), "D5/2": (2, 5)}
COL = {"S1/2": "#257de0", "P1/2": "#f47230", "P3/2": "#f2a600", "D3/2": "#00b894", "D5/2": "#6a4ce2"}
NS = list(range(10, 81, 10))
TS = (0, 300)
PAIRS = [((5, 0, 1), (5, 1, 3)), ((30, 0, 1), (5, 1, 3)), ((30, 0, 1), (30, 1, 3)),
         ((50, 2, 5), (51, 1, 3)), ((40, 1, 3), (4, 2, 5)), ((60, 0, 1), (59, 1, 1))]
t_start = time.time()


def name(n, l, j2):
    return f"{n}{LL[l]}{j2}/2"


# ---------- 1. энергии ----------
energies = []
for l in range(4):
    for j2 in (2 * l - 1, 2 * l + 1):
        if j2 <= 0:
            continue
        for n in range(max(5, atoms.n_min(l)), 81):
            e_our, e_arc = atoms.energy(n, l, j2), arc_energy(n, l, j2)
            energies.append(dict(n=n, l=l, j2=j2, ours=e_our, arc=e_arc,
                                 rel=e_our / e_arc - 1, dGHz=(e_our - e_arc) * HARTREE_GHZ))
print(f"энергии: {time.time() - t_start:.0f} с")

# ---------- 2. радиальные интегралы ----------
rad = []
for a, b in PAIRS:
    r = dict(name=f"{name(*a)}–{name(*b)}",
             model=radial_integral_variant(*a, *b),
             model_r=radial_integral_variant(*a, *b, core_dipole=False),
             model_r_rc=radial_integral_variant(*a, *b, core_dipole=False, r_inner=atoms.R_CORE),
             coulomb=radial_integral_variant(*a, *b, kind="coulomb"),
             arc_lit=arc_radial(*a, *b), arc_num=arc_radial(*a, *b, use_literature=False),
             has_lit=arc_has_literature(*a, *b))
    rad.append(r)
print(f"радиальные интегралы: {time.time() - t_start:.0f} с")

# ---------- 3. времена жизни ----------
life = []
for sname, (l, j2) in STATES.items():
    for n in NS:
        for T in TS:
            row = dict(state=sname, n=n, T=T,
                       model_us=our_lifetime(n, l, j2, T, "model") * 1e6,
                       coulomb_us=our_lifetime(n, l, j2, T, "coulomb") * 1e6,
                       arc_us=arc_lifetime(n, l, j2, T) * 1e6)
            life.append(row)
    print(f"{sname}: {time.time() - t_start:.0f} с")

# ---------- 4. эксперимент 300 K ----------
exp = []
for line in open(ROOT / "data/experiment_Rb_300K.txt"):
    if line.startswith("#") or not line.strip():
        continue
    s, n, t = line.split()
    for sname, (l, j2) in STATES.items():
        if sname[0] == s:
            n = int(n)
            exp.append(dict(state=sname, n=n, exp_us=float(t),
                            model_us=our_lifetime(n, l, j2, 300, "model") * 1e6,
                            coulomb_us=our_lifetime(n, l, j2, 300, "coulomb") * 1e6,
                            arc_us=arc_lifetime(n, l, j2, 300) * 1e6,
                            model_full_us=alkali.decay_rates(n, l, j2, 300, ionization=True)
                            .tau_eff * 1e6))
print(f"эксперимент: {time.time() - t_start:.0f} с")

# ---------- 5. каналы распада ----------
chan = {s: channels(*s, T=0) for s in [(30, 0, 1), (30, 1, 3), (30, 2, 5)]}

with open(OUT / "compare_arc_Rb.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(life[0]))
    w.writeheader()
    w.writerows(life)

# ---------- отчёт ----------
md = ["# Рубидий-87: сверка с ARC\n",
      f"ARC {arc_version()}, класс `Rubidium87`. Скрипт `scripts/compare_arc_rubidium.py`, "
      "функции — `src/rydberg/arc_compare_rb.py`.\n",
      "**Чем отличаются модели.** ARC решает уравнение в том же модельном потенциале "
      "(Marinescu 1994, те же параметры) + спин-орбитальный член, интегрирует до "
      "r_c = α_c^(1/3) ≈ 2.09 a₀ и берёт дипольный оператор r. Наша **model**: тот же потенциал "
      "без спин-орбиты, граница 0.5 a₀, оператор r·[1 − α_c/r³(1 − e^(−(r/r_c)³))] "
      "(поляризация остова). Наша **coulomb**: потенциал −1/r, граница r_c, оператор r. "
      "Энергии везде из квантовых дефектов (нижние уровни — NIST).\n"]

md.append("## 1. Энергии уровней\n")
md.append("| серия | n | max \\|E_наше/E_ARC − 1\\| | max \\|ΔE\\|, МГц | где max |\n|---|---|---|---|---|")
for l in range(4):
    for j2 in (2 * l - 1, 2 * l + 1):
        sel = [e for e in energies if e["l"] == l and e["j2"] == j2]
        if not sel:
            continue
        big = max(sel, key=lambda e: abs(e["dGHz"]))
        md.append(f"| n{LL[l]}{j2}/2 | {sel[0]['n']}…80 | {max(abs(e['rel']) for e in sel):.1e} "
                  f"| {abs(big['dGHz']) * 1e3:.1f} | n = {big['n']} |")
md.append("\nУровни с |E_наше/E_ARC − 1| > 10⁻⁶ и откуда взята энергия (ARC берёт NIST для всех "
          "n < 8, `minQuantumDefectN = 8`; у нас NIST только для уровней из `atoms.NIST_LEVELS`):\n")
md.append("| уровень | наше | ARC | E_наше/E_ARC − 1 | ΔE, ГГц |\n|---|---|---|---|---|")
for e in energies:
    if abs(e["rel"]) > 1e-6:
        src = "NIST" if (e["n"], e["l"], e["j2"]) in atoms.NIST_LEVELS else "кв. дефекты"
        md.append(f"| {name(e['n'], e['l'], e['j2'])} | {src} | {'NIST' if e['n'] < 8 else 'кв. дефекты'} "
                  f"| {e['rel']:+.1e} | {e['dGHz']:+.2f} |")
md.append("\n* Ридберговские серии: остаток 1.6·10⁻⁷ — разница постоянной Ридберга "
          "(у нас R_Rb = 109736.605 см⁻¹, у ARC R∞·(M − mₑ)/M).\n"
          "* nS при n = 9…11: 1–3·10⁻⁶ — разные квантовые дефекты (у нас Mack 2011: "
          "δ₀ = 3.1311807, δ₂ = 0.1787; в ARC 3.1311804, 0.1784).\n"
          "* 8S: у нас NIST, у ARC — квантовые дефекты (для n = 8 формула ошибается на 10⁻⁴).\n"
          "* 7D, 5F…7F: у нас квантовые дефекты (в `atoms.NIST_LEVELS` этих уровней нет), "
          "у ARC — NIST; формула ошибается на 3·10⁻⁵…5·10⁻⁴. На времена жизни ридберговских уровней "
          "это почти не влияет (частоты переходов nl → 7D меняются на ~10⁻³), но таблицу NIST "
          "стоит дополнить. Код не менял: это данные, а не подгонка, — решение за автором модели.\n"
          "* Остальные нижние уровни (NIST с обеих сторон) совпадают до ≤ 26 МГц.\n")

md.append("## 2. Радиальные интегралы |R|, a₀\n")
md.append("| пара | model | model, оператор r | model, оператор r, граница r_c | coulomb "
          "| ARC (литература) | ARC (численно) | есть в литературе ARC |\n|---|---|---|---|---|---|---|---|")
for r in rad:
    md.append(f"| {r['name']} | {r['model']:.5g} | {r['model_r']:.5g} | {r['model_r_rc']:.5g} "
              f"| {r['coulomb']:.5g} | {r['arc_lit']:.5g} | {r['arc_num']:.5g} | "
              f"{'да' if r['has_lit'] else 'нет'} |")
md.append("\nОтношение к ARC (численно):\n")
md.append("| пара | model | model, r | model, r, r_c | coulomb | ARC литература |\n|---|---|---|---|---|---|")
for r in rad:
    q = lambda k: f"{r[k] / r['arc_num'] - 1:+.2%}"
    md.append(f"| {r['name']} | {q('model')} | {q('model_r')} | {q('model_r_rc')} | {q('coulomb')} "
              f"| {q('arc_lit')} |")
md.append("\n* Ридберг–ридберг (30S–30P, 50D–51P, 60S–59P): все модели и ARC совпадают до ~10⁻⁴ — "
          "интеграл набирается на больших r, где потенциал кулоновский.\n"
          "* Переходы в 5P и 4D набираются у остова. Наша model **с оператором r и границей r_c "
          "воспроизводит ARC до 0.1%** — значит, ARC = «модельный потенциал + граница r_c + оператор r». "
          "Разница model − ARC складывается из поправки на поляризацию остова в операторе "
          "(для 5S–5P −5.6%, для 30S–5P +2.8%, для 40P–4D +8.6%) и границы 0.5 a₀ вместо r_c.\n"
          "* **Литературные значения** в ARC (`rubidium_literature_dme.csv`) есть только для пар, "
          "где оба уровня n ≤ 8 (5s…8s, 5p…8p, 4d…6d, 4f). Из шести пар это только 5S1/2–5P3/2: "
          "там ARC подставляет экспериментальный |⟨5S‖d‖5P3/2⟩| = 5.978 (Steck), что в радиальной "
          "форме даёт 5.177 a₀. Наша model даёт 5.152 (−0.5%), численный ARC — 5.573 (+7.6%), "
          "coulomb — 5.393 (+4.2%). Для времён жизни ридберговских уровней (n ≥ 10) литературные "
          "значения не используются вовсе: таких пар в файле нет.\n")

md.append("## 3. Времена жизни (определение ARC: n′ ≤ 2n + 30, без хвоста и ионизации), мкс\n")
for T in TS:
    md.append(f"\n### T = {T} K\n")
    md.append("| состояние | model | coulomb | ARC | model/ARC − 1 | coulomb/ARC − 1 |\n|---|---|---|---|---|---|")
    for r in (x for x in life if x["T"] == T):
        md.append(f"| {r['n']}{r['state']} | {r['model_us']:.4g} | {r['coulomb_us']:.4g} | {r['arc_us']:.4g} "
                  f"| {r['model_us'] / r['arc_us'] - 1:+.1%} | {r['coulomb_us'] / r['arc_us'] - 1:+.1%} |")
md.append("\n### Сводка: отношение к ARC, n = 30…80\n")
md.append("| состояние | T, K | model/ARC | coulomb/ARC |\n|---|---|---|---|")
for sname in STATES:
    for T in TS:
        sel = [r for r in life if r["state"] == sname and r["T"] == T and r["n"] >= 30]
        qm = [r["model_us"] / r["arc_us"] for r in sel]
        qc = [r["coulomb_us"] / r["arc_us"] for r in sel]
        md.append(f"| {sname} | {T} | {min(qm):.3f}…{max(qm):.3f} | {min(qc):.3f}…{max(qc):.3f} |")

md.append("\n## 4. Эксперимент, 300 K (Nascimento 2006: nS, nD; de Oliveira 2002: nP)\n")
md.append("τ в определении ARC (без хвоста и ионизации); «model полн.» — наше τ_eff с хвостом "
          "и фотоионизацией. Последние строки: среднее отношение теория/эксперимент ± разброс.\n")
md.append("| состояние | эксперимент | model | coulomb | ARC | model полн. |\n|---|---|---|---|---|---|")
for r in exp:
    md.append(f"| {r['n']}{r['state']} | {r['exp_us']:.3g} | {r['model_us']:.3g} | {r['coulomb_us']:.3g} "
              f"| {r['arc_us']:.3g} | {r['model_full_us']:.3g} |")
md.append("\n| серия | model/эксп. | coulomb/эксп. | ARC/эксп. | model полн./эксп. |\n|---|---|---|---|---|")
for sname in STATES:
    sel = [r for r in exp if r["state"] == sname]
    cells = []
    for k in ("model_us", "coulomb_us", "arc_us", "model_full_us"):
        q = np.array([r[k] / r["exp_us"] for r in sel])
        cells.append(f"{q.mean():.3f} ± {q.std():.3f}")
    md.append(f"| {sname} ({len(sel)}) | " + " | ".join(cells) + " |")

md.append("\n## 5. Откуда расхождение: главные каналы распада при T = 0\n")
md.append("Скорости, с⁻¹; доля — от полной скорости в нашей model.\n")
md.append("| уровень → | доля | model | coulomb | ARC | model/ARC | coulomb/ARC |\n|---|---|---|---|---|---|---|")
for s, (rows_, tot, arc_tot) in chan.items():
    for n2, l2, jj2, frac, r_, a_ in rows_:
        md.append(f"| {name(*s)} → {name(n2, l2, jj2)} | {frac:.0%} | {r_['model']:.4g} | "
                  f"{r_['coulomb']:.4g} | {a_:.4g} | {r_['model'] / a_:.3f} | {r_['coulomb'] / a_:.3f} |")
    md.append(f"| **{name(*s)}: всего** | | {tot['model']:.4g} | {tot['coulomb']:.4g} | {arc_tot:.4g} "
              f"| {tot['model'] / arc_tot:.3f} | {tot['coulomb'] / arc_tot:.3f} |")
(OUT / "compare_arc_Rb.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------- график ----------
plt.rcdefaults()                 # ARC при импорте меняет стиль matplotlib
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10})
fig, ax = plt.subplots(2, 2, figsize=(12, 10.5))
a = ax[0, 0]
for sname, (l, j2) in STATES.items():
    sel = [e for e in energies if e["l"] == l and e["j2"] == j2]
    a.semilogy([e["n"] for e in sel], [max(abs(e["rel"]), 1e-12) for e in sel], "o-", ms=3,
               color=COL[sname], label=f"n{sname}")
a.set(xlabel="n", ylabel="|E_наше / E_ARC − 1|", title="Энергии уровней", ylim=(1e-9, 1e-3))
a.legend(fontsize=8, ncol=3)

a = ax[0, 1]
xs = np.arange(len(rad))
for k, (key, lab, c, m) in enumerate([
        ("model", "model", "#257de0", "o"), ("model_r", "model, оператор r", "#f47230", "s"),
        ("model_r_rc", "model, оператор r, граница r_c", "#00b894", "^"),
        ("coulomb", "coulomb", "#6a4ce2", "D"), ("arc_lit", "ARC с литературой", "#ec4647", "x")]):
    a.plot(xs + (k - 2) * 0.12, [100 * (r[key] / r["arc_num"] - 1) for r in rad], m, ms=8, color=c,
           label=lab, ls="none")
a.axhline(0, color="0.4", lw=1)
a.set_xticks(xs, [r["name"] for r in rad], rotation=30, ha="right", fontsize=8)
a.set(ylabel="R / R_ARC(численно) − 1, %", title="Радиальные интегралы")
a.legend(fontsize=8)

for a, T in zip((ax[1, 0], ax[1, 1]), TS):
    for sname in STATES:
        sel = [r for r in life if r["state"] == sname and r["T"] == T]
        a.plot([r["n"] for r in sel], [r["model_us"] / r["arc_us"] for r in sel], "o-", ms=4,
               color=COL[sname], label=f"{sname} model")
        a.plot([r["n"] for r in sel], [r["coulomb_us"] / r["arc_us"] for r in sel], "--",
               color=COL[sname], lw=1.5, label=f"{sname} coulomb")
    a.axhline(1, color="0.4", lw=1)
    a.set(xlabel="n", ylabel="τ_наше / τ_ARC", title=f"Времена жизни, T = {T} K (определение ARC)")
    a.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_compare_arc_Rb.png", dpi=150)
print(f"готово за {time.time() - t_start:.0f} с")
