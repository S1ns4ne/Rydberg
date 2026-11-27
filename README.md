# rydberg — расчёты по ридберговским состояниям

Единицы внутри: атомные (ħ = m = e = 1, длина в a0, энергия в хартри).
На выходе скорости в с⁻¹, времена жизни в секундах.

## Установка (один раз)
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pip install -e .
    pip install -e .[fast]             # необязательно: numba, ускорение Нумерова ~100x
    pip install -e .[arc]              # необязательно: ARC для scripts/compare_arc_hydrogen.py

## Проверка, что всё работает
    pytest                             # ~120 тестов, ~20 с с numba

## Запуск
    python scripts/plot_wavefunctions.py
    python scripts/hydrogen_validation.py   # водород: τ(n, l, T) + сверка, ~7 мин (25 с с numba)
    python scripts/compare_arc_hydrogen.py  # сверка с ARC -> results/compare_arc_H.md
    python scripts/cascade_H.py             # каскад P(t) из 30s и 50s, 300 K

## Пример
    from rydberg import decay_rates, lifetime
    d = decay_rates(30, 0, 300, ionization=True)   # 30s водорода, 300 K
    d.sp, d.bbr_down, d.bbr_up, d.ion               # скорости, с^-1
    d.tau_0, d.tau_eff                              # времена жизни, с

    from rydberg.kinetics import populations
    P, labels = populations(30, 0, 300, times)      # P[k, i]: уровни (n, l) + below/above/ion

## Структура (конвейер)
1. `wavefunction.py` — радиальные функции, Нумеров на сетке x = √r (+ аналитика водорода)
2. `radial.py` — радиальные интегралы R(nl → n'l'), энергии уровней
3. `rates.py` — спонтанные A и тепловые W = A·n̄(ω,T) переходы (Beterov 2009, ур. 1–2)
4. `continuum.py` — фотоионизация тепловым излучением (переходы в континуум)
5. `lifetime.py` — τ = 1/Σ скоростей, асимптотика Cooke–Gallagher
6. `kinetics.py` — матрица скоростей M и населённости P(t) = expm(M t) P(0)
   (базис n_lo..n_hi, l ≤ l_max + стоки below/above/ion)
- `_numerov.py` — циклы Нумерова (numba, если установлен; иначе чистый Python)
- `cache.py` — дисковый кэш радиальных интегралов и скоростей ионизации
  (`results/cache_*.npz`, не в git; удалить файлы = сбросить кэш)
- `arc_compare.py` — сверка с ARC и точными функциями водорода
- `angular.py`, `dipole.py` — угловая часть с подуровнями m (для водорода и Rb нужна
  только формула Lmax/(2l+1), остальное — задел на поляризацию)
- `tests/` — проверки, `scripts/` — расчёты и графики, `results/` — результаты

## Статус
- Водород: готово и сверено (NIST ≤0.01%, Hogan 2016, скейлинг n³, правило сумм) —
  см. `results/validation_H.md`.
- Не учтено: тонкая структура, перемешивание вырожденных по l уровней водорода
  тепловым полем.
- Сверка с ARC: `results/compare_arc_H.md`.
- Кинетика населённостей: `results/fig_cascade_H.png`, `results/cascade_H.csv`.
- Рубидий-87 (`atoms.py`, `alkali.py`, состояния (n, l, j)): модельный потенциал
  Marinescu 1994 + поляризация остова, либо кулоновское приближение. Сверено с
  экспериментом (5p, 6s; ридберговские nS/nP/nD при 300 K) и таблицей VII Beterov 2009 —
  см. `results/validation_Rb.md`, `python scripts/rubidium_validation.py` (~40 с с numba).
      from rydberg import alkali
      alkali.decay_rates(30, 0, 1, 300).tau_eff    # 30S1/2, 300 K; j передаётся как 2j
- Сверка Rb с ARC: `results/compare_arc_Rb.md` (`python scripts/compare_arc_rubidium.py`).
- Кинетика Rb: `populations(50, 0, 300, times, atom="Rb", j2=1)`;
  `python scripts/cascade_Rb.py` → `results/fig_cascade_Rb.png`.
- Отчёты: `REPORT_claude_code.md` (водород), `REPORT_claude_code_Rb.md` (рубидий).
- Дальше: кудит.

Правило: функции живут только в src/, в скриптах и ноутбуках их импортируем, а не копируем.
