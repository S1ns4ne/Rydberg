# ТЗ для Claude Code: этап «рубидий»

## Контекст
Добавлены `src/rydberg/atoms.py` (данные Rb-87), `src/rydberg/alkali.py` (волновые функции,
скорости с тонкой структурой, времена жизни), `src/rydberg/wigner.py` (6j-символы),
`tests/test_alkali.py`, `scripts/rubidium_validation.py`, данные в `data/`.
Состояния задаются (n, l, j2), где j2 = 2j. Две модели: `kind="model"` (по умолчанию)
и `kind="coulomb"`. Результаты: `results/validation_Rb.md`.

Правила те же, что в TASK_claude_code.md: физику не подгонять, расхождения описывать,
изменения физических модулей — только с тестом.

## Задача 1. Влить и проверить
1. Применить патч (`git am rubidium.patch`) или разложить файлы из архива.
2. `pytest` — должно быть 124 passed (+ пропуски numba/ARC без них).
3. `python scripts/rubidium_validation.py` — числа в `results/validation_Rb.md`
   должны совпасть с закоммиченными.

## Задача 2. Сверка с ARC Rubidium87
По образцу `scripts/compare_arc_hydrogen.py` → `scripts/compare_arc_rubidium.py`,
`results/compare_arc_Rb.md`, `results/fig_compare_arc_Rb.png`.
1. Энергии (n, l, j) для n = 5…80: наше `atoms.energy` vs `Rubidium87().getEnergy`.
2. Радиальные интегралы: пары 5s–5p3/2, 30s–5p3/2, 30s–30p3/2, 50d5/2–51p3/2,
   40p3/2–4d5/2, 60s–59p1/2 для наших kind="model" и "coulomb" и ARC.
   ВАЖНО: ARC для нижних переходов берёт литературные дипольные моменты
   (useLiterature / literatureDMEfilename) — сравнить с ними и без них, описать.
   Наш дипольный оператор включает поляризацию остова (atoms.dipole_operator), у ARC её нет —
   сравнить и в этом виде, и с dipole_operator = r.
3. Времена жизни nS1/2, nP1/2, nP3/2, nD3/2, nD5/2, n = 10…80 шаг 10, T = 0 и 300 K,
   с includeLevelsUpTo = 2n + 30 и нашим `decay_rates(..., tail=False)`.
4. Таблица «наше model / наше coulomb / ARC / эксперимент (data/experiment_Rb_300K.txt)».
   Ожидание: coulomb ≈ ARC в пределах нескольких %, model отличается на 5–15% у nS/nP
   (разные дипольные элементы в 5p). Главное — объяснить, откуда расхождение.

## Задача 3. Кинетика для рубидия
`kinetics.py` сейчас водородный (уровни (n, l)). Обобщить на базис (n, l, j2) через
`alkali.transitions` и `alkali.ionization_rate`, не ломая водородный интерфейс
(например `rate_matrix(..., atom="H"|"Rb")`). Тесты как для водорода:
ΣP = 1, P ≥ 0, наклон −1/τ_eff, T = 0 без заселения вверх.
Скрипт `scripts/cascade_Rb.py`: старт 50S1/2 и 50P3/2 при 300 K, P(t) до 5τ.
Базис по умолчанию n = 5…2n₀+20, l ≤ 4 (Rb: N_MIN = {s:5, p:5, d:4, f:4}).

## Задача 4. numba для inward_cut
В `_numerov.py` добавлен `inward_cut_py` (+ njit, если есть numba). Проверить, что
с numba результаты побитно те же (тест как в test_numerov.py), замерить ускорение
`rubidium_validation.py`.

## Отчёт
`REPORT_claude_code_Rb.md`: что сделано, таблицы сравнения с ARC, расхождения с объяснением.

## Не делать
- Подбирать параметры модели под эксперимент.
- Кудит / уравнение Линдблада — следующий этап.
