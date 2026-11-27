"""Рисует радиальные функции водорода. Запуск: python scripts/plot_wavefunctions.py"""
import matplotlib
import matplotlib.pyplot as plt
from rydberg import numerov_u
from pathlib import Path

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n, l in [(1, 0), (2, 0), (2, 1), (3, 0)]:
    r, u = numerov_u(n, l)
    m = r < 25
    ax[0].plot(r[m], u[m], label=f"n={n}, l={l}")
ax[0].set(xlabel="r, a0", ylabel="u(r)", title="Нижние уровни")
ax[0].legend()
r, u = numerov_u(30, 1)
ax[1].plot(r, u, lw=0.8)
ax[1].set(xlabel="r, a0", title="n=30, l=1")
plt.tight_layout()
out = Path(__file__).resolve().parent.parent / "results" / "wavefunctions.png"
plt.savefig(out, dpi=120)
print("сохранено:", out)
