"""6j-символы Вигнера (формула Рака). Все моменты передаются удвоенными целыми (2j)."""
from fractions import Fraction
from functools import lru_cache
from math import factorial, sqrt


def _delta(a, b, c):
    """Треугольный коэффициент для удвоенных моментов; None, если треугольник не замкнут."""
    if (a + b + c) % 2 or a + b < c or a + c < b or b + c < a:
        return None
    return Fraction(factorial((a + b - c) // 2) * factorial((a - b + c) // 2)
                    * factorial((-a + b + c) // 2), factorial((a + b + c) // 2 + 1))


@lru_cache(maxsize=None)
def sixj(j1, j2, j3, j4, j5, j6):
    """{j1 j2 j3; j4 j5 j6}, аргументы — удвоенные моменты (2j)."""
    tri = [_delta(j1, j2, j3), _delta(j1, j5, j6), _delta(j4, j2, j6), _delta(j4, j5, j3)]
    if any(t is None for t in tri):
        return 0.0
    pre = tri[0] * tri[1] * tri[2] * tri[3]
    a = [(j1 + j2 + j3) // 2, (j1 + j5 + j6) // 2, (j4 + j2 + j6) // 2, (j4 + j5 + j3) // 2]
    b = [(j1 + j2 + j4 + j5) // 2, (j2 + j3 + j5 + j6) // 2, (j3 + j1 + j6 + j4) // 2]
    s = 0
    for t in range(max(a), min(b) + 1):
        den = factorial(b[0] - t) * factorial(b[1] - t) * factorial(b[2] - t)
        for ai in a:
            den *= factorial(t - ai)
        s += (-1) ** t * Fraction(factorial(t + 1), den)
    return float(s) * sqrt(pre)
