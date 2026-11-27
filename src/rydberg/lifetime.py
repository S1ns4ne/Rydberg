"""Шаг 4. Время жизни уровня: tau = 1 / (сумма всех скоростей ухода).

    1/tau_eff = Gamma_sp + Gamma_bbr,   Gamma_bbr = Gamma_bbr_down + Gamma_bbr_up
    (Saffman, Walker, Molmer RMP 2010, ур. (8); Beterov et al. 2009, ур. (3)-(4))
"""
from dataclasses import dataclass
from .continuum import ionization_rate
from .rates import transitions, bound_tail, default_n_max, C_AU, T_AU, KB_AU


@dataclass(frozen=True)
class DecayRates:
    sp: float           # спонтанный распад, с^-1
    bbr_down: float     # BBR вниз (вынужденное излучение), с^-1
    bbr_up: float       # BBR вверх (поглощение), с^-1
    ion: float = 0.0    # BBR-фотоионизация (переходы в континуум), с^-1

    @property
    def bbr(self):
        return self.bbr_down + self.bbr_up + self.ion

    @property
    def total(self):
        return self.sp + self.bbr

    @property
    def tau_0(self):
        """Радиационное время жизни (T = 0), с."""
        return 1 / self.sp

    @property
    def tau_eff(self):
        """Эффективное время жизни при температуре T, с."""
        return 1 / self.total


def decay_rates(n, l, T, n_max=None, tail=True, ionization=False):
    """Скорости ухода из (n, l) при температуре T. tail=True добавляет оценку
    вклада n' > n_max (связанные состояния). ionization=True добавляет
    фотоионизацию (медленнее: ~1-5 с на уровень)."""
    n_max = default_n_max(n) if n_max is None else n_max
    tr = transitions(n, l, T, n_max)
    up = sum(t.W for t in tr if t.w > 0) + (bound_tail(tr, n_max) if tail else 0.0)
    return DecayRates(sp=sum(t.A for t in tr),
                      bbr_down=sum(t.W for t in tr if t.w < 0),
                      bbr_up=up,
                      ion=ionization_rate(n, l, T) if ionization else 0.0)


def lifetime(n, l, T, n_max=None, ionization=True):
    """Эффективное время жизни tau_eff(n, l, T), с (по умолчанию с фотоионизацией)."""
    return decay_rates(n, l, T, n_max, ionization=ionization).tau_eff


def bbr_rate_cooke_gallagher(n, T):
    """Асимптотика Cooke & Gallagher (1980): Gamma_bbr = 4 alpha^3 kT / (3 n^2), с^-1.
    Saffman RMP ур. (10). Получается из правила сумм в пределе kT >> w,
    включает переходы в континуум (фотоионизацию)."""
    return 4 * KB_AU * T / (3 * C_AU**3 * n**2) / T_AU
