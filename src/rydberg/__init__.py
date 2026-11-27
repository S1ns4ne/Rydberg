"""Пакет для расчётов по ридберговским атомам (атомные единицы на входе, с^-1 и с на выходе)."""
from .wavefunction import R_analytic, numerov_u, numerov_xu
from .radial import radial_integral, oscillator_strength, energy
from .angular import Y, angular_element
from .dipole import dipole_element, dipole_squared_summed
from .rates import transitions, rate_coefficient, nbar
from .continuum import ionization_rate
from .lifetime import decay_rates, lifetime, bbr_rate_cooke_gallagher
from . import atoms, alkali
