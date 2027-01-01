"""Synthetic NASICON-pellet spectra with known parameters, for testing.

Pellet 1.0 mm thick, 10 mm diameter, blocking Au electrodes.
Bulk:  Ea = 0.28 eV, sigma(25 C) = 2.0e-3 S/cm
GB:    Ea = 0.38 eV, sigma(25 C) = 3.0e-3 S/cm (specific to the geometry)
"""
import numpy as np

from .circuits import Circuit
from .readers import Spectrum

KB = 8.617333262e-5
THICK_CM = 0.10
AREA_CM2 = np.pi * 0.5 ** 2
CIRCUIT = "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3"


def sigma(T_C, sigma25, Ea):
    T, T0 = T_C + 273.15, 298.15
    return sigma25 * (T0 / T) * np.exp(-Ea / KB * (1 / T - 1 / T0))


def true_params(T_C):
    Rb = THICK_CM / (sigma(T_C, 2.0e-3, 0.28) * AREA_CM2)
    Rgb = THICK_CM / (sigma(T_C, 3.0e-3, 0.38) * AREA_CM2)
    return np.array([0.8, Rb, 4e-11, 0.95, Rgb, 5e-9, 0.85, 2e-6, 0.88])


def make_spectrum(T_C, noise=0.003, seed=None, fmax=7e6, fmin=0.1, ppd=10):
    rng = np.random.default_rng(seed)
    n = int(round(np.log10(fmax / fmin) * ppd)) + 1
    f = np.logspace(np.log10(fmax), np.log10(fmin), n)
    Z = Circuit(CIRCUIT).impedance(true_params(T_C), f)
    Z = Z + noise * np.abs(Z) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return Spectrum(f"NZSP_{'m' if T_C < 0 else ''}{abs(T_C):g}C.csv", f, Z)


def demo_series(temps=(-60, -50, -40, -30, -20, -10), noise=0.003):
    """A temperature series of synthetic pellet spectra."""
    return [make_spectrum(T, noise=noise, seed=i) for i, T in enumerate(temps)]
