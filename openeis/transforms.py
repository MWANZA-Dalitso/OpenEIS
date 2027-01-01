"""Alternative representations of an impedance spectrum.

Geometry: thickness L (cm) and electrode area A (cm^2). The empty-cell
capacitance is C0 = eps0 A / L with eps0 = 8.854e-14 F/cm.
"""
from __future__ import annotations

import numpy as np

EPS0 = 8.8541878128e-14  # F/cm


def admittance(Z):
    return 1.0 / np.asarray(Z)


def capacitance(f, Z):
    """Complex capacitance C* = 1/(j w Z); C' is the real (storage) part."""
    w = 2 * np.pi * np.asarray(f)
    return 1.0 / (1j * w * np.asarray(Z))


def permittivity(f, Z, thickness_cm, area_cm2):
    """eps* = eps' - j eps'' = 1/(j w C0 Z); eps'' = -Im(eps*) is positive for loss."""
    C0 = EPS0 * area_cm2 / thickness_cm
    return capacitance(f, Z) / C0


def modulus(f, Z, thickness_cm, area_cm2):
    """Electric modulus M* = j w C0 Z = M' + j M''."""
    C0 = EPS0 * area_cm2 / thickness_cm
    w = 2 * np.pi * np.asarray(f)
    return 1j * w * C0 * np.asarray(Z)


def conductivity(f, Z, thickness_cm, area_cm2):
    """Complex conductivity sigma* = (L/A) / Z  (S/cm). sigma' shows the DC plateau."""
    return (thickness_cm / area_cm2) / np.asarray(Z)


def tan_delta(Z):
    Z = np.asarray(Z)
    return np.abs(Z.real / Z.imag)


def representation(kind, f, Z, thickness_cm=0.1, area_cm2=0.785):
    """Return (x, y, xlabel, ylabel, logx, logy) for a named plot type."""
    f = np.asarray(f)
    Z = np.asarray(Z)
    if kind == "Nyquist":
        return Z.real, -Z.imag, "Z′ / Ω", "−Z″ / Ω", False, False
    if kind == "Nyquist (Ω cm²)":
        return Z.real * area_cm2, -Z.imag * area_cm2, "Z′ / Ω cm²", "−Z″ / Ω cm²", False, False
    if kind == "|Z| vs f":
        return f, np.abs(Z), "f / Hz", "|Z| / Ω", True, True
    if kind == "Phase vs f":
        return f, -np.angle(Z, deg=True), "f / Hz", "−phase / °", True, False
    if kind == "Z′ vs f":
        return f, Z.real, "f / Hz", "Z′ / Ω", True, True
    if kind == "−Z″ vs f":
        return f, -Z.imag, "f / Hz", "−Z″ / Ω", True, True
    if kind == "σ′ vs f":
        s = conductivity(f, Z, thickness_cm, area_cm2)
        return f, s.real, "f / Hz", "σ′ / S cm⁻¹", True, True
    if kind == "ε′ vs f":
        e = permittivity(f, Z, thickness_cm, area_cm2)
        return f, e.real, "f / Hz", "ε′", True, True
    if kind == "ε″ vs f":
        e = permittivity(f, Z, thickness_cm, area_cm2)
        return f, -e.imag, "f / Hz", "ε″", True, True
    if kind == "M″ vs f":
        M = modulus(f, Z, thickness_cm, area_cm2)
        return f, M.imag, "f / Hz", "M″", True, False
    if kind == "M″ vs M′":
        M = modulus(f, Z, thickness_cm, area_cm2)
        return M.real, M.imag, "M′", "M″", False, False
    if kind == "C′ vs f":
        C = capacitance(f, Z)
        return f, C.real, "f / Hz", "C′ / F", True, True
    if kind == "Y″ vs Y′":
        Y = admittance(Z)
        return Y.real, Y.imag, "Y′ / S", "Y″ / S", False, False
    raise ValueError(f"Unknown representation '{kind}'")


REPRESENTATIONS = ["Nyquist", "Nyquist (Ω cm²)", "|Z| vs f", "Phase vs f", "Z′ vs f",
                   "−Z″ vs f", "σ′ vs f", "ε′ vs f", "ε″ vs f", "M″ vs f", "M″ vs M′",
                   "C′ vs f", "Y″ vs Y′"]


def compensate(f, Z, C_parallel=0.0, R_series=0.0, L_series=0.0, Z_open=None, Z_short=None):
    """Remove fixture contributions from a measured impedance.

    Simple form: a stray capacitance C_parallel (F) in parallel with the
    sample and a series lead resistance/inductance (Ohm, H):
        Z_s = 1 / (1/(Z - R - jwL) - jwC)
    Measured form (open/short compensation): Z_open and Z_short are spectra of
    the empty and shorted holder at the same frequencies:
        Z_s = (Z - Z_short) / (1 - (Z - Z_short)/Z_open)
    """
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    w = 2 * np.pi * f
    if Z_open is not None or Z_short is not None:
        Zs = np.zeros_like(Z) if Z_short is None else np.asarray(Z_short, complex)
        d = Z - Zs
        return d if Z_open is None else d / (1 - d / np.asarray(Z_open, complex))
    Zm = Z - R_series - 1j * w * L_series
    return 1.0 / (1.0 / Zm - 1j * w * C_parallel)
