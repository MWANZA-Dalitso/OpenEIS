"""Mott-Schottky analysis of a bias series.

For a depletion layer at a semiconductor/electrolyte (or Schottky) contact

    1 / C^2 = 2 / (q eps eps0 A^2 N) * (V - V_fb - kT/q)

so a straight line of 1/C^2 against the bias V gives the donor (n-type,
positive slope) or acceptor (p-type, negative slope) density N and the flat
band potential V_fb.

C is taken either from the imaginary impedance at one frequency (series RC
picture, C = -1/(w Z'')) or from a fitted capacitance element.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

Q_E = 1.602176634e-19
EPS0 = 8.8541878128e-14     # F/cm
K_B = 8.617333262e-5        # eV/K

_BIAS_RE = re.compile(r"(?<![A-Za-z0-9])([-+m]?\d+(?:[.p]\d+)?)\s*(mV|V)(?![A-Za-z])", re.I)


def bias_from_name(name: str):
    """Bias voltage in V from names like 'MS_+0.5V', 'run_-200mV', 'bias_m0p3V'."""
    suf = Path(name).suffix
    stem = Path(name).stem if suf and suf[1:2].isalpha() else name
    m = _BIAS_RE.search(stem.replace("_", " "))
    if not m:
        return None
    txt = m.group(1).replace("p", ".")
    neg = txt.startswith("m") or txt.startswith("-")
    v = float(txt.lstrip("m+-"))
    v = -v if neg else v
    return v / 1000 if m.group(2).lower() == "mv" else v


def bias_of(spectrum):
    """Bias of a spectrum: metadata 'bias_V', a user variable 'bias', or its name."""
    for key in ("bias_V",):
        if spectrum.meta.get(key) is not None:
            return float(spectrum.meta[key])
    v = spectrum.meta.get("vars", {}).get("bias")
    if v is not None:
        try:
            return float(v)
        except (TypeError, ValueError):
            pass
    return bias_from_name(spectrum.name)


def capacitance_at(f, Z, f0):
    """Series capacitance -1/(w Z'') at the measured frequency closest to f0 (log scale)."""
    f = np.asarray(f, float)
    i = int(np.argmin(np.abs(np.log(f / f0))))
    w = 2 * np.pi * f[i]
    return float(-1.0 / (w * np.imag(Z[i]))), float(f[i])


def mott_schottky(V, C, area_cm2, eps_r, T_C=25.0, vmin=None, vmax=None) -> dict:
    """Straight-line fit of 1/C^2 (per area) against V.

    Returns N (cm^-3), type ('n' or 'p'), V_fb (V), slope, intercept, R^2,
    the points used and the arrays for plotting.
    """
    V = np.asarray(V, float)
    C = np.asarray(C, float)
    ok = np.isfinite(V) & np.isfinite(C) & (C > 0)
    if vmin is not None:
        ok &= V >= vmin
    if vmax is not None:
        ok &= V <= vmax
    y_all = 1.0 / (C / area_cm2) ** 2          # cm^4 F^-2
    if ok.sum() < 2:
        raise ValueError("Need at least two bias points with a positive capacitance")
    x, y = V[ok], y_all[ok]
    slope, icpt = np.polyfit(x, y, 1)
    yfit = slope * x + icpt
    ss = float(np.sum((y - yfit) ** 2))
    st = float(np.sum((y - y.mean()) ** 2))
    N = 2.0 / (Q_E * eps_r * EPS0 * abs(slope))
    kT = K_B * (T_C + 273.15)
    V0 = -icpt / slope
    V_fb = V0 - kT if slope > 0 else V0 + kT
    return {"N_cm3": float(N), "type": "n" if slope > 0 else "p", "V_fb": float(V_fb),
            "V_intercept": float(V0), "slope": float(slope), "intercept": float(icpt),
            "r2": 1 - ss / st if st > 0 else 1.0, "n_points": int(ok.sum()),
            "V": V, "invC2": y_all, "used": ok}
