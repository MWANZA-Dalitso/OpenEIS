"""Batch fitting of measurement series and Arrhenius analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .circuits import Circuit
from .fitting import FitResult, fit
from .readers import Spectrum

K_B = 8.617333262e-5  # eV/K


def fit_series(spectra: list[Spectrum], circuit: Circuit | str, weighting="modulus",
               fixed=None, sequential=True, retry_factor=3.0, progress=None,
               **fit_kw) -> list[FitResult]:
    """Fit every spectrum with the same circuit.

    With sequential=True each fit starts from the previous result (spectra
    are processed in temperature order when temperatures are known). A fit
    whose chi2 is `retry_factor` times worse than the best so far is
    repeated with the global auto-fit, and the better result is kept.
    """
    if isinstance(circuit, str):
        circuit = Circuit(circuit)
    order = list(range(len(spectra)))
    if all(s.T_C is not None for s in spectra):
        order.sort(key=lambda i: spectra[i].T_C)
    results: list[FitResult | None] = [None] * len(spectra)
    prev, best_chi2 = None, np.inf
    for step, i in enumerate(order):
        s = spectra[i]
        if prev is None or not sequential:
            r = fit(circuit, s.f, s.Z, weighting=weighting, fixed=fixed, **fit_kw)
        else:
            r = fit(circuit, s.f, s.Z, p0=prev.params, weighting=weighting, fixed=fixed, **fit_kw)
            if not r.success or r.chi2 > retry_factor * best_chi2:
                g = fit(circuit, s.f, s.Z, weighting=weighting, fixed=fixed, **fit_kw)
                if g.chi2 < r.chi2:
                    r = g
        results[i] = r
        prev = r
        best_chi2 = min(best_chi2, r.chi2)
        if progress:
            progress(step + 1, len(order))
    return results


def conductivity(R, thickness_cm: float, area_cm2: float):
    """sigma (S/cm) from a resistance (Ohm) and pellet geometry."""
    return thickness_cm / (np.asarray(R, dtype=float) * area_cm2)


def arrhenius(T_C, sigma, T_ref_C: float = 25.0) -> dict:
    """Fit ln(sigma T) = ln A - Ea/(k_B T).

    Returns Ea (eV) with its standard error, the prefactor A (S K/cm),
    R^2 and sigma interpolated/extrapolated to T_ref_C.
    """
    T = np.asarray(T_C, dtype=float) + 273.15
    s = np.asarray(sigma, dtype=float)
    m = np.isfinite(T) & np.isfinite(s) & (s > 0)
    T, s = T[m], s[m]
    if T.size < 2:
        raise ValueError("Need at least two temperatures for an Arrhenius fit")
    x = 1.0 / T
    y = np.log(s * T)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, icpt = coef
    yfit = A @ coef
    ss_res = float(np.sum((y - yfit) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    if T.size > 2:
        s2 = ss_res / (T.size - 2)
        cov = s2 * np.linalg.inv(A.T @ A)
        slope_err = float(np.sqrt(cov[0, 0]))
    else:
        slope_err = np.nan
    Tref = T_ref_C + 273.15
    return {
        "Ea_eV": float(-slope * K_B),
        "Ea_err_eV": slope_err * K_B,
        "A_SKcm": float(np.exp(icpt)),
        "r2": r2,
        "sigma_ref": float(np.exp(icpt + slope / Tref) / Tref),
        "T_ref_C": T_ref_C,
        "n_points": int(T.size),
    }


def results_table(spectra, fits, thickness_cm=None, area_cm2=None,
                  r_assign: dict | None = None) -> pd.DataFrame:
    """One row per spectrum with fitted parameters and conductivities.

    r_assign maps a label to a list of resistor names, e.g.
    {"bulk": ["R1"], "gb": ["R2"], "total": ["R1", "R2"]}.
    """
    rows = []
    for s, r in zip(spectra, fits):
        row = {"spectrum": s.name, "T_C": s.T_C, "n_points": s.f.size}
        if r is not None:
            row.update(r.to_row())
            if r_assign and thickness_cm and area_cm2:
                labels = set(r.circuit.resistors())
                for label, names in r_assign.items():
                    R = sum(r.circuit.resistance_of(n, r.params) for n in names if n in labels)
                    row[f"R_{label}"] = R
                    row[f"sigma_{label}_Scm"] = float(conductivity(R, thickness_cm, area_cm2))
        rows.append(row)
    return pd.DataFrame(rows)


def vft(T_C, sigma) -> dict:
    """Vogel-Fulcher-Tammann fit sigma = A exp(-B/(T - T0)), T in K.

    For conductors whose ln(sigma) vs 1/T curves (polymer and glassy
    electrolytes). Returns A (S/cm), B (K), T0 (K), the pseudo-activation
    energy B*k_B (eV) and R^2 of ln(sigma). Needs at least four temperatures.
    """
    from scipy.optimize import curve_fit

    T = np.asarray(T_C, float) + 273.15
    s = np.asarray(sigma, float)
    m = np.isfinite(T) & np.isfinite(s) & (s > 0)
    T, s = T[m], s[m]
    if T.size < 4:
        raise ValueError("Need at least four temperatures for a VFT fit")
    y = np.log(s)

    def model(T, lnA, B, T0):
        return lnA - B / (T - T0)

    best = None
    for T0 in np.linspace(0.3 * T.min(), 0.95 * T.min(), 12):
        try:
            p, cov = curve_fit(model, T, y, p0=[y.max() + 2, 1000.0, T0],
                               bounds=([-50, 1.0, 0.0], [50, 1e5, T.min() - 1.0]), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        ss = float(np.sum((y - model(T, *p)) ** 2))
        if best is None or ss < best[0]:
            best = (ss, p, cov)
    if best is None:
        raise ValueError("VFT fit did not converge")
    ss, p, cov = best
    r2 = 1 - ss / float(np.sum((y - y.mean()) ** 2))
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    return {"A_Scm": float(np.exp(p[0])), "B_K": float(p[1]), "B_err_K": float(err[1]),
            "T0_K": float(p[2]), "T0_err_K": float(err[2]), "Ea_pseudo_eV": float(p[1] * K_B),
            "r2": r2, "n_points": int(T.size)}
