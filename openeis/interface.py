"""Interfacial resistance and area-specific resistance (ASR) of symmetric cells.

For a symmetric cell such as Na|NZSP|Na the impedance holds the electrolyte
(bulk and grain boundary) and two identical electrode interfaces in series:

    Z = Z_electrolyte + 2 Z_interface

so the area-specific resistance of one interface is

    ASR = R_int * A / 2        (Ohm cm2)

where R_int is the total interfacial resistance taken from the fit and A the
electrode area. Interface arcs are recognised from their effective
capacitance per area: about 1e-7 F/cm2 and above belongs to an interface or
surface layer, smaller values to the bulk (~1e-12 F) and grain boundaries
(1e-11 to 1e-8 F) (Irvine, Sinclair & West, Adv. Mater. 1990).
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .series import K_B

C_INTERFACE = 1e-7          # F/cm2: lower capacitance limit for interface arcs


# ------------------------------------------------------------------ assignment

def _param_index(circuit, label):
    return circuit.element(label).start


def auto_assign(result, area_cm2: float, c_min: float = C_INTERFACE):
    """Split the resistors of a fit into electrolyte and interface.

    Returns (electrolyte_labels, interface_labels, note). Blocks with an
    effective capacitance per area >= c_min are interfaces. If none reach
    it but the circuit has two or more arcs, the slowest arc is taken as
    the interface and the note says so.
    """
    c = result.circuit
    pairs = c.rc_pairs(result.params)
    res = c.resistors()
    inter = [lab for lab, d in pairs.items() if d["C_eff"] / area_cm2 >= c_min]
    note = f"interface = arcs with C_eff ≥ {c_min:.0e} F/cm²"
    if not inter and len(pairs) >= 2:
        slow = max(pairs, key=lambda k: pairs[k]["tau"])
        inter = [slow]
        note = (f"no arc reached {c_min:.0e} F/cm²; the slowest arc ({slow}) was taken as "
                "the interface — check this assignment")
    elif not inter:
        note = "no interface arc found: the circuit has a single arc"
    elec = [r for r in res if r not in inter]
    return elec, inter, note


def _sum_with_error(result, labels):
    """Sum of resistances with its standard error, using the fit correlations."""
    c = result.circuit
    idx = [_param_index(c, lab) for lab in labels]
    R = float(sum(result.params[i] for i in idx))
    e = np.array([result.stderr[i] for i in idx], float)
    if not np.all(np.isfinite(e)):
        return R, np.nan
    corr = getattr(result, "corr", None)
    if corr is not None and np.shape(corr)[0] == len(result.params):
        sub = np.asarray(corr)[np.ix_(idx, idx)]
        sub = np.where(np.isfinite(sub), sub, np.eye(len(idx)))
        var = float(e @ sub @ e)
    else:
        var = float(np.sum(e ** 2))
    return R, float(np.sqrt(max(var, 0.0)))


def interfacial_asr(result, area_cm2: float, interface=None, electrolyte=None,
                    n_interfaces: int = 2, thickness_cm: float | None = None) -> dict:
    """ASR of one interface from a fitted spectrum.

    interface / electrolyte: resistor labels; None = automatic assignment.
    n_interfaces: 2 for a symmetric cell, 1 when only one interface
    contributes (e.g. a three-electrode measurement).
    """
    note = "assignment set by the user"
    if interface is None:
        elec, inter, note = auto_assign(result, area_cm2)
        if electrolyte is None:
            electrolyte = elec
        interface = inter
    elif electrolyte is None:
        electrolyte = [r for r in result.circuit.resistors() if r not in interface]
    R_int, R_int_err = _sum_with_error(result, interface) if interface else (np.nan, np.nan)
    R_el, R_el_err = _sum_with_error(result, electrolyte) if electrolyte else (np.nan, np.nan)
    pairs = result.circuit.rc_pairs(result.params)
    C_int = [pairs[lab]["C_eff"] for lab in interface if lab in pairs]
    f_int = [pairs[lab]["f_peak"] for lab in interface if lab in pairs]
    at_bound = [lab for lab in interface if lab in getattr(result, "at_bound", ())]
    out = {
        "R_el_Ohm": R_el, "R_el_err_Ohm": R_el_err,
        "R_int_Ohm": R_int, "R_int_err_Ohm": R_int_err,
        "ASR_Ohmcm2": R_int * area_cm2 / n_interfaces,
        "ASR_err_Ohmcm2": R_int_err * area_cm2 / n_interfaces,
        "C_int_F_cm2": (sum(C_int) / area_cm2) if C_int else np.nan,
        "f_int_Hz": min(f_int) if f_int else np.nan,
        "interface": "+".join(interface), "electrolyte": "+".join(electrolyte),
        "n_interfaces": n_interfaces, "note": note, "at_bound": ", ".join(at_bound),
    }
    if thickness_cm:
        out["sigma_el_Scm"] = thickness_cm / (R_el * area_cm2) if R_el > 0 else np.nan
    return out


# ------------------------------------------------------------------ x variable

_TIME_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:[.p]\d+)?)\s*[-_ ]?\s*"
                      r"(h|hr|hrs|hour|hours|min|mins|d|day|days|s|sec)(?![A-Za-z])", re.I)
_CYC_RE = re.compile(r"(?:cycle|cyc|cy|c)[-_ ]?(\d+)(?!\d)", re.I)
_TO_H = {"h": 1, "hr": 1, "hrs": 1, "hour": 1, "hours": 1, "min": 1 / 60, "mins": 1 / 60,
         "d": 24, "day": 24, "days": 24, "s": 1 / 3600, "sec": 1 / 3600}


def time_from_name(name: str):
    """Ageing time in hours from a name like 'NaNZSPNa_12h', 'cell_30min', 'day3'."""
    stem = Path(name).stem
    m = re.search(r"(?i)\bday[-_ ]?(\d+)", stem)
    if m:
        return 24.0 * float(m.group(1))
    m = _TIME_RE.search(stem.replace("_", " "))
    if m:
        return float(m.group(1).replace("p", ".")) * _TO_H[m.group(2).lower()]
    return None


def cycle_from_name(name: str):
    m = _CYC_RE.search(Path(name).stem)
    return int(m.group(1)) if m else None


def start_time(spectrum):
    """Measurement start time: from the file's metadata, else its modification time."""
    st = spectrum.meta.get("start")
    if st:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S",
                    "%m/%d/%Y %H:%M:%S", "%d.%m.%Y %H:%M:%S"):
            try:
                return datetime.strptime(str(st).strip(), fmt)
            except ValueError:
                continue
    src = spectrum.meta.get("source_file")
    if src and Path(src).exists():
        return datetime.fromtimestamp(Path(src).stat().st_mtime)
    return None


X_KINDS = {
    "order": "Measurement order",
    "time_name": "Time from names (h)",
    "time_file": "Elapsed time from files (h)",
    "cycle": "Cycle number from names",
    "T": "Temperature (°C)",
}


def x_values(spectra, kind: str = "order"):
    """Values for the x axis of an ASR series, NaN where unknown."""
    n = len(spectra)
    if kind == "order":
        return np.arange(1, n + 1, dtype=float)
    if kind == "time_name":
        return np.array([np.nan if (t := time_from_name(s.name)) is None else t
                         for s in spectra], float)
    if kind == "cycle":
        return np.array([np.nan if (c := cycle_from_name(s.name)) is None else c
                         for s in spectra], float)
    if kind == "T":
        return np.array([np.nan if s.T_C is None else s.T_C for s in spectra], float)
    if kind == "time_file":
        ts = [start_time(s) for s in spectra]
        known = [t for t in ts if t is not None]
        if not known:
            return np.full(n, np.nan)
        t0 = min(known)
        return np.array([np.nan if t is None else (t - t0).total_seconds() / 3600 for t in ts])
    raise ValueError(f"unknown x kind {kind}")


# ------------------------------------------------------------------ series

def asr_table(spectra, fits, area_cm2, x=None, interface=None, electrolyte=None,
              n_interfaces=2, thickness_cm=None) -> pd.DataFrame:
    rows = []
    x = np.arange(1, len(spectra) + 1, dtype=float) if x is None else np.asarray(x, float)
    for s, r, xv in zip(spectra, fits, x):
        row = {"spectrum": s.name, "x": xv, "T_C": s.T_C}
        if r is not None:
            ifc = [lab for lab in interface if lab in r.circuit.resistors()] if interface else None
            el = [lab for lab in electrolyte if lab in r.circuit.resistors()] if electrolyte else None
            row.update(interfacial_asr(r, area_cm2, ifc or None, el or None, n_interfaces,
                                       thickness_cm))
            row["circuit"] = r.circuit.string
            row["chi2"] = r.chi2
        rows.append(row)
    return pd.DataFrame(rows)


def weighted_line(x, y, sy=None):
    """Weighted straight line y = a + b x. Returns (b, a, b_err, a_err, r2).

    With uncertainties sy the fit uses weights 1/sy^2 and the parameter
    errors are scaled by the reduced chi-square (so they stay meaningful when
    the quoted uncertainties are too small or too large).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if sy is None else 1.0 / np.asarray(sy, float) ** 2
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    if x.size < 2:
        raise ValueError("Need at least two points")
    A = np.vstack([np.ones_like(x), x]).T
    Aw = A * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    res = y - A @ coef
    ss_res = float(np.sum(w * res ** 2))
    ybar = np.sum(w * y) / np.sum(w)
    ss_tot = float(np.sum(w * (y - ybar) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    if x.size > 2:
        cov = np.linalg.inv(Aw.T @ Aw) * ss_res / (x.size - 2)
        a_err, b_err = np.sqrt(np.diag(cov))
    else:
        a_err = b_err = np.nan
    return float(coef[1]), float(coef[0]), float(b_err), float(a_err), r2


def interface_arrhenius(T_C, asr, asr_err=None, T_ref_C=25.0) -> dict:
    """Activation energy of interfacial charge transfer: ln(1/ASR) vs 1/T.

    Points are weighted by their relative ASR error when given.
    """
    T = np.asarray(T_C, float) + 273.15
    asr = np.asarray(asr, float)
    sy = None if asr_err is None else np.asarray(asr_err, float) / asr
    if sy is not None and not np.any(np.isfinite(sy) & (sy > 0)):
        sy = None
    if sy is not None:
        sy = np.where(np.isfinite(sy) & (sy > 0), sy, np.nanmax(sy[np.isfinite(sy)]))
    b, a, b_err, a_err, r2 = weighted_line(1 / T, np.log(1 / asr), sy)
    return {"Ea_eV": -b * K_B, "Ea_err_eV": b_err * K_B, "r2": r2,
            "ASR_ref": 1 / np.exp(a + b / (T_ref_C + 273.15)), "T_ref_C": T_ref_C,
            "weighted": sy is not None, "n_points": int(np.isfinite(asr).sum())}
