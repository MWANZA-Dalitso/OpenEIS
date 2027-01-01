"""Bio-Logic MT-Lab .fra files (MTZ-35 impedance analyser, also MTZ-40/ISX).

INI-style text written by MT-Lab:

    [General_Settings]   Fstart, Fstop, SignalAmplitudeAC, Cell_Radius (mm),
                         Cell_Area (mm²), Cell_Spacing (mm, sample thickness),
                         column legend "Freq - Bias - Temp - ReZ - ImZ - Current -
                         2nd harmonic - 3rd harmonic - error", start/stop times
    [ControlTemperature_Settings]   temperature programme
    [Data_0], [Data_1], ...         one section per temperature (or bias) step:
                         Serie_name=25°C  : 0 V
                         0=f;bias;T;Z';Z'';I;h2;h3;error;T2

Each data section becomes one spectrum. The temperature is the median of
the Temp column, or taken from the series name when the column is empty.
Thickness and area are read so conductivities need no extra input.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .readers import Spectrum, temperature_from_name


def is_mtlab(path) -> bool:
    try:
        head = Path(path).read_bytes()[:400].decode("latin-1")
    except OSError:
        return False
    return "[General_Settings]" in head and "MT-Lab" in head


def _sections(text):
    out, cur = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\[(.+)\]$", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if cur is not None:
            out[cur].append(line)
    return out


def _kv(lines):
    d = {}
    for ln in lines:
        if "=" in ln:
            k, v = ln.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def _num(v, default=None):
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return default


def read_mtlab_fra(path, name=None):
    p = Path(path)
    text = p.read_bytes().decode("latin-1")
    sec = _sections(text)
    gen = _kv(sec.get("General_Settings", []))
    stem = Path(name or p.name).stem
    geo = {}
    if _num(gen.get("Cell_Spacing")):
        geo["thickness_mm"] = _num(gen["Cell_Spacing"])
    if _num(gen.get("Cell_Area")):
        geo["area_cm2"] = _num(gen["Cell_Area"]) / 100.0
    meta_base = {
        "instrument": "Bio-Logic MTZ (" + gen.get("Program", "MT-Lab") + ")",
        "source": p.name,
        "start": f"{gen.get('ExperimentDateStart', '')} {gen.get('ExperimentTimeStart', '')}".strip(),
        "amplitude_V": _num(gen.get("SignalAmplitudeAC")),
        "dielectric_mode": gen.get("CheckBoxDielectricMode", "0") == "1",
        **geo,
    }
    data_secs = sorted((k for k in sec if k.startswith("Data_")),
                       key=lambda k: int(k.split("_")[1]) if k.split("_")[1].isdigit() else 0)
    out = []
    for k in data_secs:
        lines = sec[k]
        serie = ""
        rows = []
        for ln in lines:
            if ln.startswith("Serie_name="):
                serie = ln.split("=", 1)[1].strip()
                continue
            m = re.match(r"^\d+=(.*)$", ln)
            if not m:
                continue
            parts = [x.strip() for x in m.group(1).split(";")]
            vals = [_num(x, np.nan) for x in parts[:6]]
            if len(vals) >= 5 and np.isfinite(vals[0]) and np.isfinite(vals[3]) and np.isfinite(vals[4]):
                rows.append(vals + [np.nan] * (6 - len(vals)))
        if len(rows) < 3:
            continue
        a = np.array(rows)
        temp = a[:, 2]
        T = None
        if np.isfinite(temp).any() and np.nanmax(np.abs(temp)) > 0:
            T = float(np.nanmedian(temp))
        if T is None:
            T = temperature_from_name(serie.replace("°", "") + ".x")
        label = f"{stem} [{serie}]" if serie and len(data_secs) > 1 else stem
        s = Spectrum(label, a[:, 0], a[:, 3] + 1j * a[:, 4], T_C=T, meta={
            **meta_base, "series": serie,
            "columns": f"MT-Lab .fra, {len(rows)} points"
                       + (f", T = {T:.2f} °C (median of Temp column)" if T is not None else ""),
            "T_spread_C": float(np.nanmax(temp) - np.nanmin(temp)) if T is not None else 0.0,
            "bias_V": float(np.nanmedian(a[:, 1])) if np.isfinite(a[:, 1]).any() else None})
        out.append(s)
    if not out:
        raise ValueError(f"{p.name}: MT-Lab file without measured points "
                         "(the measurement was stopped before the first spectrum was saved)")
    return out
