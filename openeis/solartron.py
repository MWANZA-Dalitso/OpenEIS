"""Readers for Solartron native files: SMaRT (1260/1255 + 1296) and ModuLab XM.

Formats were worked out from real files and checked point by point against
the instrument software's own CSV exports.

SMaRT data file (header "SMaRT_Data", any extension, e.g. Exp2.dat)
    0    32 B  name "SMaRT_Data", space padded
    32   16 B  version text ("2")
    48   f64   start time, OLE date (days since 1899-12-30)
    56   f64   (1e-11, unused here)
    64   i32   (unused here)
    68   records of 84 bytes, then a short "SDEM" trailer
         record: i32 index, 2 B pad, f64 time (OLE date), f64 frequency (Hz),
                 f64 AC amplitude (V), 4 x f64 (bias etc.), f64 Z' (Ohm),
                 f64 Z'' (Ohm), 2 x i16 ranges, 2 B pad

SMaRT experiment file (header "SMaRT_Experiment", .exp)
    The measurement set-up only: frequency list and the path of the data
    file. No measured values. The reader looks for the data file it names
    next to it.

ModuLab XM project (proj.info, <experiment>/exper.info,
<experiment>/<run>.data/<run>_0.data)
    *_0.data: UTF-16 header block, then records of 148 bytes starting with
    the f64 frequency; at +20 four f32: A', A'', V', V''. Z = V / A.
    The CSV that ModuLab writes next to it ("1; Constant level.csv") holds
    the same numbers and is used when present.
"""
from __future__ import annotations

import csv
import re
import struct
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .readers import Spectrum, _columns_to_spectra

OLE0 = datetime(1899, 12, 30)


def _ole(days):
    try:
        return OLE0 + timedelta(days=float(days))
    except (OverflowError, ValueError):
        return None


def sniff(path) -> str | None:
    """'smart-data', 'smart-exp', 'modulab-data', 'modulab-exp', 'modulab-proj' or None."""
    p = Path(path)
    try:
        head = p.read_bytes()[:512]
    except OSError:
        return None
    if head.startswith(b"SMaRT_Data"):
        return "smart-data"
    if head.startswith(b"SMaRT_Experiment"):
        return "smart-exp"
    if p.name.lower() == "proj.info" or b"<ProjectClass" in head:
        return "modulab-proj"
    if p.name.lower() == "exper.info" or b"<ExperimentClass" in head:
        return "modulab-exp"
    if p.suffix.lower() == ".data" and head[:2] == b"\x03\x00":
        return "modulab-data"
    return None


# ------------------------------------------------------------------ SMaRT

def read_smart_data(path, name=None):
    b = Path(path).read_bytes()
    if not b.startswith(b"SMaRT_Data"):
        raise ValueError("Not a SMaRT data file")
    name = name or Path(path).name
    start = _ole(struct.unpack("<d", b[48:56])[0])
    rows = []
    F = 82                                   # frequency field of the first record
    while F + 64 <= len(b):
        idx = struct.unpack("<i", b[F - 14:F - 10])[0]
        t, f, amp = struct.unpack("<3d", b[F - 8:F + 16])
        zr, zi = struct.unpack("<2d", b[F + 48:F + 64])
        if idx != len(rows) or not (0 < f < 1e10) or not np.isfinite(zr + zi):
            break
        rng = struct.unpack("<2h", b[F + 64:F + 68]) if F + 68 <= len(b) else (0, 0)
        rows.append((f, zr, zi, amp, t, rng[0], rng[1]))
        F += 84
    if len(rows) < 3:
        raise ValueError(f"{name}: SMaRT data file with no readable records")
    a = np.array(rows)
    s = Spectrum(name, a[:, 0], a[:, 1] + 1j * a[:, 2], meta={
        "source": name, "instrument": "Solartron (SMaRT)",
        "columns": f"SMaRT binary, {len(rows)} points",
        "start": start.isoformat(sep=" ", timespec="seconds") if start else "",
        "amplitude_V": float(np.median(a[:, 3])),
        "duration_s": float((a[:, 4].max() - a[:, 4].min()) * 86400),
        "range_changes_Hz": _range_changes(a[:, 0], a[:, 5:7])})
    return [s]


def _range_changes(freq, ranges):
    """Frequencies of the first point measured on a new V or I range."""
    ranges = np.asarray(ranges)
    return [float(freq[i]) for i in range(1, len(freq))
            if np.any(ranges[i] != ranges[i - 1])]


def smart_experiment_info(path) -> dict:
    """Data-file path and frequency list from a SMaRT experiment (.exp) file."""
    b = Path(path).read_bytes()
    txt = b.decode("latin-1")
    m = re.search(r"[A-Za-z]:\\[^\x00\r\n]*?\.dat", txt)
    return {"data_path": m.group(0).strip() if m else None}


def read_smart_experiment(path, name=None):
    info = smart_experiment_info(path)
    p = Path(path)
    if info["data_path"]:
        target = info["data_path"].replace("\\", "/").split("/")[-1]
        for cand in p.parent.iterdir():
            if cand.name.lower() == target.lower() or cand.name.lower().endswith("_" + target.lower()):
                if sniff(cand) == "smart-data":
                    return read_smart_data(cand, name=name or cand.name)
        raise ValueError(
            f"{p.name} is a SMaRT experiment set-up file and holds no measurements. "
            f"The data are in '{target}' (saved on the instrument PC as {info['data_path']}). "
            "Import that file, or put it in the same folder.")
    raise ValueError(f"{p.name} is a SMaRT experiment set-up file and holds no measurements.")


# ------------------------------------------------------------------ ModuLab

def _xml_value(text, tag, attr="Value"):
    m = re.search(rf"<{tag}\b[^>]*\b{attr}=\"([^\"]*)\"[^>]*?(?:Units=\"([^\"]*)\")?", text)
    return (m.group(1), m.group(2)) if m else (None, None)


def modulab_cell(exper_info_path) -> dict:
    """Area (cm²) and thickness (mm) from exper.info, if they were set."""
    t = Path(exper_info_path).read_text(encoding="utf-8", errors="replace")
    out = {}
    v, u = _xml_value(t, "Area")
    if v:
        out["area_cm2"] = float(v)
    v, u = _xml_value(t, "Thickness")
    if v:
        out["thickness_mm"] = float(v)
    m = re.search(r"<Name>([^<]*)</Name>", t)
    if m:
        out["name"] = m.group(1)
    return out


def read_modulab_data(path, name=None):
    """Binary ModuLab *_0.data file."""
    b = Path(path).read_bytes()
    name = name or Path(path).name
    best = None
    for o in range(0, min(len(b) - 8, 20000)):
        f0 = struct.unpack("<d", b[o:o + 8])[0]
        if not (1e-6 < f0 < 1e9):
            continue
        n, prev = 0, None
        while o + n * 148 + 36 <= len(b):
            f = struct.unpack("<d", b[o + n * 148:o + n * 148 + 8])[0]
            if not (1e-6 < f < 1e9):
                break
            if prev is not None and abs(np.log10(f / prev)) > 2:
                break
            prev = f
            n += 1
        if n >= 5 and (best is None or n > best[1]):
            best = (o, n)
    if best is None:
        raise ValueError(f"{name}: no impedance records found")
    o, n = best
    f, Z = [], []
    for k in range(n):
        base = o + k * 148
        f.append(struct.unpack("<d", b[base:base + 8])[0])
        ar, ai, vr, vi = struct.unpack("<4f", b[base + 20:base + 36])
        Z.append(complex(vr, vi) / complex(ar, ai) if (ar or ai) else np.nan)
    return [Spectrum(name, np.array(f), np.array(Z), meta={
        "source": name, "instrument": "Solartron ModuLab XM",
        "columns": f"ModuLab binary, {n} points"})]


def read_modulab_csv(path, name=None):
    """CSV written by ModuLab: metadata lines, quoted fields, ', ' separators,
    decimal commas inside the quotes."""
    name = name or Path(path).name
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    rows = list(csv.reader(lines, skipinitialspace=True))
    hdr_i = next(i for i, r in enumerate(rows)
                 if any("Frequency" in c for c in r) and any("Z'" in c for c in r))
    header = [c.strip() for c in rows[hdr_i]]
    data = []
    for r in rows[hdr_i + 1:]:
        if len(r) < len(header):
            continue
        vals = []
        for c in r[:len(header)]:
            c = c.strip().replace(",", ".")
            try:
                vals.append(float(c) if c else np.nan)
            except ValueError:
                vals.append(np.nan)
        data.append(vals)
    arr = np.array(data)
    keep = [i for i in range(arr.shape[1]) if np.isfinite(arr[:, i]).all()]
    meta_lines = {r[0].rstrip(":").strip(): (r[1].strip() if len(r) > 1 else "")
                  for r in rows[:hdr_i] if r}
    out = _columns_to_spectra(name, [header[i] for i in keep], arr[:, keep], imag_sign=1.0)
    rcols = [i for i, h in enumerate(header) if "range" in h.lower() and i in keep]
    fcol = next((i for i, h in enumerate(header) if h.lower().startswith("frequency")), None)
    changes = _range_changes(arr[:, fcol], arr[:, rcols]) if rcols and fcol is not None else []
    for s in out:
        s.meta.update({"instrument": "Solartron ModuLab XM", "range_changes_Hz": changes,
                       "experiment": meta_lines.get("Experiment", ""),
                       "start": (meta_lines.get("Start date", "") + " "
                                 + meta_lines.get("Start time", "")).strip()})
    return out


def is_modulab_csv(path) -> bool:
    try:
        head = Path(path).read_text(encoding="utf-8-sig", errors="replace")[:600]
    except OSError:
        return False
    return head.startswith("Experiment:,") and '"Frequency (Hz)"' in head


def read_modulab_experiment(folder_or_info, name=None):
    """One ModuLab experiment folder (or its exper.info)."""
    p = Path(folder_or_info)
    folder = p.parent if p.is_file() else p
    info = folder / "exper.info"
    cell = modulab_cell(info) if info.exists() else {}
    label = cell.get("name", folder.name)
    spectra = []
    csvs = [c for c in sorted(folder.glob("*.csv")) if is_modulab_csv(c)]
    # one CSV per measurement step; "Instrument Group.csv" duplicates the step CSV
    csvs = [c for c in csvs if not c.name.lower().startswith("instrument group")] or csvs
    if csvs:
        for c in csvs:
            for s in read_modulab_csv(c, name=label if len(csvs) == 1 else f"{label} [{c.stem}]"):
                spectra.append(s)
    else:
        for d in sorted(folder.glob("*.data/*_*.data")):
            for s in read_modulab_data(d, name=label):
                spectra.append(s)
    for s in spectra:
        s.meta.update({k: v for k, v in cell.items() if k != "name"})
        s.meta["source"] = str(folder.name)
    if not spectra:
        raise ValueError(f"No impedance data found in ModuLab experiment '{folder.name}'")
    return spectra


def read_modulab_project(folder_or_proj):
    """Every experiment of a ModuLab project folder (the one holding proj.info)."""
    p = Path(folder_or_proj)
    folder = p.parent if p.is_file() else p
    out = []
    for sub in sorted(x for x in folder.iterdir() if x.is_dir()):
        if (sub / "exper.info").exists():
            try:
                out += read_modulab_experiment(sub)
            except ValueError:
                pass
    if not out:
        raise ValueError(f"No ModuLab experiments with impedance data in '{folder.name}'")
    return out
