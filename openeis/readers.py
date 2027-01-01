"""Readers for impedance data files.

Supported
  .mpt  Biologic EC-Lab text export (tab separated, decimal comma accepted)
  .mpr  Biologic binary, if the optional `galvani` package is installed
  .DTA  Gamry
  .z    ZView / ZPlot
  .csv .txt .dat  generic columns: frequency, Z', Z'' (header optional)

All readers return a list of Spectrum objects with frequency in Hz and
Z = Z' + jZ'' in Ohm, sorted from high to low frequency, with Z'' < 0 for
capacitive behaviour. A file holding several spectra (EC-Lab loops,
"z cycle" or "cycle number" columns) is split into one Spectrum per loop.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Spectrum:
    """One impedance spectrum.

    mask marks the active points (True = used in analysis). Points are never
    deleted when masked, so masking can always be undone.
    """
    name: str
    f: np.ndarray
    Z: np.ndarray
    T_C: float | None = None
    meta: dict = field(default_factory=dict)
    mask: np.ndarray | None = None

    def __post_init__(self):
        f = np.asarray(self.f, dtype=float)
        Z = np.asarray(self.Z, dtype=complex)
        mask = np.ones(f.size, bool) if self.mask is None else np.asarray(self.mask, bool)
        good = np.isfinite(f) & np.isfinite(Z) & (f > 0)
        order = np.argsort(-f[good], kind="stable")
        self.f = f[good][order]
        self.Z = Z[good][order]
        self.mask = mask[good][order]
        if self.T_C is None:
            self.T_C = temperature_from_name(self.name)

    @property
    def n_active(self):
        return int(self.mask.sum())

    def active(self) -> "Spectrum":
        """Copy holding only the active points."""
        m = self.mask
        return Spectrum(self.name, self.f[m], self.Z[m], self.T_C, dict(self.meta))

    def set_range(self, fmin=None, fmax=None, active=True):
        """Activate (or deactivate) every point inside [fmin, fmax]."""
        m = np.ones(self.f.size, bool)
        if fmin:
            m &= self.f >= fmin
        if fmax:
            m &= self.f <= fmax
        self.mask[m] = active

    def copy(self):
        return Spectrum(self.name, self.f.copy(), self.Z.copy(), self.T_C, dict(self.meta),
                        self.mask.copy())

    def trimmed(self, fmin=None, fmax=None, drop_inductive=False):
        m = self.mask.copy()
        if fmin:
            m &= self.f >= fmin
        if fmax:
            m &= self.f <= fmax
        if drop_inductive:
            m &= self.Z.imag < 0
        return Spectrum(self.name, self.f[m], self.Z[m], self.T_C, dict(self.meta))


_T_RE = re.compile(
    r"(?<![A-Za-z0-9.])(m|-|minus)?(\d+(?:[.p]\d+)?)\s*(?:°|deg)?\s*(C|K)(?![A-Za-z])",
    re.IGNORECASE,
)


def temperature_from_name(name: str, pattern: str | None = None) -> float | None:
    r"""'NZSP_25C', 'run_m20C', 'cell 298K', '-40degC' -> temperature in degC.

    pattern: optional regular expression with a named group 'T' (and optional
    group 'unit' holding C or K), e.g. r"_T(?P<T>-?\d+)_" for 'S1_T-40_run.mpt'.
    """
    if pattern:
        m = re.search(pattern, Path(name).name)
        if not m or m.groupdict().get("T") is None:
            return None
        val = float(m.group("T").replace("m", "-").replace("p", "."))
        unit = (m.groupdict().get("unit") or "C").upper()
        return val - 273.15 if unit == "K" else val
    m = _T_RE.search(Path(name).stem.replace("_", " "))
    if not m:
        return None
    val = float(m.group(2).replace("p", "."))
    if m.group(1):
        val = -val
    if m.group(3).upper() == "K":
        val -= 273.15
    return val


# --------------------------------------------------------------------- helpers

def _split_line(line: str):
    if '"' in line and "\t" not in line:
        # quoted CSV: commas inside quotes are decimal commas (ModuLab, Excel FR/DE)
        import csv as _csv

        delim = ";" if line.count(";") > line.count('","') and ";" in line else ","
        parts = next(_csv.reader([line], delimiter=delim, skipinitialspace=True))
        return [p.strip().replace(",", ".") for p in parts]
    if "\t" in line:
        parts, dec_comma = line.split("\t"), True
    elif ";" in line:
        parts, dec_comma = line.split(";"), True
    elif "," in line:
        parts, dec_comma = line.split(","), False
    else:
        parts, dec_comma = line.split(), True
    parts = [p.strip() for p in parts]
    if dec_comma:
        parts = [p.replace(",", ".") for p in parts]
    return parts


def _to_floats(parts):
    out = []
    for p in parts:
        if p == "":
            continue
        try:
            out.append(float(p))
        except ValueError:
            return None
    return out


def _find_col(names, *patterns):
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for i, n in enumerate(names):
            if rx.search(n):
                return i
    return None


def _read_lines(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace").splitlines()


def _imag_sign_from_name(name):
    n = name.replace(" ", "")
    return -1.0 if n.startswith("-") or n.lower().startswith("minus") else 1.0


_PRIMES = str.maketrans({"\u2019": "'", "\u2032": "'", "\u2018": "'", "\u00b4": "'", "`": "'",
                         "\u2033": "''", "\u201c": "''", "\u201d": "''", '"': "''",
                         "\u2212": "-", "\u03a9": "ohm", "\u2126": "ohm"})


def _norm(name: str) -> str:
    """Lower-case column name with unified primes, minus signs and Ohm."""
    return " ".join(name.translate(_PRIMES).lower().split())


_PAT = {
    "f": [r"^freq", r"frequen", r"^f\s*[\(/\[]", r"^f$", r"^f_hz", r"\(hz\)", r"/hz\b"],
    "re": [r"re\s*\(\s*z\s*\)", r"z\s*real", r"zreal", r"\bz_?re\b", r"(^|[^-'])z'(?!')",
           r"real\s*part", r"^re\b", r"^real", r"z\s*prime"],
    "im": [r"im\s*\(\s*z\s*\)", r"z\s*imag", r"zimag", r"\bz_?im\b", r"z''", r"imag",
           r"double\s*prime"],
    "mod": [r"\|z\|", r"\bzmod\b", r"z\s*mod", r"modulus", r"magnitude", r"^z\s*[\(/\[]",
            r"^z$", r"^\|?z\|?\s*\(ohm", r"impedance\s*[\(/\[]"],
    "ph": [r"phase", r"theta", r"\u03b8", r"angle", r"\bphi\b", r"^ph\b", r"\bzphz\b"],
}
_SKIP = re.compile(r"fit|calc|sim|model|admit|\by'|permitt|eps|modul?us\s*m|^m'|c'|cap")


def _detect(names):
    """Indices of frequency, Z', Z'', |Z| and phase columns (None if absent)."""
    normed = [_norm(n) for n in names]
    out = {}
    taken = set()
    for key in ("f", "re", "im", "mod", "ph"):
        for pat in _PAT[key]:
            rx = re.compile(pat)
            hit = next((i for i, n in enumerate(normed)
                        if i not in taken and rx.search(n) and not _SKIP.search(n)), None)
            if hit is not None:
                out[key] = hit
                taken.add(hit)
                break
    return out, normed


def _unit_scale(raw: str, kind: str) -> float:
    """Multiplier for k/M/m prefixes on Ohm or Hz in a column header."""
    t = raw.translate(_PRIMES)
    unit = "ohm" if kind == "ohm" else "hz"
    m = re.search(r"([kKMmuµG]?)\s*" + unit, t, re.IGNORECASE)
    if not m:
        return 1.0
    pre = m.group(1)
    return {"k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "m": 1e-3, "u": 1e-6, "µ": 1e-6}.get(pre, 1.0)


def _columns_to_spectra(name, names, data, imag_sign=None):
    names = [str(n).strip() for n in names] if names else []
    data = np.asarray(data, dtype=float)
    cols, normed = ({}, []) if not (names and len(names) == data.shape[1]) else _detect(names)
    note = []
    if "f" in cols and "re" in cols and "im" in cols:
        f = data[:, cols["f"]] * _unit_scale(names[cols["f"]], "hz")
        zr = data[:, cols["re"]] * _unit_scale(names[cols["re"]], "ohm")
        zi = data[:, cols["im"]] * _unit_scale(names[cols["im"]], "ohm")
        note.append(f"columns '{names[cols['f']]}', '{names[cols['re']]}', '{names[cols['im']]}'")
        neg_name = normed[cols["im"]].startswith(("-", "minus")) or "-z''" in normed[cols["im"]] \
            or "-im" in normed[cols["im"]]
        if imag_sign is None:
            if neg_name:
                imag_sign = -1.0
            elif np.median(zi) > 0:
                imag_sign = -1.0
                note.append("imaginary column looked like -Z'' and was negated")
            else:
                imag_sign = 1.0
        Z = zr + 1j * imag_sign * zi
    elif "f" in cols and "mod" in cols and "ph" in cols:
        f = data[:, cols["f"]] * _unit_scale(names[cols["f"]], "hz")
        mod = data[:, cols["mod"]] * _unit_scale(names[cols["mod"]], "ohm")
        ph = data[:, cols["ph"]]
        hdr = normed[cols["ph"]]
        rad = "rad" in hdr or ("deg" not in hdr and "\u00b0" not in hdr and np.nanmax(np.abs(ph)) <= 1.58)
        ph = ph if rad else np.deg2rad(ph)
        if hdr.startswith("-") or np.median(ph) > 0:
            ph = -ph  # stored as -phase
        Z = mod * np.exp(1j * ph)
        note.append(f"converted from '{names[cols['mod']]}' and '{names[cols['ph']]}'"
                    f" ({'rad' if rad else 'deg'})")
    else:
        f, zr, zi = data[:, 0], data[:, 1], data[:, 2]
        note.append("columns assumed f, Z', Z''")
        if imag_sign is None:
            imag_sign = -1.0 if np.median(zi) > 0 else 1.0
            if imag_sign < 0:
                note.append("imaginary column looked like -Z'' and was negated")
        Z = zr + 1j * imag_sign * zi
    sign_note = "; ".join(note)

    # split loops
    split_col = None
    if names and len(names) == data.shape[1]:
        split_col = _find_col(names, r"^z\s*cycle", r"cycle\s*number")
    groups = [np.arange(f.size)]
    if split_col is not None:
        vals = data[:, split_col]
        uniq = np.unique(vals)
        if uniq.size > 1:
            cand = [np.where(vals == u)[0] for u in uniq]
            if all(g.size >= 5 for g in cand):
                groups = cand
    if len(groups) == 1 and f.size > 10:
        # concatenated sweeps: a new sweep starts where frequency jumps up > 1 decade
        with np.errstate(divide="ignore", invalid="ignore"):
            big = np.where(f[1:] / f[:-1] > 10)[0]
        if big.size:
            edges = np.r_[0, big + 1, f.size]
            cand = [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]
            if all(g.size >= 5 for g in cand):
                groups = cand

    out = []
    for k, g in enumerate(groups):
        nm = name if len(groups) == 1 else f"{name} [{k + 1}]"
        out.append(Spectrum(nm, f[g], Z[g], meta={"source": name, "columns": sign_note}))
    return out


# --------------------------------------------------------------------- readers

def read_text(path, imag_sign=None, name=None):
    """Generic delimited text: finds the numeric block and its header line."""
    lines = _read_lines(path)
    name = name or Path(path).name
    header, rows, last_text = None, [], None
    for line in lines:
        s = line.strip()
        if not s:
            if rows:
                break
            continue
        parts = _split_line(s)
        vals = _to_floats(parts)
        if vals is not None and len(vals) >= 3:
            if not rows:
                header = last_text
            if rows and len(vals) != len(rows[0]):
                if len(vals) < len(rows[0]):
                    continue
                vals = vals[: len(rows[0])]
            rows.append(vals)
        else:
            if rows:
                break
            last_text = parts
    if not rows:
        raise ValueError(f"No numeric data with >= 3 columns found in {name}")
    if header is not None and len([h for h in header if h != ""]) != len(rows[0]):
        header = [h for h in header if h != ""]
        if len(header) != len(rows[0]):
            header = None
    return _columns_to_spectra(name, header, rows, imag_sign)


def read_biologic_mpt(path, name=None):
    lines = _read_lines(path)
    name = name or Path(path).name
    n_header = None
    for line in lines[:10]:
        m = re.search(r"Nb header lines\s*:\s*(\d+)", line)
        if m:
            n_header = int(m.group(1))
            break
    if n_header is None:
        return read_text(path, name=name)
    names = lines[n_header - 1].split("\t")
    rows = []
    for line in lines[n_header:]:
        vals = _to_floats(_split_line(line.strip()))
        if vals:
            rows.append(vals[: len(names)])
    width = min(len(r) for r in rows)
    rows = [r[:width] for r in rows]
    return _columns_to_spectra(name, names[:width], rows)


def read_biologic_mpr(path, name=None):
    try:
        from galvani import BioLogic
    except ImportError as exc:
        raise ImportError(
            "Reading .mpr needs the optional package galvani (pip install galvani), "
            "or export the file to .mpt from EC-Lab."
        ) from exc
    name = name or Path(path).name
    mpr = BioLogic.MPRfile(str(path))
    d = mpr.data
    cols = list(d.dtype.names)
    data = np.column_stack([d[c] for c in cols])
    return _columns_to_spectra(name, cols, data)


def read_gamry_dta(path, name=None):
    lines = _read_lines(path)
    name = name or Path(path).name
    out = []
    i = 0
    while i < len(lines):
        if lines[i].strip().upper().startswith("ZCURVE"):
            names = lines[i + 1].strip().split("\t")
            rows = []
            j = i + 3
            while j < len(lines):
                vals = _to_floats(_split_line(lines[j].strip()))
                if not vals:
                    break
                rows.append(vals[: len(names)])
                j += 1
            if rows:
                width = min(len(r) for r in rows)
                out += _columns_to_spectra(name, names[:width], [r[:width] for r in rows],
                                           imag_sign=1.0)
            i = j
        i += 1
    if not out:
        raise ValueError(f"No ZCURVE table found in {name}")
    return out


def read_zview(path, name=None):
    """Solartron ZPlot / ZView .z files (also written by SMaRT and other software).

    ZPlot layout: comment block ending in 'End Comments', then rows of
    Freq, Ampl, Bias, Time, Z', Z'', GD, Err, Range. Files with a header line
    of column names, or with only f, Z', Z'' columns, are handled too.
    Several sweeps in one file are split where the frequency jumps back up.
    """
    lines = _read_lines(path)
    name = name or Path(path).name
    start = 0
    for i, line in enumerate(lines):
        low = line.lower()
        if "end comments" in low or "end header" in low:
            start = i + 1
    rows, header = [], None
    last_text = None
    for line in lines[start:]:
        st = line.strip()
        if not st:
            continue
        parts = _split_line(st)
        vals = _to_floats(parts)
        if vals and len(vals) >= 3:
            if not rows:
                header = last_text
            rows.append(vals)
        elif not rows:
            last_text = [p for p in parts if p]
    if not rows:
        return read_text(path, name=name)
    width = min(len(r) for r in rows)
    arr = np.asarray([r[:width] for r in rows])
    if header is not None and len(header) >= width:
        hdr = header[:width]
        cols, _ = _detect(hdr)
        if "re" in cols and "im" in cols:
            return _columns_to_spectra(name, hdr, arr)
    if width >= 6:
        return _columns_to_spectra(name, ["Freq(Hz)", "Ampl", "Bias", "Time(Sec)", "Z'(a)",
                                          "Z''(b)"], arr[:, :6], imag_sign=1.0)
    return _columns_to_spectra(name, None, arr[:, :3], imag_sign=1.0)


def read_excel(path, name=None):
    """Each worksheet with frequency / Z' / Z'' columns becomes a spectrum."""
    import pandas as pd

    name = name or Path(path).name
    out = []
    sheets = pd.read_excel(path, sheet_name=None)
    for sheet, df in sheets.items():
        df = df.dropna(how="all")
        num = df.apply(pd.to_numeric, errors="coerce")
        num = num.loc[:, num.notna().mean() > 0.8].dropna()
        if num.shape[1] < 3 or num.shape[0] < 5:
            continue
        nm = name if len(sheets) == 1 else f"{name} [{sheet}]"
        out += _columns_to_spectra(nm, [str(c) for c in num.columns], num.to_numpy(float))
    if not out:
        raise ValueError(f"No sheet with frequency and impedance columns in {name}")
    return out


SUPPORTED = (".mpt", ".mpr", ".dta", ".z", ".csv", ".txt", ".dat", ".xlsx", ".xls", ".exp",
             ".data", ".info", ".fra")


def read_folder(folder, pattern: str | None = None):
    """Read every supported file in a folder (not recursive), sorted by name."""
    out = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in SUPPORTED:
            for s in read_file(p):
                if pattern:
                    s.T_C = temperature_from_name(s.name, pattern)
                out.append(s)
    return out


def read_file(path, name=None):
    """Dispatch on content (Solartron binaries) and extension. Returns a list of Spectrum.

    Every spectrum records the file it came from (meta 'source_file') and the
    data folder (meta 'source_dir'), which is where OpenEIS saves its results.
    """
    out = _read_file(path, name=name)
    from .output import data_folder

    folder = str(data_folder(path))
    for s in out:
        s.meta.setdefault("source_file", str(Path(path).resolve()))
        s.meta.setdefault("source_dir", folder)
    return out


def _read_file(path, name=None):
    from . import plugins
    from . import solartron as sol

    plug = plugins.reader_for(name or path)
    if plug is not None:
        out = plug[0](Path(path), name=name)
        for s in out:
            s.meta.setdefault("columns", f"plugin reader: {plug[1]}")
        return out

    kind = sol.sniff(path)
    if kind == "smart-data":
        return sol.read_smart_data(path, name=name)
    if kind == "smart-exp":
        return sol.read_smart_experiment(path, name=name)
    if kind == "modulab-proj":
        return sol.read_modulab_project(path)
    if kind == "modulab-exp":
        return sol.read_modulab_experiment(path)
    if kind == "modulab-data":
        return sol.read_modulab_data(path, name=name)
    if sol.is_modulab_csv(path):
        return sol.read_modulab_csv(path, name=name)
    from . import biologic_mtlab as mt

    if mt.is_mtlab(path):
        return mt.read_mtlab_fra(path, name=name)
    ext = Path(name or path).suffix.lower()
    if ext in (".xlsx", ".xls"):
        return read_excel(path, name=name)
    if ext == ".mpt":
        return read_biologic_mpt(path, name=name)
    if ext == ".mpr":
        return read_biologic_mpr(path, name=name)
    if ext == ".dta":
        return read_gamry_dta(path, name=name)
    if ext == ".z":
        return read_zview(path, name=name)
    return read_text(path, name=name)


def write_csv(spectrum: Spectrum, path):
    arr = np.column_stack([spectrum.f, spectrum.Z.real, spectrum.Z.imag])
    np.savetxt(path, arr, delimiter=",", header="freq_Hz,Zreal_Ohm,Zimag_Ohm", comments="")


# --------------------------------------------------------------------- import wizard

ROLES = ("ignore", "frequency", "Z′", "Z″", "−Z″", "|Z|", "phase (°)", "−phase (°)",
         "phase (rad)", "temperature")
_DELIMS = {"auto": None, "tab": "\t", "comma": ",", "semicolon": ";", "space": " "}


def split_with(line: str, delimiter: str = "auto", decimal_comma: bool = False):
    if delimiter == "auto":
        parts = _split_line(line)
    else:
        d = _DELIMS[delimiter]
        parts = line.split() if d == " " else [p.strip() for p in line.split(d)]
    if decimal_comma:
        parts = [p.replace(",", ".") for p in parts]
    return [p.strip().strip('"') for p in parts]


def preview_table(path, skip: int = 0, delimiter: str = "auto", decimal_comma: bool = False,
                  n: int = 30):
    """Rows of the file split into cells, for the import wizard preview."""
    lines = _read_lines(path)[skip:]
    return [split_with(l, delimiter, decimal_comma) for l in lines[:n] if l.strip()]


def read_with_layout(path, skip: int = 0, delimiter: str = "auto", decimal_comma: bool = False,
                     roles: dict | None = None, f_scale: float = 1.0, z_scale: float = 1.0,
                     name: str | None = None, split_sweeps: bool = True):
    """Read a column-based text file with a layout chosen by the user.

    roles maps a column index to one of ROLES. Rows that do not parse as
    numbers are skipped. Needs frequency and either Z′ with Z″ (or −Z″) or
    |Z| with a phase. A drop in frequency direction starts a new sweep.
    """
    roles = roles or {}
    inv = {v: k for k, v in roles.items() if v != "ignore"}
    if "frequency" not in inv:
        raise ValueError("Choose the frequency column")
    rows = []
    for line in _read_lines(path)[skip:]:
        if not line.strip():
            continue
        parts = split_with(line, delimiter, decimal_comma)
        try:
            vals = {k: float(parts[k]) for k in inv.values()}
        except (ValueError, IndexError):
            continue
        rows.append(vals)
    if len(rows) < 3:
        raise ValueError("Fewer than three numeric rows with these settings")
    col = {r: np.array([row[i] for row in rows]) for r, i in inv.items()}
    f = col["frequency"] * f_scale
    if "Z′" in col and ("Z″" in col or "−Z″" in col):
        im = col["Z″"] if "Z″" in col else -col["−Z″"]
        Z = (col["Z′"] + 1j * im) * z_scale
    elif "|Z|" in col and any(k in col for k in ("phase (°)", "−phase (°)", "phase (rad)")):
        if "phase (rad)" in col:
            ph = col["phase (rad)"]
        elif "phase (°)" in col:
            ph = np.radians(col["phase (°)"])
        else:
            ph = -np.radians(col["−phase (°)"])
        Z = col["|Z|"] * z_scale * np.exp(1j * ph)
    else:
        raise ValueError("Choose Z′ and Z″ (or −Z″), or |Z| and a phase column")
    T = col.get("temperature")
    name = name or Path(path).name
    # split into sweeps where the frequency direction reverses
    cuts = [0]
    if split_sweeps and f.size > 6:
        d = np.sign(np.diff(np.log(f)))
        main = np.sign(np.median(d)) or -1
        for i in range(1, d.size):
            if d[i] == -main and d[i - 1] == main and i - cuts[-1] > 3:
                cuts.append(i + 1)
    cuts.append(f.size)
    out = []
    for k in range(len(cuts) - 1):
        sl = slice(cuts[k], cuts[k + 1])
        nm = name if len(cuts) == 2 else f"{name} #{k + 1}"
        TC = float(np.nanmedian(T[sl])) if T is not None else None
        out.append(Spectrum(nm, f[sl], Z[sl], TC,
                            meta={"source": name, "columns": "import wizard: " + ", ".join(
                                f"{i + 1}={r}" for i, r in sorted(roles.items()) if r != "ignore")}))
    return out
