"""DC polarization (chronoamperometry): electronic conductivity and transference numbers.

Two standard experiments:

* Ion-blocking electrodes (Au|NZSP|Au, Pt, stainless steel, carbon).
  A constant voltage V is applied; the ionic current dies away as ions pile
  up at the electrodes and the remaining steady current I_ss is electronic
  (Hebb-Wagner / Wagner polarization):

      sigma_e = I_ss * L / (V * A)
      t_e = sigma_e / sigma_total,   t_ion = 1 - t_e

* Non-blocking electrodes (Na|NZSP|Na), Bruce-Vincent-Evans method
  (Evans, Vincent & Bruce, Polymer 1987; Bruce & Vincent 1989):

      t+ = I_ss (dV - I_0 R_0) / [ I_0 (dV - I_ss R_ss) ]

  with R_0 and R_ss the interfacial resistances measured by EIS before and
  after polarization. I_0 is best taken as dV / R_total,0 from the EIS
  measured just before polarization, because the first sampled current
  depends on the instrument's sampling time.

The steady state is judged from the last part of the transient (default:
last 10 % of the time): mean current, its scatter and its drift per hour.
A sum of exponentials I(t) = I_inf + sum a_k exp(-t/tau_k) fitted to the
transient gives an extrapolated I_inf as a cross-check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .readers import _norm, _read_lines, _split_line, _to_floats


@dataclass
class Chrono:
    """A current transient: time in s, current in A, voltage in V (optional)."""
    name: str
    t: np.ndarray
    I: np.ndarray
    V: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        t = np.asarray(self.t, float)
        I = np.asarray(self.I, float)
        ok = np.isfinite(t) & np.isfinite(I)
        V = None if self.V is None else np.asarray(self.V, float)
        if V is not None:
            ok &= np.isfinite(V)
        order = np.argsort(t[ok], kind="stable")
        self.t = t[ok][order]
        self.I = I[ok][order]
        self.V = None if V is None else V[ok][order]


# ------------------------------------------------------------------ reading

def _num_prefix(parts):
    """Leading numeric fields of a row (Gamry rows end in a text 'Over' flag)."""
    out = []
    for p in parts:
        try:
            out.append(float(p.strip().replace(",", ".")))
        except ValueError:
            break
    return out


_T_UNITS = {"s": 1.0, "sec": 1.0, "ms": 1e-3, "min": 60.0, "h": 3600.0, "hr": 3600.0}
_I_UNITS = {"a": 1.0, "ma": 1e-3, "ua": 1e-6, "µa": 1e-6, "μa": 1e-6, "na": 1e-9, "pa": 1e-12}
_V_UNITS = {"v": 1.0, "mv": 1e-3}


def _unit(name, table, default):
    n = name.lower().replace(" ", "")
    m = re.search(r"[\(/\[]\s*([a-zµμ]+)\s*[\)\]]?\s*$", n)
    if m and m.group(1) in table:
        return table[m.group(1)]
    return default


def _columns(names):
    """Indices of time, current, voltage columns."""
    nn = [_norm(n) for n in names]

    def find(pats, exclude=None):
        for pat in pats:
            for i, n in enumerate(nn):
                if re.search(pat, n) and not (exclude and re.search(exclude, n)):
                    return i
        return None

    it = find([r"^time", r"^t\s*[\(/\[]", r"^t$", r"elapsed", r"^time/s", r"^t_s"])
    ii = find([r"^<i>", r"^i\s*[\(/\[]", r"^i$", r"^im$", r"current", r"^i_"],
              exclude=r"range|density|/cm|cycle|ox/red|\|i\|")
    iv = find([r"^ewe", r"^<ewe>", r"^ecell", r"^vf$", r"^e\s*[\(/\[]", r"^v\s*[\(/\[]",
               r"^voltage", r"^potential", r"^u\s*[\(/\[]", r"^e$", r"^v$"],
              exclude=r"range|ece\b|control")
    return it, ii, iv


def _table_to_chrono(name, names, rows, i_default=1.0, t_default=1.0):
    it, ii, iv = _columns(names)
    if it is None or ii is None:
        raise ValueError(f"{name}: no time and current columns found in {names}")
    data = np.asarray(rows, float)
    ts = _unit(names[it], _T_UNITS, t_default)
    cs = _unit(names[ii], _I_UNITS, i_default)
    V = None
    if iv is not None:
        V = data[:, iv] * _unit(names[iv], _V_UNITS, 1.0)
    return Chrono(name, data[:, it] * ts, data[:, ii] * cs, V,
                  meta={"columns": f"t={names[it]}, I={names[ii]}"
                        + (f", V={names[iv]}" if iv is not None else "")})


def read_chrono(path, name=None) -> Chrono:
    """Read a chronoamperometry file.

    EC-Lab .mpt (CA, CP or any technique with time/s and <I>/mA columns),
    Gamry CHRONOA .DTA (CURVE table: T, Vf, Im), Excel and text/CSV tables
    with time and current columns. Units are taken from the headers
    (s/min/h; A/mA/µA/nA); without a unit the current is taken as A.
    """
    path = Path(path)
    name = name or path.name
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        import pandas as pd

        df = pd.read_excel(path)
        return _table_to_chrono(name, [str(c) for c in df.columns], df.to_numpy(float))
    lines = _read_lines(path)
    if ext == ".mpt":
        n_header = None
        for line in lines[:10]:
            m = re.search(r"Nb header lines\s*:\s*(\d+)", line)
            if m:
                n_header = int(m.group(1))
                break
        if n_header:
            names = lines[n_header - 1].split("\t")
            rows = [v[: len(names)] for line in lines[n_header:]
                    if (v := _to_floats(_split_line(line.strip())))]
            w = min(len(r) for r in rows)
            ch = _table_to_chrono(name, names[:w], [r[:w] for r in rows], i_default=1e-3)
            ch.meta["format"] = "EC-Lab .mpt"
            return ch
    if ext == ".dta":
        for i, line in enumerate(lines):
            if line.strip().upper().startswith("CURVE") and "TABLE" in line.upper():
                names = lines[i + 1].strip().split("\t")
                rows = []
                for l2 in lines[i + 3:]:
                    v = _num_prefix(l2.strip().split("\t"))
                    if len(v) < 3:
                        break
                    rows.append(v[: len(names)])
                w = min(len(r) for r in rows)
                names = [n.strip() for n in names[:w]]
                # Gamry: Pt, T (s), Vf (V), Im (A), ...
                names = ["#" if n == "Pt" else n for n in names]
                ch = _table_to_chrono(name, names, [r[:w] for r in rows])
                ch.meta["format"] = "Gamry .DTA"
                return ch
    # generic text: header line = last non-numeric line before the numbers
    header, rows = None, []
    for line in lines:
        parts = _split_line(line.strip())
        if not line.strip():
            continue
        v = _to_floats(parts)
        if v:
            if header is not None:
                rows.append(v)
        elif not rows:
            header = parts
    if header is None or not rows:
        raise ValueError(f"{name}: no table with a header line found")
    w = min(min(len(r) for r in rows), len(header))
    ch = _table_to_chrono(name, header[:w], [r[:w] for r in rows])
    ch.meta["format"] = "text"
    return ch


# ------------------------------------------------------------------ analysis

def steady_state(t, I, tail: float = 0.1) -> dict:
    """Mean current over the last `tail` fraction of the time and its drift."""
    t, I = np.asarray(t, float), np.asarray(I, float)
    t0 = t[-1] - tail * (t[-1] - t[0])
    m = t >= t0
    if m.sum() < 3:
        m = np.zeros_like(t, bool)
        m[-3:] = True
    tt, ii = t[m], I[m]
    mean = float(np.mean(ii))
    std = float(np.std(ii, ddof=1)) if ii.size > 1 else np.nan
    slope = float(np.polyfit(tt, ii, 1)[0]) if ii.size > 2 and np.ptp(tt) > 0 else np.nan
    drift = 100 * slope * 3600 / mean if mean != 0 else np.nan
    return {"I_ss_A": mean, "I_ss_std_A": std, "drift_pct_per_h": drift,
            "tail_from_s": float(tt[0]), "n_tail": int(ii.size)}


def fit_decay(t, I, n_exp: int = 2, skip_s: float = 0.0) -> dict:
    """Fit I(t) = I_inf + sum_k a_k exp(-t/tau_k) and return I_inf, a_k, tau_k."""
    from scipy.optimize import least_squares

    t, I = np.asarray(t, float), np.asarray(I, float)
    m = t >= t[0] + skip_s
    t, I = t[m], I[m]
    tr = t - t[0]
    scale = np.max(np.abs(I)) or 1.0
    y = I / scale
    span = max(tr[-1], 1e-9)
    best = None
    for n in range(1, n_exp + 1):
        taus0 = np.geomspace(span / 100, span / 3, n)
        x0 = np.r_[y[-1], np.full(n, (y[0] - y[-1]) / n), np.log(taus0)]

        def resid(p, n=n):
            model = p[0] + sum(p[1 + k] * np.exp(-tr / np.exp(p[1 + n + k])) for k in range(n))
            return model - y

        lo = np.r_[-np.inf, np.full(n, -np.inf), np.full(n, np.log(span * 1e-5))]
        hi = np.r_[np.inf, np.full(n, np.inf), np.full(n, np.log(span * 100))]
        try:
            r = least_squares(resid, x0, bounds=(lo, hi))
        except ValueError:
            continue
        ss = float(np.sum(r.fun ** 2))
        bic = tr.size * np.log(ss / tr.size + 1e-300) + (2 * n + 1) * np.log(tr.size)
        if best is None or bic < best[0]:
            best = (bic, n, r.x)
    if best is None:
        raise ValueError("decay fit failed")
    _, n, p = best
    taus = np.exp(p[1 + n:])
    order = np.argsort(taus)
    model = scale * (p[0] + sum(p[1 + k] * np.exp(-tr / taus[k]) for k in range(n)))
    return {"I_inf_A": float(p[0] * scale), "a_A": (p[1:1 + n] * scale)[order].tolist(),
            "tau_s": taus[order].tolist(), "n_exp": n, "t_fit": t, "I_fit": model}


def bruce_vincent(I0, Iss, dV, R0, Rss) -> float:
    """Cation transference number t+ (Bruce-Vincent-Evans)."""
    return Iss * (dV - I0 * R0) / (I0 * (dV - Iss * Rss))


@dataclass
class DCResult:
    name: str
    mode: str
    V_applied: float
    I_ss: float
    I_ss_std: float
    drift_pct_per_h: float
    I_inf: float | None
    I0: float
    duration_h: float
    steady: bool
    sigma_e: float | None = None
    sigma_total: float | None = None
    t_e: float | None = None
    t_ion: float | None = None
    t_plus: float | None = None
    R0: float | None = None
    Rss: float | None = None
    decay: dict | None = None
    warnings: list = field(default_factory=list)

    def rows(self):
        def g(v, f="{:.4g}"):
            return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)

        out = [("Experiment", "ion-blocking electrodes (σₑ)" if self.mode == "blocking"
                else "non-blocking electrodes (Bruce–Vincent)"),
               ("Applied voltage ΔV", g(self.V_applied, "{:.4g} V")),
               ("Duration", g(self.duration_h, "{:.3g} h")),
               ("Initial current I₀", g(self.I0, "{:.4e} A")),
               ("Steady-state current I_ss (tail mean)", g(self.I_ss, "{:.4e} A")
                + (f"  ± {self.I_ss_std:.2e}" if np.isfinite(self.I_ss_std) else "")),
               ("Drift over the tail", g(self.drift_pct_per_h, "{:+.2f} %/h")),
               ("Extrapolated I∞ (exponential fit)", g(self.I_inf, "{:.4e} A"))]
        if self.decay:
            out.append(("Decay time constants", ", ".join(f"{x:.3g} s" for x in self.decay["tau_s"])))
        if self.mode == "blocking":
            out += [("Electronic conductivity σₑ", g(self.sigma_e, "{:.3e} S/cm")),
                    ("Total conductivity σ (EIS)", g(self.sigma_total, "{:.3e} S/cm")),
                    ("Electronic transference number tₑ", g(self.t_e, "{:.3e}")),
                    ("Ionic transference number t_ion", g(self.t_ion, "{:.6f}"))]
        else:
            out += [("R₀ interface before (EIS)", g(self.R0, "{:.4g} Ω")),
                    ("R_ss interface after (EIS)", g(self.Rss, "{:.4g} Ω")),
                    ("Cation transference number t₊", g(self.t_plus, "{:.4f}"))]
        return out


def analyse(ch: Chrono, mode: str = "blocking", V: float | None = None,
            thickness_cm: float | None = None, area_cm2: float | None = None,
            sigma_total: float | None = None, R0: float | None = None,
            Rss: float | None = None, R_total0: float | None = None,
            I0: float | None = None, tail: float = 0.1, n_exp: int = 2,
            drift_limit: float = 1.0) -> DCResult:
    """Evaluate a DC polarization transient.

    V: applied voltage (V); taken from the voltage column when not given.
    sigma_total: total conductivity from EIS (S/cm) for t_ion.
    R0, Rss: interfacial resistances before/after polarization (Ohm) for
    Bruce-Vincent; R_total0 (Ohm) gives I0 = V/R_total0.
    drift_limit: |drift| in %/h above which the steady state is doubted.
    """
    warn = []
    t, I = ch.t, ch.I
    sign = np.sign(np.median(I[-max(3, I.size // 10):])) or 1.0
    I = I * sign                                   # analyse the magnitude
    if V is None:
        if ch.V is None:
            raise ValueError("Give the applied voltage: the file has no voltage column")
        V = float(abs(np.median(ch.V[t >= t[-1] - tail * (t[-1] - t[0])])))
    V = abs(V)
    ss = steady_state(t, I, tail)
    try:
        dec = fit_decay(t, I, n_exp=n_exp)
    except (ValueError, np.linalg.LinAlgError):
        dec = None
        warn.append("The exponential decay fit failed; I_ss is the tail mean only.")
    if I0 is None:
        I0 = V / R_total0 if R_total0 else float(I[0])
        if not R_total0 and mode != "blocking":
            warn.append("I₀ is the first sampled current. Give R_total from the EIS before "
                        "polarization to use I₀ = ΔV/R_total (less sensitive to sampling).")
    steady = bool(np.isfinite(ss["drift_pct_per_h"]) and abs(ss["drift_pct_per_h"]) <= drift_limit)
    if not steady:
        warn.append(f"The current still drifts by {ss['drift_pct_per_h']:+.2f} %/h over the last "
                    f"{100 * tail:.0f} % of the run: steady state may not be reached; "
                    "polarize longer or compare with the extrapolated I∞.")
    if dec is not None and ss["I_ss_A"] > 0:
        dev = abs(dec["I_inf_A"] - ss["I_ss_A"]) / ss["I_ss_A"]
        if dev > 0.1:
            warn.append(f"The extrapolated I∞ differs from the tail mean by {100 * dev:.0f} %.")
    if ss["I_ss_A"] <= 0:
        warn.append("The steady-state current is not positive; check the sign convention "
                    "and the instrument's offset current.")
    if 0 < ss["I_ss_A"] < 1e-10:
        warn.append("I_ss is below 100 pA: compare it with the instrument's current "
                    "resolution and leakage on the range used.")
    res = DCResult(ch.name, mode, V, ss["I_ss_A"], ss["I_ss_std_A"], ss["drift_pct_per_h"],
                   None if dec is None else dec["I_inf_A"], I0, float((t[-1] - t[0]) / 3600),
                   steady, decay=dec, warnings=warn, R0=R0, Rss=Rss, sigma_total=sigma_total)
    if mode == "blocking":
        if thickness_cm and area_cm2:
            res.sigma_e = ss["I_ss_A"] * thickness_cm / (V * area_cm2)
            if sigma_total:
                res.t_e = res.sigma_e / sigma_total
                res.t_ion = 1 - res.t_e
                if res.t_e > 0.5:
                    warn.append("σₑ is more than half of σ_total: are the electrodes really "
                                "ion-blocking?")
        else:
            warn.append("Give the pellet thickness and area to calculate σₑ.")
    else:
        if R0 is not None and Rss is not None:
            res.t_plus = bruce_vincent(I0, ss["I_ss_A"], V, R0, Rss)
            if not (0 <= res.t_plus <= 1.05):
                warn.append("t₊ falls outside 0–1: check ΔV, I₀ and the interfacial "
                            "resistances (they must be in Ω, for the whole cell).")
        else:
            warn.append("Give R₀ and R_ss (interfacial resistance before/after, from EIS) "
                        "for the Bruce–Vincent t₊.")
    return res
