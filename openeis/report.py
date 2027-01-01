"""PDF reports for single fits and for temperature series.

fit_report(path, spectrum, result, ...)   one spectrum, one fit (5 pages)
series_report(path, spectra, fits, ...)   a fitted series with Arrhenius analysis

Everything is drawn with matplotlib (no extra dependencies).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from . import __version__
from . import plotting as P
from .circuits import ec_name
from .analysis import information_criteria
from .drt import compute_drt
from .kk import lin_kk, zhit
from .library import find as find_model
from .schematic import draw_circuit

A4 = (8.27, 11.69)
LM, RM = 0.08, 0.92          # left / right page margins (figure fraction)

# Irvine, Sinclair & West, Adv. Mater. 2 (1990) 132: capacitance ranges for a
# cell constant L/A = 1 cm^-1
IRVINE = [
    (1e-13, 3e-12, "bulk"),
    (3e-12, 1e-11, "minor second phase / bulk"),
    (1e-11, 1e-8, "grain boundary"),
    (1e-9, 1e-7, "surface layer"),
    (1e-7, 1e-5, "sample–electrode interface"),
    (1e-5, 1e-2, "electrochemical reaction"),
]


def assign_capacitance(C_specific):
    """Likely origin of a relaxation from its capacitance normalised to L/A = 1 cm^-1."""
    hits = [lab for lo, hi, lab in IRVINE if lo <= C_specific < hi]
    return " or ".join(hits) if hits else "outside the usual ranges"


# ---------------------------------------------------------------- statistics

def runs_test(res_real, res_imag):
    """Wald-Wolfowitz runs test on the residual signs (real then imaginary,
    each in frequency order). |z| > 2 means the residuals are not random:
    the model misses a systematic feature."""
    signs = np.concatenate([np.sign(res_real), np.sign(res_imag)])
    signs = signs[signs != 0]
    n1, n2 = int((signs > 0).sum()), int((signs < 0).sum())
    n = n1 + n2
    if n1 == 0 or n2 == 0:
        return 0, 0.0, np.inf
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n ** 2 * (n - 1))
    z = (runs - mu) / np.sqrt(var) if var > 0 else 0.0
    return runs, mu, z


def assess(result, kk, runs_z, rel_err):
    """List of (ok: bool, text) quality statements."""
    out = []
    out.append((kk.mean_residual_pct < 1.0,
                f"Kramers–Kronig: mean residual {kk.mean_residual_pct:.2f} % "
                + ("(data consistent)" if kk.mean_residual_pct < 1 else
                   "(possible drift or non-stationarity; check the measurement)")))
    rr, ri = result.residuals()
    mean_res = 100 * float(np.mean(np.hypot(rr, ri)))
    out.append((mean_res < 1.0, f"Fit residual: mean {mean_res:.2f} % of |Z|"))
    out.append((abs(runs_z) < 2.0,
                f"Residual randomness (runs test): z = {runs_z:+.2f} "
                + ("(random, no systematic misfit)" if abs(runs_z) < 2 else
                   "(systematic misfit: the circuit misses a feature or has too few elements)")))
    try:
        from scipy.stats import shapiro

        rr_, ri_ = result.residuals()
        w_, p_ = shapiro(np.concatenate([rr_, ri_]))
        out.append((p_ > 0.01, f"Residual normality (Shapiro–Wilk): W = {w_:.3f}, p = {p_:.2g} "
                    + ("(consistent with random noise)" if p_ > 0.01 else
                       "(non-Gaussian: outliers or systematic misfit)")))
    except Exception:  # noqa: BLE001
        pass
    if getattr(result, "loss", "linear") != "linear":
        out.append((True, f"Robust loss '{result.loss}' used: outlying points were down-weighted"))
    if np.isfinite(kk.pseudo_chi2) and kk.mean_residual_pct > 0:
        ratio = mean_res / max(kk.mean_residual_pct, 1e-9)
        out.append((ratio < 2.0, f"Fit residual / KK residual = {ratio:.1f} "
                    + ("(fit reaches the noise level)" if ratio < 2 else
                       "(fit is worse than the data allow)")))
    atb = list(getattr(result, "at_bound", []))
    if atb:
        out.append((False, "At a bound (not determined): " + ", ".join(atb)
                    + " — the element is probably unnecessary, or widen its bounds"))
    bad = [n for n, e in rel_err.items()
           if n not in result.fixed and n not in atb and (not np.isfinite(e) or e > 50)]
    out.append((not bad, "All parameters determined (errors < 50 %)" if not bad else
                "Poorly determined: " + ", ".join(bad) + " — remove or fix these elements"))
    if result.corr is not None:
        c = np.abs(np.nan_to_num(result.corr))
        np.fill_diagonal(c, 0)
        from .circuits import ec_name
        names = [ec_name(n) for n in result.circuit.param_names]
        i, j = np.unravel_index(np.argmax(c), c.shape)
        out.append((c[i, j] < 0.98, f"Strongest correlation: {names[i]} ~ {names[j]} "
                    f"(|r| = {c[i, j]:.3f})" + ("" if c[i, j] < 0.98 else
                                                 " — consider fixing one of them")))
    return out


# ---------------------------------------------------------------- page helpers

def _page():
    return Figure(figsize=A4)


def _header(fig, title, subtitle=""):
    fig.text(LM, 0.958, title, fontsize=15, fontweight="bold", color=P.INK)
    if subtitle:
        fig.text(LM, 0.938, subtitle, fontsize=8.5, color=P.INK2)
    fig.add_artist(_hline(0.928))


def _hline(y, color="#d9d8d3"):
    """Horizontal rule across the page (figure coordinates)."""
    from matplotlib.lines import Line2D

    return Line2D([LM, RM], [y, y], color=color, lw=0.8)


def _footer(fig, page, label):
    fig.text(LM, 0.022, f"OpenEIS {__version__} · {label}", fontsize=7, color=P.INK2)
    fig.text(RM, 0.022, f"page {page}", fontsize=7, color=P.INK2, ha="right")


def _section(fig, y, text):
    fig.text(LM, y, text, fontsize=11, fontweight="bold", color=P.INK)
    return y - 0.012


def _table(fig, rect, rows, header, col_widths=None, fontsize=7.5, row_h=None,
           highlight=None):
    """Draw a table in a figure-fraction rectangle (left, bottom, width, height)."""
    ax = fig.add_axes(rect)
    ax.axis("off")
    if not rows:
        ax.text(0, 1, "—", fontsize=fontsize, va="top", color=P.INK2)
        return ax
    t = ax.table(cellText=rows, colLabels=header, loc="upper left", cellLoc="left",
                 colLoc="left", colWidths=col_widths, bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#e4e3df")
        cell.set_linewidth(0.6)
        cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#f0efec")
            cell.set_text_props(fontweight="bold", color=P.INK)
        else:
            cell.set_text_props(color=P.INK)
            if highlight and highlight(r - 1, c):
                cell.set_text_props(color=P.RED, fontweight="bold")
    return ax


def _g(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if v == 0:
        return "0"
    return f"{v:.{d}g}" if 1e-3 <= abs(v) < 1e5 else f"{v:.{d - 1}e}"


def _zoom(ax, Z):
    i = P.spur_onset(Z)
    if i is None:
        ax.set_aspect("equal", adjustable="datalim")
        return
    xmax = 1.25 * Z.real[i]
    xmin = min(0.0, Z.real.min())
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(min(0.0, (-Z.imag).min()), xmax - xmin)
    ax.set_aspect("equal", adjustable="box")


# ---------------------------------------------------------------- single fit

def fit_report(*args, **kwargs):
    """Write a detailed PDF report of one fit (always on a light background)."""
    with P.theme("light"):
        return _fit_report(*args, **kwargs)


def series_report(*args, **kwargs):
    """Summary PDF for a fitted series (always on a light background)."""
    with P.theme("light"):
        return _series_report(*args, **kwargs)


def _fit_report(path, spectrum, result, thickness_cm=None, area_cm2=None, history=None,
               bootstrap=None, notes: str = "", drt_lambda: float = 1e-2, source=None):
    """Write a detailed PDF report of one fit.

    spectrum   the Spectrum (all points; masked points are shown but not used)
    result     FitResult
    history    list of fit records (Project.history[name])
    bootstrap  dict from analysis.bootstrap(), optional
    """
    path = Path(path)
    r = result
    s = spectrum
    act = s.active() if hasattr(s, "active") else s
    f, Z = r.f, r.Z
    from .circuits import ec_name
    names = r.circuit.param_names
    shown = [ec_name(n) for n in names]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    label = f"{s.name} · {now}"
    lib = find_model(r.circuit.string)
    ic = information_criteria(r)
    kk = lin_kk(f, Z)
    zh = zhit(f, Z)
    rr, ri = r.residuals()
    runs, mu_runs, z_runs = runs_test(rr, ri)
    rel = r.rel_err
    checks = assess(r, kk, z_runs, rel)
    geo = thickness_cm is not None and area_cm2 is not None
    pairs = r.circuit.rc_pairs(r.params)

    with PdfPages(path) as pdf:
        # ------------------------------------------------------------ page 1
        fig = _page()
        _header(fig, "Impedance fit report",
                f"{s.name}   ·   {now}   ·   {r.method or 'fit'}")
        y = _section(fig, 0.905, "Sample and data")
        T = "—" if s.T_C is None else f"{s.T_C:g} °C ({s.T_C + 273.15:.2f} K)"
        rows = [["Spectrum", s.name], ["Source file", source or s.meta.get("source", s.name)],
                ["Temperature", T],
                ["Points used", f"{f.size} of {s.f.size}"
                 + (f"  ({s.f.size - f.size} masked)" if s.f.size > f.size else "")],
                ["Frequency range used", f"{f.max():.4g} Hz – {f.min():.4g} Hz"],
                ["Columns read", s.meta.get("columns", "—")],
                ["Instrument", s.meta.get("instrument", "—")
                 + (f", started {s.meta['start']}" if s.meta.get("start") else "")],
                ["Range switches", ", ".join(f"{x:.4g} Hz" for x in s.meta.get("range_changes_Hz", []))
                 or "none recorded"]]
        if geo:
            rows += [["Thickness / area", f"{thickness_cm * 10:.3f} mm  /  {area_cm2:.4f} cm²"
                      f"   (L/A = {thickness_cm / area_cm2:.4f} cm⁻¹)"]]
        _table(fig, [LM, y - 0.026 * len(rows), RM - LM, 0.026 * len(rows)], rows,
               ["Item", "Value"], col_widths=[0.28, 0.72])
        y -= 0.026 * len(rows) + 0.035

        y = _section(fig, y, "Model")
        fig.text(LM, y - 0.012, (lib.name + "   ·   " if lib else "") + r.circuit.paper,
                 fontsize=9, color=P.BLUE, family="monospace")
        if lib:
            fig.text(LM, y - 0.032, lib.description, fontsize=8, color=P.INK2, wrap=True)
        axs = fig.add_axes([LM, y - 0.215, RM - LM, 0.16])
        draw_circuit(axs, r.circuit, r.params)
        y -= 0.24

        y = _section(fig, y, "Fit statistics")
        rows = [["Weighting / loss", f"{r.weighting} / {getattr(r, 'loss', 'linear')}",
                 "χ² (reduced)", f"{r.chi2:.4e}"],
                ["Data points (×2 for Re, Im)", str(f.size), "Free parameters", str(ic["k"])],
                ["Degrees of freedom", str(2 * f.size - ic["k"]), "Function evaluations",
                 str(r.nfev or "—")],
                ["AIC", f"{ic['AIC']:.2f}", "BIC", f"{ic['BIC']:.2f}"],
                ["Lin-KK mean residual", f"{kk.mean_residual_pct:.3f} %", "Z-HIT mean residual",
                 f"{zh.mean_residual_pct:.3f} %"],
                ["Residual runs", f"{runs} (expected {mu_runs:.1f})", "Runs-test z",
                 f"{z_runs:+.2f}"]]
        _table(fig, [LM, y - 0.026 * len(rows), RM - LM, 0.026 * len(rows)], rows,
               ["Quantity", "Value", "Quantity", "Value"], col_widths=[0.3, 0.2, 0.3, 0.2])
        y -= 0.026 * len(rows) + 0.035

        y = _section(fig, y, "Assessment")
        for ok, text in checks:
            y -= 0.022
            fig.text(LM, y, "✓" if ok else "!", fontsize=10, fontweight="bold",
                     color=P.GREEN if ok else P.RED)
            fig.text(LM + 0.03, y, text, fontsize=8.5, color=P.INK)
        _footer(fig, 1, label)
        pdf.savefig(fig)

        # ------------------------------------------------------------ page 2: plots
        fig = _page()
        _header(fig, "Data and fit", f"{s.name}   ·   {r.circuit.paper}")
        ff = np.logspace(np.log10(f.max()), np.log10(f.min()), 500)
        zf = r.circuit.impedance(r.params, ff)
        m = s.mask if hasattr(s, "mask") else np.ones(s.f.size, bool)
        a1 = fig.add_axes([LM + 0.03, 0.56, 0.38, 0.33])
        a2 = fig.add_axes([0.56, 0.56, 0.36, 0.33])
        a3 = fig.add_axes([LM + 0.03, 0.33, 0.84, 0.17])
        a4 = fig.add_axes([LM + 0.03, 0.08, 0.84, 0.19])
        for ax, zoom in ((a1, True), (a2, False)):
            ax.plot(s.Z.real[m], -s.Z.imag[m], "o", ms=3.5, color=P.BLUE, mec="white",
                    mew=0.4, label="data")
            if (~m).any():
                ax.plot(s.Z.real[~m], -s.Z.imag[~m], "x", ms=4, color="#9b9a95", label="masked")
            ax.plot(zf.real, -zf.imag, "-", lw=1.8, color=P.ORANGE, label="fit")
            ax.set_xlabel("Z′ / Ω")
            ax.set_ylabel("−Z″ / Ω")
            ax.ticklabel_format(style="sci", scilimits=(-3, 4))
            ax.set_title("Nyquist, arcs" if zoom else "Nyquist, full range", fontsize=9,
                         loc="left")
            if zoom:
                _zoom(ax, Z)
                P._decade_labels(ax, f, Z)
            else:
                ax.set_aspect("equal", adjustable="datalim")
            ax.legend(fontsize=7, loc="upper left")
        a3.loglog(f, np.abs(Z), "o", ms=3, color=P.BLUE, mec="white", mew=0.4, label="|Z| data")
        a3.loglog(ff, np.abs(zf), "-", lw=1.6, color=P.ORANGE, label="|Z| fit")
        a3b = a3.twinx()
        a3b.semilogx(f, -np.angle(Z, deg=True), "s", ms=3, color=P.AQUA, mec="white", mew=0.4,
                     label="−phase data")
        a3b.semilogx(ff, -np.angle(zf, deg=True), "--", lw=1.4, color=P.ORANGE)
        a3.set_ylabel("|Z| / Ω")
        a3b.set_ylabel("−phase / °")
        a3b.grid(False)
        a3.set_title("Bode", fontsize=9, loc="left")
        h1, l1 = a3.get_legend_handles_labels()
        h2, l2 = a3b.get_legend_handles_labels()
        a3.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left", ncol=3)
        a4.semilogx(f, 100 * rr, "o-", ms=3, lw=0.9, color=P.BLUE, label="fit Δ real")
        a4.semilogx(f, 100 * ri, "s-", ms=3, lw=0.9, color=P.ORANGE, label="fit Δ imag")
        a4.semilogx(f, 100 * np.hypot(kk.res_real, kk.res_imag), ":", lw=1.2, color=P.INK2,
                    label="|KK residual| (noise level)")
        a4.axhline(0, color=P.INK2, lw=0.7)
        lim = max(1.0, 1.15 * 100 * float(np.max(np.abs(np.r_[rr, ri]))))
        a4.set_ylim(-lim, lim)
        a4.set_xlabel("f / Hz")
        a4.set_ylabel("residual / %")
        a4.set_title("Relative residuals", fontsize=9, loc="left")
        a4.legend(fontsize=7, ncol=3, loc="upper right")
        _footer(fig, 2, label)
        pdf.savefig(fig)

        # ------------------------------------------------------------ page 3: parameters
        fig = _page()
        _header(fig, "Parameters", f"{s.name}   ·   {r.circuit.paper}")
        y = _section(fig, 0.905, "Fitted parameters")
        meaning = lib.meaning if lib else {}
        rows, flags = [], []
        for i, (n, u, v, e) in enumerate(zip(names, r.circuit.param_units, r.params, r.stderr)):
            fixed = n in r.fixed
            pct = rel[n]
            ci = "—"
            if bootstrap is not None:
                ci = f"[{_g(bootstrap['p2.5'][i], 3)}, {_g(bootstrap['p97.5'][i], 3)}]"
            el = n.split("_")[0]
            atb = n in getattr(r, "at_bound", [])
            rows.append([ec_name(n), _g(v, 5), "fixed" if fixed else ("at bound" if atb else _g(e, 3)),
                         "—" if fixed or atb else f"{pct:.2f}", ci, u, meaning.get(el, "")[:38]])
            flags.append(not fixed and (atb or not np.isfinite(pct) or pct > 50))
        h = min(0.022 * (len(rows) + 1), 0.55)
        _table(fig, [LM, y - h, RM - LM, h], rows,
               ["Parameter", "Value", "± σ", "± %", "95 % CI (bootstrap)", "Unit", "Meaning"],
               col_widths=[0.11, 0.12, 0.1, 0.07, 0.19, 0.1, 0.31], fontsize=7,
               highlight=lambda i, c: flags[i] and c in (2, 3))
        y -= h + 0.03
        if bootstrap is None:
            fig.text(LM, y + 0.012, "σ from the covariance matrix. Run 'Bootstrap errors' for "
                     "model-independent intervals.", fontsize=7, color=P.INK2)

        if pairs:
            y = _section(fig, y - 0.01, "Relaxation processes")
            rows = []
            for lab, d in pairs.items():
                Cs = d["C_eff"] * (thickness_cm / area_cm2) if geo else None
                sig = thickness_cm / (d["R"] * area_cm2) if geo else None
                rows.append([lab if lab == d["with"] else f"{lab} ‖ {d['with']}", _g(d["R"]),
                             _g(d["C_eff"], 3), _g(d["f_peak"], 3), _g(d["tau"], 3),
                             _g(sig, 3) if geo else "—",
                             assign_capacitance(Cs) if geo else assign_capacitance(d["C_eff"])])
            h = 0.024 * (len(rows) + 1)
            _table(fig, [LM, y - h, RM - LM, h], rows,
                   ["Block", "R / Ω", "C_eff / F", "f_peak / Hz", "τ / s", "σ / S cm⁻¹",
                    "Likely origin (Irvine 1990)"],
                   col_widths=[0.13, 0.1, 0.12, 0.12, 0.1, 0.12, 0.31], fontsize=7)
            y -= h + 0.015
            fig.text(LM, y, "C_eff: Brug formula for R‖CPE, τ/R for τ-based elements. Origin from "
                     "the capacitance scaled to L/A = 1 cm⁻¹" + ("" if geo else
                     " (geometry not given: raw C used)") + ".", fontsize=7, color=P.INK2)
            y -= 0.03

        # correlation heat map
        if r.corr is not None and np.isfinite(r.corr).any():
            y = _section(fig, y, "Parameter correlation")
            size = min(0.36, y - 0.08)
            ax = fig.add_axes([LM + 0.08, y - size - 0.02, size * A4[1] / A4[0] * 0.75, size])
            c = r.corr
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list(
                "div", ["#1c5cab", "#86b6ef", "#f0efec", "#f2a07a", "#c4471a"])
            im = ax.imshow(np.nan_to_num(c, nan=0.0), cmap=cmap, vmin=-1, vmax=1)
            ax.set_xticks(range(len(names)))
            ax.set_yticks(range(len(names)))
            ax.set_xticklabels(shown, rotation=60, ha="right", fontsize=6.5)
            ax.set_yticklabels(shown, fontsize=6.5)
            ax.grid(False)
            for i in range(len(names)):
                for j in range(len(names)):
                    if np.isfinite(c[i, j]) and i != j and abs(c[i, j]) > 0.9:
                        ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                                color="white" if abs(c[i, j]) > 0.95 else P.INK)
            cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            cb.ax.tick_params(labelsize=6.5)
            fig.text(RM, y - size - 0.03, "|r| > 0.9 printed. Highly correlated pairs cannot be "
                     "determined independently.", fontsize=7, color=P.INK2, ha="right")
        _footer(fig, 3, label)
        pdf.savefig(fig)

        # ------------------------------------------------------------ page 4: DRT and checks
        fig = _page()
        _header(fig, "Distribution of relaxation times and validity", s.name)
        subs = [e.label for e in r.circuit.elements[-1:] if e.kind == "CPE"]
        Zd = r.subtracted(subs) if subs else Z
        try:
            d = compute_drt(f, Zd, lam=drt_lambda, weight_Z=Z if subs else None)
        except Exception:  # noqa: BLE001
            d = None
        if d is not None:
            ax = fig.add_axes([LM + 0.03, 0.645, 0.84, 0.245])
            P.drt_plot(ax, d)
            # mark the fitted arcs
            for lab, dd in pairs.items():
                ax.axvline(dd["f_peak"], color=P.ORANGE, lw=1, ls="--")
                ax.text(dd["f_peak"], ax.get_ylim()[1] * 0.97, f" {lab}", color=P.ORANGE,
                        fontsize=7, va="top")
            ax.set_title(f"DRT (λ = {drt_lambda:.0e}"
                         + (f", {', '.join(subs)} subtracted" if subs else "")
                         + "); dashed: peak frequencies of the fitted arcs", fontsize=8.5, loc="left")
            rows = [[f"P{i}", _g(p.f, 3), _g(p.tau, 3), _g(p.R), _g(p.C_eff, 3)]
                    for i, p in enumerate(d.peaks, 1)]
            th = 0.022 * (len(rows) + 1)
            _table(fig, [LM, 0.575 - th, RM - LM, th], rows,
                   ["Peak", "f / Hz", "τ / s", "R / Ω", "C_eff / F"], fontsize=7)
            fig.text(LM, 0.56 - th, f"R∞ = {d.R_inf:.4g} Ω,  R_pol = {d.R_pol:.4g} Ω. A DRT peak "
                     "without a matching arc suggests a missing element; an arc without a peak "
                     "may be unnecessary.", fontsize=7, color=P.INK2)
        ax = fig.add_axes([LM + 0.03, 0.08, 0.84, 0.26])
        ax.semilogx(f, 100 * kk.res_real, "o-", ms=3, lw=0.9, color=P.BLUE, label="Lin-KK Δ real")
        ax.semilogx(f, 100 * kk.res_imag, "s-", ms=3, lw=0.9, color=P.ORANGE, label="Lin-KK Δ imag")
        ax.semilogx(f, 100 * zh.res_mod, "^-", ms=3, lw=0.9, color=P.AQUA, label="Z-HIT Δ|Z|")
        ax.axhline(0, color=P.INK2, lw=0.7)
        lim = max(1.0, 1.1 * 100 * float(np.max(np.abs(np.r_[kk.res_real, kk.res_imag,
                                                                 zh.res_mod]))))
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("f / Hz")
        ax.set_ylabel("residual / %")
        ax.set_title(f"Data validity: Lin-KK (M = {kk.M}, μ = {kk.mu:.2f}) and Z-HIT", fontsize=8.5,
                     loc="left")
        ax.legend(fontsize=7, ncol=3)
        _footer(fig, 4, label)
        pdf.savefig(fig)

        # ------------------------------------------------------------ page 5: history
        fig = _page()
        _header(fig, "Refinement history and notes", s.name)
        y = _section(fig, 0.905, "Refinement history")
        hist = list(history or [])[-30:]
        rows = []
        for k, h in enumerate(hist, 1):
            rows.append([str(k), h.get("time", "")[5:].replace("T", " "), h.get("action", ""),
                         h.get("circuit", ""), f"{h.get('chi2', np.nan):.3e}",
                         str(h.get("n_points", "")), ", ".join(h.get("fixed", []))[:24]])
        if not rows:
            rows = [["1", now[5:], r.method or "fit", r.circuit.paper, f"{r.chi2:.3e}",
                     str(f.size), ", ".join(r.fixed)]]
        hh = min(0.022 * (len(rows) + 1), 0.6)
        _table(fig, [LM, y - hh, RM - LM, hh], rows,
               ["#", "Time", "Action", "Circuit", "χ²", "Points", "Fixed"],
               col_widths=[0.05, 0.15, 0.13, 0.36, 0.11, 0.07, 0.13], fontsize=6.8)
        y -= hh + 0.04
        if len(hist) > 1:
            same = [h for h in hist if h.get("circuit") == r.circuit.string]
            if len(same) > 1:
                first = np.array(same[0]["params"])
                last = np.array(same[-1]["params"])
                y = _section(fig, y, "Change since the first fit with this circuit")
                rows = [[n, _g(a, 4), _g(b, 4), f"{100 * (b / a - 1):+.2f}" if a else "—"]
                        for n, a, b in zip(shown, first, last)]
                hh = 0.02 * (len(rows) + 1)
                _table(fig, [LM, y - hh, 0.6, hh], rows, ["Parameter", "First", "Current", "Δ %"],
                       fontsize=7)
                y -= hh + 0.04
        if notes:
            y = _section(fig, y, "Notes")
            for line in notes.splitlines()[:40]:
                y -= 0.016
                fig.text(LM, y, line, fontsize=7.5, family="monospace", color=P.INK)
        _footer(fig, 5, label)
        pdf.savefig(fig)

        meta = pdf.infodict()
        meta["Title"] = f"Impedance fit report: {s.name}"
        meta["Creator"] = f"OpenEIS {__version__}"
    return path


# ---------------------------------------------------------------- series

def _series_report(path, spectra, fits, thickness_cm, area_cm2, r_assign: dict,
                  exclude_T=(), notes: str = ""):
    """Summary PDF for a fitted temperature series: table, Arrhenius, parameter
    trends, and one compact page per spectrum."""
    from .series import arrhenius, results_table

    path = Path(path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    order = np.argsort([s.T_C if s.T_C is not None else np.inf for s in spectra])
    spectra = [spectra[i] for i in order]
    fits = [fits[i] for i in order]
    circ = fits[0].circuit
    df = results_table(spectra, fits, thickness_cm, area_cm2, r_assign)
    label = f"series · {now}"
    page = 1
    with PdfPages(path) as pdf:
        fig = _page()
        _header(fig, "Temperature series report",
                f"{len(spectra)} spectra   ·   {circ.paper}   ·   {now}")
        y = _section(fig, 0.905, "Arrhenius analysis")
        sub = df[df["T_C"].notna() & ~df["T_C"].isin(list(exclude_T))]
        sets, afits, rows = {}, {}, []
        for lab in r_assign:
            col = f"sigma_{lab}_Scm"
            if col not in sub:
                continue
            sets[lab] = sub[col].to_numpy()
            try:
                a = arrhenius(sub["T_C"], sub[col])
                afits[lab] = a
                rows.append([lab, f"{a['Ea_eV']:.4f}", f"{a['Ea_err_eV']:.4f}",
                             f"{a['sigma_ref']:.3e}", f"{a['A_SKcm']:.3e}", f"{a['r2']:.5f}",
                             str(a["n_points"])])
            except ValueError:
                pass
        _table(fig, [LM, y - 0.024 * (len(rows) + 1), RM - LM, 0.024 * (len(rows) + 1)], rows,
               ["Contribution", "Ea / eV", "± / eV", "σ(25 °C) / S cm⁻¹", "A / S K cm⁻¹", "R²",
                "Points"], fontsize=7.5)
        y -= 0.024 * (len(rows) + 1) + 0.02
        assign_txt = "; ".join(f"{k} = {' + '.join(v)}" for k, v in r_assign.items())
        fig.text(LM, y, f"Resistors: {assign_txt}. Geometry L = {thickness_cm * 10:.3f} mm, "
                 f"A = {area_cm2:.4f} cm²." + (f" Excluded: {', '.join(map(str, exclude_T))} °C."
                                               if exclude_T else ""), fontsize=7, color=P.INK2)
        if len(sub) >= 2 and sets:
            ax = fig.add_axes([LM + 0.05, 0.36, 0.8, 0.36])
            P.arrhenius_plot(ax, sub["T_C"].to_numpy(), sets, afits)
        ax = fig.add_axes([LM + 0.05, 0.07, 0.8, 0.22])
        ax.semilogy(df["T_C"], df["chi2"], "o-", ms=5, color=P.BLUE, mec="white")
        ax.set_xlabel("T / °C")
        ax.set_ylabel("χ² (reduced)")
        ax.set_title("Fit quality across the series", fontsize=9, loc="left")
        _footer(fig, page, label)
        pdf.savefig(fig)
        page += 1

        # parameter table (paged)
        cols = ["T_C"] + [c for c in circ.param_names]
        per = 28
        for start in range(0, len(df), per):
            fig = _page()
            _header(fig, "Fitted parameters", circ.paper)
            part = df.iloc[start:start + per]
            rows = []
            for _, rw in part.iterrows():
                cells = [_g(rw["T_C"], 4)]
                for n in circ.param_names:
                    e = rw.get(f"{n}_err%", np.nan)
                    cells.append(f"{_g(rw[n], 4)}\n±{e:.1f}%" if np.isfinite(e) and e else _g(rw[n], 4))
                rows.append(cells)
            h = min(0.035 * (len(rows) + 1), 0.86)
            _table(fig, [LM - 0.04, 0.905 - h, RM - LM + 0.08, h], rows,
                   ["T / °C"] + [ec_name(n) for n in circ.param_names], fontsize=6.2)
            _footer(fig, page, label)
            pdf.savefig(fig)
            page += 1

        # parameter trends
        fig = _page()
        _header(fig, "Parameter trends", circ.paper)
        n = circ.n_params
        ncol = 2
        nrow = int(np.ceil(n / ncol))
        hgt = 0.82 / nrow
        for i, name in enumerate(circ.param_names):
            rr_, cc = divmod(i, ncol)
            ax = fig.add_axes([LM + 0.02 + cc * 0.44, 0.9 - (rr_ + 1) * hgt + 0.035, 0.36,
                               hgt - 0.055])
            yv = df[name].to_numpy(float)
            err = yv * df[f"{name}_err%"].to_numpy(float) / 100
            ax.errorbar(df["T_C"], yv, yerr=err, fmt="o-", ms=4, color=P.BLUE, mec="white",
                        capsize=2, lw=1)
            if (yv > 0).all() and yv.max() / yv.min() > 20:
                ax.set_yscale("log")
            ax.set_title(ec_name(name), fontsize=8, loc="left")
            ax.tick_params(labelsize=6.5)
            if rr_ == nrow - 1:
                ax.set_xlabel("T / °C", fontsize=7)
        _footer(fig, page, label)
        pdf.savefig(fig)
        page += 1

        # one compact page per spectrum (two spectra per page)
        for k in range(0, len(spectra), 2):
            fig = _page()
            _header(fig, "Spectra and fits", circ.paper)
            for j, (s, r) in enumerate(zip(spectra[k:k + 2], fits[k:k + 2])):
                top = 0.88 - j * 0.43
                a1 = fig.add_axes([LM + 0.02, top - 0.33, 0.38, 0.33])
                a2 = fig.add_axes([0.57, top - 0.33, 0.35, 0.33])
                ff = np.logspace(np.log10(r.f.max()), np.log10(r.f.min()), 400)
                zf = r.circuit.impedance(r.params, ff)
                a1.plot(r.Z.real, -r.Z.imag, "o", ms=3, color=P.BLUE, mec="white", mew=0.4)
                a1.plot(zf.real, -zf.imag, "-", lw=1.6, color=P.ORANGE)
                _zoom(a1, r.Z)
                a1.set_xlabel("Z′ / Ω", fontsize=7)
                a1.set_ylabel("−Z″ / Ω", fontsize=7)
                t = f"{s.T_C:g} °C" if s.T_C is not None else ""
                a1.set_title(f"{s.name}   {t}   χ² = {r.chi2:.2e}", fontsize=8, loc="left")
                rr_, ri_ = r.residuals()
                a2.semilogx(r.f, 100 * rr_, "o-", ms=2.5, lw=0.8, color=P.BLUE)
                a2.semilogx(r.f, 100 * ri_, "s-", ms=2.5, lw=0.8, color=P.ORANGE)
                a2.axhline(0, color=P.INK2, lw=0.6)
                a2.set_xlabel("f / Hz", fontsize=7)
                a2.set_ylabel("residual / %", fontsize=7)
                for ax in (a1, a2):
                    ax.tick_params(labelsize=6.5)
            _footer(fig, page, label)
            pdf.savefig(fig)
            page += 1

        if notes:
            fig = _page()
            _header(fig, "Notes")
            yy = 0.9
            for line in notes.splitlines()[:50]:
                yy -= 0.016
                fig.text(LM, yy, line, fontsize=7.5, family="monospace")
            _footer(fig, page, label)
            pdf.savefig(fig)
        pdf.infodict()["Creator"] = f"OpenEIS {__version__}"
    return path


# ---------------------------------------------------------------- interface ASR

def asr_report(*args, **kwargs):
    """PDF report of interfacial ASR for a set of symmetric-cell spectra."""
    with P.theme("light"):
        return _asr_report(*args, **kwargs)


def _asr_report(path, df, spectra, fits, area_cm2, x_label="Measurement", arr=None,
                notes: str = ""):
    path = Path(path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    label = f"interface ASR · {now}"
    n_if = int(df["n_interfaces"].dropna().iloc[0]) if "n_interfaces" in df and \
        df["n_interfaces"].notna().any() else 2
    page = 1
    with PdfPages(path) as pdf:
        fig = _page()
        _header(fig, "Interfacial resistance report",
                f"{len(df)} spectra   ·   electrode area {area_cm2:.4g} cm²   ·   {now}")
        y = _section(fig, 0.905, "Area-specific resistance of one interface")
        fig.text(LM, y - 0.012,
                 f"ASR = R_int · A / {n_if}" + ("  (symmetric cell, two identical interfaces)"
                                               if n_if == 2 else "")
                 + ". Errors combine the fitted standard errors with their correlations.",
                 fontsize=7.5, color=P.INK2)
        rows = []
        for _, r in df.iterrows():
            if not np.isfinite(r.get("ASR_Ohmcm2", np.nan)):
                rows.append([r["spectrum"][:28], _g(r["x"]), "—", "—", "—", "—", ""])
                continue
            rows.append([r["spectrum"][:28], _g(r["x"]), _g(r["R_el_Ohm"]),
                         f"{_g(r['R_int_Ohm'])} ± {_g(r['R_int_err_Ohm'], 2)}",
                         f"{_g(r['ASR_Ohmcm2'])} ± {_g(r['ASR_err_Ohmcm2'], 2)}",
                         _g(r["C_int_F_cm2"], 3), r["interface"]])
        shown = rows[:22]
        h = 0.022 * (len(shown) + 1)
        _table(fig, [LM, y - 0.03 - h, RM - LM, h], shown,
               ["Spectrum", x_label[:18], "R_el / Ω", "R_int / Ω", "ASR / Ω cm²",
                "C_int / F cm⁻²", "Interface"],
               col_widths=[0.26, 0.1, 0.11, 0.15, 0.16, 0.12, 0.1], fontsize=6.8)
        y = y - 0.04 - h
        notes_l = sorted({str(n) for n in df.get("note", []) if isinstance(n, str)})
        bound = [f"{r['spectrum']}: {r['at_bound']}" for _, r in df.iterrows()
                 if isinstance(r.get("at_bound"), str) and r["at_bound"]]
        for t in notes_l + ([f"At a bound (not determined): {'; '.join(bound)}"] if bound else []):
            fig.text(LM, y, "• " + t, fontsize=7, color=P.INK2, wrap=True)
            y -= 0.016
        if len(rows) > len(shown):
            fig.text(LM, y, f"… {len(rows) - len(shown)} more rows in the CSV export",
                     fontsize=7, color=P.INK2)
            y -= 0.016
        top = y - 0.05
        bot = max(0.08, top - 0.45)
        ok = df[np.isfinite(df.get("ASR_Ohmcm2", np.nan)) & np.isfinite(df["x"])]
        ax = fig.add_axes([LM + 0.06, bot, 0.36, top - bot])
        if len(ok):
            ax.errorbar(ok["x"], ok["ASR_Ohmcm2"], yerr=ok["ASR_err_Ohmcm2"], fmt="o-", ms=5,
                        color=P.BLUE, mec="white", capsize=3, lw=1.2)
        ax.set_xlabel(x_label)
        ax.set_ylabel("ASR / Ω cm²")
        ax.set_title("Interfacial ASR", fontsize=9, loc="left")
        ax2 = fig.add_axes([0.58, bot, 0.34, top - bot])
        if arr is not None and len(ok) >= 2:
            T = ok["x"].to_numpy(float) + 273.15
            ax2.errorbar(1000 / T, np.log(1 / ok["ASR_Ohmcm2"]),
                         yerr=ok["ASR_err_Ohmcm2"] / ok["ASR_Ohmcm2"], fmt="o", ms=5,
                         color=P.ORANGE, mec="white", capsize=3)
            xx = np.linspace((1000 / T).min(), (1000 / T).max(), 50)
            from .series import K_B

            a0 = np.log(1 / arr["ASR_ref"]) + arr["Ea_eV"] / K_B / (arr["T_ref_C"] + 273.15)
            ax2.plot(xx, a0 - arr["Ea_eV"] / K_B * xx / 1000, "-", color=P.ORANGE, lw=1.2)
            ax2.set_xlabel("1000 / T  (K⁻¹)")
            ax2.set_ylabel("ln(1/ASR)  (ASR in Ω cm²)")
            ax2.set_title(f"Ea(interface) = {arr['Ea_eV']:.3f} ± {arr['Ea_err_eV']:.3f} eV",
                          fontsize=9, loc="left")
        elif len(ok):
            ax2.plot(ok["x"], ok["R_el_Ohm"], "s-", ms=5, color=P.AQUA, mec="white", lw=1.2,
                     label="electrolyte")
            ax2.plot(ok["x"], ok["R_int_Ohm"], "o-", ms=5, color=P.BLUE, mec="white", lw=1.2,
                     label="interface (total)")
            ax2.set_xlabel(x_label)
            ax2.set_ylabel("R / Ω")
            ax2.legend(fontsize=7, frameon=False)
            ax2.set_title("Electrolyte vs interface", fontsize=9, loc="left")
        if notes:
            fig.text(LM, bot - 0.06, notes[:300], fontsize=7, color=P.INK2, wrap=True)
        _footer(fig, page, label)
        pdf.savefig(fig)
        page += 1

        pairs = [(s, r) for s, r in zip(spectra, fits) if r is not None]
        for k in range(0, len(pairs), 4):
            fig = _page()
            _header(fig, "Spectra and fits", "interface arcs drawn in orange")
            for j, (s, r) in enumerate(pairs[k:k + 4]):
                rr, cc = divmod(j, 2)
                ax = fig.add_axes([LM + 0.02 + cc * 0.44, 0.5 - rr * 0.43, 0.37, 0.36])
                ff = np.logspace(np.log10(r.f.max()), np.log10(r.f.min()), 400)
                zf = r.circuit.impedance(r.params, ff)
                ax.plot(r.Z.real, -r.Z.imag, "o", ms=3, color=P.BLUE, mec="white", mew=0.4)
                ax.plot(zf.real, -zf.imag, "-", lw=1.4, color=P.INK2)
                row = df[df["spectrum"] == s.name]
                ifc = row["interface"].iloc[0].split("+") if len(row) and \
                    isinstance(row["interface"].iloc[0], str) and row["interface"].iloc[0] else []
                pairs_ = r.circuit.rc_pairs(r.params)
                for lab in ifc:
                    if lab in pairs_:
                        fp = pairs_[lab]["f_peak"]
                        i = int(np.argmin(np.abs(np.log(ff / fp))))
                        ax.plot(zf.real[i], -zf.imag[i], "D", ms=6, color=P.ORANGE)
                        ax.annotate(lab, (zf.real[i], -zf.imag[i]), xytext=(4, 6),
                                    textcoords="offset points", fontsize=7, color=P.ORANGE)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_xlabel("Z′ / Ω", fontsize=7)
                ax.set_ylabel("−Z″ / Ω", fontsize=7)
                ax.tick_params(labelsize=6.5)
                asr = row["ASR_Ohmcm2"].iloc[0] if len(row) else np.nan
                ax.set_title(f"{s.name[:30]}\nASR = {_g(asr)} Ω cm²", fontsize=7.5, loc="left")
            _footer(fig, page, label)
            pdf.savefig(fig)
            page += 1
    return path


# ---------------------------------------------------------------- DC polarization

def dc_report(*args, **kwargs):
    """PDF report of a DC polarization measurement."""
    with P.theme("light"):
        return _dc_report(*args, **kwargs)


def _dc_report(path, ch, res, thickness_cm=None, area_cm2=None, tail=0.1, notes=""):
    path = Path(path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    label = f"DC polarization · {now}"
    with PdfPages(path) as pdf:
        fig = _page()
        _header(fig, "DC polarization report", f"{ch.name}   ·   {now}")
        y = _section(fig, 0.905, "Results")
        rows = [list(r) for r in res.rows()]
        if thickness_cm and area_cm2:
            rows.append(["Pellet geometry", f"L = {10 * thickness_cm:.3f} mm, A = {area_cm2:.4f} cm²"])
        h = 0.021 * (len(rows) + 1)
        _table(fig, [LM, y - 0.012 - h, RM - LM, h], rows, ["Quantity", "Value"],
               col_widths=[0.5, 0.5], fontsize=7.5)
        y = y - 0.03 - h
        if res.mode == "blocking":
            meth = ("σₑ = I_ss · L / (ΔV · A) from the steady current through ion-blocking "
                    "electrodes; t_ion = 1 − σₑ/σ_total.")
        else:
            meth = ("Bruce–Vincent–Evans: t₊ = I_ss(ΔV − I₀R₀) / [I₀(ΔV − I_ss R_ss)], with R₀ "
                    "and R_ss the interfacial resistances before and after polarization.")
        fig.text(LM, y, meth, fontsize=7.5, color=P.INK2, wrap=True)
        y -= 0.02
        fig.text(LM, y, f"I_ss = mean of the last {100 * tail:.0f} % of the run. "
                 f"Data: {ch.meta.get('columns', '')}", fontsize=7, color=P.INK2)
        y -= 0.02
        for w in res.warnings:
            fig.text(LM, y, "⚠ " + w, fontsize=7.2, color=P.RED, wrap=True)
            y -= 0.018
        if notes:
            fig.text(LM, y, notes[:300], fontsize=7, color=P.INK2)
            y -= 0.018
        top = min(y - 0.03, 0.5)
        ax = fig.add_axes([LM + 0.06, 0.08 + (top - 0.08) * 0.32, RM - LM - 0.08,
                           (top - 0.08) * 0.66])
        t_h = (ch.t - ch.t[0]) / 3600
        Iabs = np.abs(ch.I)
        ax.semilogy(t_h, Iabs, "-", lw=1.2, color=P.BLUE, label="measured |I|")
        if res.decay is not None:
            ax.semilogy((res.decay["t_fit"] - ch.t[0]) / 3600, np.abs(res.decay["I_fit"]), "--",
                        lw=1.2, color=P.ORANGE,
                        label=f"{res.decay['n_exp']}-exponential fit, I∞ = {res.I_inf:.3e} A")
        ax.axhline(res.I_ss, color=P.GREEN, lw=1, label=f"I_ss = {res.I_ss:.3e} A")
        t0 = t_h[-1] - tail * (t_h[-1] - t_h[0])
        ax.axvspan(t0, t_h[-1], color=P.GREEN, alpha=0.08, lw=0)
        ax.set_ylabel("|I| / A")
        ax.legend(fontsize=7, frameon=False)
        ax.set_title("Current transient", fontsize=9, loc="left")
        ax.tick_params(labelbottom=False)
        axv = fig.add_axes([LM + 0.06, 0.08, RM - LM - 0.08, (top - 0.08) * 0.26], sharex=ax)
        if ch.V is not None:
            axv.plot(t_h, ch.V, "-", lw=1, color=P.VIOLET)
            axv.set_ylabel("V / V")
        else:
            axv.axhline(res.V_applied, color=P.VIOLET, lw=1)
            axv.set_ylabel("ΔV (given)")
        axv.set_xlabel("t / h")
        _footer(fig, 1, label)
        pdf.savefig(fig)
    return path


# ---------------------------------------------------------------- Lin-KK validity

def validity_report(*args, **kwargs):
    """One-page PDF of a Lin-KK / Z-HIT result (openeis.validity.ValidityResult)."""
    with P.theme("light"):
        return _validity_report(*args, **kwargs)


def _validity_report(path, res, notes: str = ""):
    path = Path(path)
    k, z = res.kk, res.zh
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with PdfPages(path) as pdf:
        fig = _page()
        _header(fig, "Data validity: Lin-KK and Z-HIT",
                f"{res.name}   ·   {now}")
        y = _section(fig, 0.905, "Spectrum and settings")
        rows = [["Spectrum", res.name],
                ["Source file", (res.source_file or "—")[-70:]],
                ["Temperature", "—" if res.T_C is None else f"{res.T_C:g} °C"],
                ["Active points", f"{res.n_active} of {res.n_total} (mask id {res.key[1][:12]})"],
                ["Frequency range", f"{res.f.min():.4g} – {res.f.max():.4g} Hz"],
                ["μ threshold", f"{res.settings['mu']:.2f}"],
                ["Series capacitor", f"{res.settings['add_capacitance']} → "
                 f"{'used' if k.capacitor else 'not used'}"]]
        h = 0.021 * (len(rows) + 1)
        _table(fig, [LM, y - 0.012 - h, RM - LM, h], rows, ["Item", "Value"],
               col_widths=[0.28, 0.72], fontsize=7.5)
        y = y - 0.03 - h
        y = _section(fig, y, "Result")
        rows = [["Verdict", res.verdict],
                ["Lin-KK mean |residual|", f"{k.mean_residual_pct:.3f} %"],
                ["Lin-KK max |residual|", f"{k.max_residual_pct:.3f} %"],
                ["RC elements M / final μ", f"{k.M} / {k.mu:.3f}"],
                ["pseudo-χ²", f"{k.pseudo_chi2:.3e}"],
                ["Z-HIT mean |Δ|Z||", f"{z.mean_residual_pct:.3f} %"],
                ["Z-HIT max |Δ|Z||", f"{z.max_residual_pct:.3f} %"]]
        h = 0.021 * (len(rows) + 1)
        _table(fig, [LM, y - 0.012 - h, RM - LM, h], rows, ["Quantity", "Value"],
               col_widths=[0.4, 0.6], fontsize=7.5,
               highlight=lambda r, c: r == 0 and c == 1 and k.mean_residual_pct >= 1)
        y = y - 0.03 - h
        fig.text(LM, y, "Lin-KK: Schönleber, Klotz & Ivers-Tiffée, Electrochim. Acta 131 (2014) 20. "
                 "Residuals below ~1 % and without trend: causal, linear, stable data. "
                 "Z-HIT: Ehm et al. (2000).", fontsize=6.8, color=P.INK2, wrap=True)
        if notes:
            fig.text(LM, y - 0.015, notes[:200], fontsize=6.8, color=P.INK2)
        top = y - 0.04
        a1 = fig.add_axes([LM + 0.05, top - 0.25, 0.36, 0.23])
        a2 = fig.add_axes([0.56, top - 0.25, 0.36, 0.23])
        a3 = fig.add_axes([LM + 0.05, 0.07, RM - LM - 0.05, top - 0.36])
        a1.plot(res.Z.real, -res.Z.imag, "o", ms=3, color=P.BLUE, mec="white", mew=.4,
                label="data")
        a1.plot(k.Z_fit.real, -k.Z_fit.imag, "-", lw=1.5, color=P.ORANGE, label="Lin-KK")
        _zoom(a1, res.Z)
        a1.set_xlabel("Z′ / Ω", fontsize=8)
        a1.set_ylabel("−Z″ / Ω", fontsize=8)
        a1.legend(fontsize=7)
        a2.loglog(res.f, np.abs(res.Z), "o", ms=3, color=P.BLUE, mec="white", mew=.4,
                  label="|Z| measured")
        a2.loglog(res.f, z.mod_rec, "-", lw=1.5, color=P.AQUA, label="|Z| Z-HIT")
        b2 = a2.twinx()
        b2.semilogx(res.f, -np.angle(res.Z, deg=True), "s", ms=2.5, color=P.ORANGE)
        b2.set_ylabel("−phase / °", fontsize=8)
        a2.set_xlabel("f / Hz", fontsize=8)
        a2.set_ylabel("|Z| / Ω", fontsize=8)
        a2.legend(fontsize=7, loc="lower left")
        a3.semilogx(res.f, 100 * k.res_real, "o-", ms=3, lw=.9, color=P.BLUE, label="KK Δ real")
        a3.semilogx(res.f, 100 * k.res_imag, "s-", ms=3, lw=.9, color=P.ORANGE, label="KK Δ imag")
        a3.semilogx(res.f, 100 * z.res_mod, "^-", ms=3, lw=.9, color=P.AQUA, label="Z-HIT Δ|Z|")
        a3.axhline(0, color=P.INK2, lw=0.8)
        lim = max(1.0, 1.2 * 100 * float(np.max(np.abs(np.r_[k.res_real, k.res_imag]))))
        a3.set_ylim(-lim, lim)
        a3.set_xlabel("f / Hz", fontsize=8)
        a3.set_ylabel("residual / %", fontsize=8)
        a3.legend(fontsize=7, ncol=3)
        for a in (a1, a2, b2, a3):
            a.tick_params(labelsize=7)
        _footer(fig, 1, f"Lin-KK · {res.name}")
        pdf.savefig(fig)
    return path
