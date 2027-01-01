"""Matplotlib figures for spectra, fits, KK residuals, DRT and Arrhenius plots."""
from __future__ import annotations

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Two validated themes (categorical slots in fixed order; dark values checked
# against the dark surface for lightness, chroma, colour-blind separation and
# contrast). set_theme() swaps the module colours and matplotlib's rcParams.
THEMES = {
    "light": {
        "BLUE": "#2a78d6", "ORANGE": "#eb6834", "AQUA": "#1baf7a", "YELLOW": "#eda100",
        "MAGENTA": "#e87ba4", "GREEN": "#008300", "VIOLET": "#6250d6", "RED": "#e34948",
        "INK": "#0b0b0b", "INK2": "#52514e", "GRID": "#e4e3df", "SURFACE": "#fcfcfb",
        "MASKED": "#9b9a95", "SEQ": ["#86b6ef", "#2a78d6", "#104281", "#0d366b"],
    },
    "dark": {
        "BLUE": "#3987e5", "ORANGE": "#d95926", "AQUA": "#199e70", "YELLOW": "#c98500",
        "MAGENTA": "#d55181", "GREEN": "#008300", "VIOLET": "#9085e9", "RED": "#e66767",
        "INK": "#f0efec", "INK2": "#c3c2b7", "GRID": "#383835", "SURFACE": "#1a1a19",
        "MASKED": "#7c7b75", "SEQ": ["#184f95", "#2a78d6", "#6da7ec", "#cde2fb"],
    },
}
THEME = "light"
BLUE = ORANGE = AQUA = YELLOW = MAGENTA = GREEN = VIOLET = RED = INK = INK2 = GRID = None
SURFACE = MASKED = None
SEQ = None

STYLE = {
    "font.size": 10,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    # LaTeX look: STIX text (ships with matplotlib, correct glyphs on every PC;
    # TeX-encoded system fonts such as CMU broke the minus sign on Windows);
    # maths always in Computer Modern via mathtext
    "font.family": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
}
import logging as _logging
_logging.getLogger("matplotlib.font_manager").setLevel(_logging.ERROR)
plt.rcParams.update(STYLE)


# user graph template (Plotting > Graph style); colours override both themes
GRAPH_DEFAULT = {"font_size": 10, "marker_size": 4.5, "line_width": 1.8, "grid": True,
                 "data_color": "", "fit_color": "", "ticks_in": True, "font": ""}
GRAPH = dict(GRAPH_DEFAULT)


def apply_graph_style(style: dict | None = None):
    """Apply a graph template: fonts, marker and line sizes, grid, colours."""
    GRAPH.clear()
    GRAPH.update(GRAPH_DEFAULT)
    if style:
        GRAPH.update({k: v for k, v in style.items() if k in GRAPH_DEFAULT})
    rc = {"font.size": GRAPH["font_size"], "axes.grid": bool(GRAPH["grid"]),
          "lines.linewidth": GRAPH["line_width"], "lines.markersize": GRAPH["marker_size"],
          "xtick.direction": "in" if GRAPH["ticks_in"] else "out",
          "ytick.direction": "in" if GRAPH["ticks_in"] else "out"}
    if GRAPH["font"]:
        rc["font.family"] = [GRAPH["font"], "sans-serif"]
    else:
        rc["font.family"] = ["STIXGeneral", "DejaVu Serif"]
    plt.rcParams.update(rc)
    set_theme(THEME)


def set_theme(name: str = "light"):
    """Switch plot colours to 'light' or 'dark'. Figures drawn afterwards use them."""
    global THEME, SEQ
    t = dict(THEMES[name])
    if GRAPH.get("data_color"):
        t["BLUE"] = GRAPH["data_color"]
    if GRAPH.get("fit_color"):
        t["ORANGE"] = GRAPH["fit_color"]
    g = globals()
    for k, v in t.items():
        if k != "SEQ":
            g[k] = v
    SEQ = LinearSegmentedColormap.from_list(f"seq_{name}", t["SEQ"])
    THEME = name
    plt.rcParams.update({
        "figure.facecolor": t["SURFACE"], "axes.facecolor": t["SURFACE"],
        "savefig.facecolor": t["SURFACE"], "text.color": t["INK"],
        "axes.labelcolor": t["INK"], "axes.edgecolor": t["INK2"], "axes.titlecolor": t["INK"],
        "xtick.color": t["INK2"], "ytick.color": t["INK2"], "grid.color": t["GRID"],
        "legend.labelcolor": t["INK"],
    })
    try:
        from . import schematic

        schematic.INK, schematic.MUTED, schematic.ACCENT = t["INK"], t["INK2"], t["BLUE"]
        schematic.FILL = t["SURFACE"]
        schematic.BOX = "#cde2fb" if name == "light" else "#184f95"
    except ImportError:
        pass


class theme:
    """Context manager: draw with a given theme, then restore the previous one.
    Reports use theme("light") so PDFs always print on white."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.prev = THEME
        set_theme(self.name)
        return self

    def __exit__(self, *exc):
        set_theme(self.prev)
        return False


set_theme("light")


def _decade_labels(ax, f, Z, ox=1.0):
    """Mark the first point of every frequency decade on a Nyquist plot."""
    dec = np.floor(np.log10(f))
    shown = set()
    for fi, zi, d in zip(f, Z, dec):
        if d in shown:
            continue
        shown.add(d)
        ax.plot(zi.real * ox, -zi.imag * ox, marker="o", ms=4, mfc="none", mec=INK2, mew=0.8)
        ax.annotate(f"$10^{{{int(d)}}}$", (zi.real * ox, -zi.imag * ox), xytext=(4, 4),
                    textcoords="offset points", fontsize=7, color=INK2)


def spur_onset(Z):
    """Index where a low-frequency electrode spur starts (phase minimum after
    the arcs), or None when the spectrum has no spur."""
    ph = -np.angle(Z, deg=True)
    if ph.size < 8 or ph[-1] < 50:
        return None
    half = ph.size // 3
    i = half + int(np.argmin(ph[half:]))
    return i if i < ph.size - 2 else None


def nyquist(ax, f, Z, fit_Z=None, label="data", fit_label="fit", color=BLUE,
            decades=True, area_cm2=None, zoom=False):
    """-Z'' vs Z' with equal axes. If area_cm2 is given, plots area-specific values.

    zoom=True frames the arcs and lets a blocking-electrode spur run off the top.
    """
    s = area_cm2 if area_cm2 else 1.0
    unit = "Ω cm²" if area_cm2 else "Ω"
    ax.plot(Z.real * s, -Z.imag * s, "o", ms=4, mfc=color, mec=SURFACE, mew=0.5,
            label=label, color=color)
    if fit_Z is not None:
        ax.plot(fit_Z.real * s, -fit_Z.imag * s, "-", lw=2, color=ORANGE, label=fit_label)
    if decades:
        _decade_labels(ax, f, Z, s)
    ax.set_xlabel(f"Z′ / {unit}")
    ax.set_ylabel(f"−Z″ / {unit}")
    i = spur_onset(Z) if zoom else None
    if i is not None:
        xmax = 1.25 * Z.real[i] * s
        xmin = min(0.0, Z.real.min() * s)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(min(0.0, (-Z.imag).min() * s), xmax - xmin)
        ax.set_aspect("equal", adjustable="box")
        ax.text(0.98, 0.02, "zoomed to arcs", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7, color=INK2)
    else:
        ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper left")
    return ax


def bode(ax_mod, ax_ph, f, Z, fit_Z=None, color=BLUE):
    ax_mod.loglog(f, np.abs(Z), "o", ms=4, mfc=color, mec=SURFACE, mew=0.5, color=color,
                  label="data")
    ax_ph.semilogx(f, -np.angle(Z, deg=True), "o", ms=4, mfc=color, mec=SURFACE, mew=0.5,
                   color=color)
    if fit_Z is not None:
        ax_mod.loglog(f, np.abs(fit_Z), "-", lw=2, color=ORANGE, label="fit")
        ax_ph.semilogx(f, -np.angle(fit_Z, deg=True), "-", lw=2, color=ORANGE)
    ax_mod.set_ylabel("|Z| / Ω")
    ax_ph.set_ylabel("−phase / °")
    ax_ph.set_xlabel("f / Hz")
    ax_mod.legend(loc="upper right")


def residual_plot(ax, f, res_real, res_imag, title=None):
    ax.semilogx(f, 100 * res_real, "o-", ms=4, lw=1, color=BLUE, label="Δ real")
    ax.semilogx(f, 100 * res_imag, "s-", ms=4, lw=1, color=ORANGE, label="Δ imag")
    ax.axhline(0, color=INK2, lw=0.8)
    lim = max(1.0, 1.2 * 100 * max(np.max(np.abs(res_real)), np.max(np.abs(res_imag))))
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("f / Hz")
    ax.set_ylabel("residual / %")
    ax.legend(loc="upper right", ncol=2)
    if title:
        ax.set_title(title, fontsize=10, loc="left", color=INK)


def drt_plot(ax, drt, x="f", label=None, color=BLUE, annotate=True):
    """gamma vs frequency (x='f') or time constant (x='tau'), log axis."""
    xv = 1 / (2 * np.pi * drt.tau) if x == "f" else drt.tau
    ax.semilogx(xv, drt.gamma, "-", lw=2, color=color, label=label)
    ax.fill_between(xv, drt.gamma, color=color, alpha=0.12, lw=0)
    if annotate:
        for i, p in enumerate(drt.peaks, 1):
            px = p.f if x == "f" else p.tau
            ax.annotate(f"P{i}\n{p.R:.3g} Ω\n{p.C_eff:.1e} F", (px, p.gamma_max),
                        xytext=(0, 6), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7, color=INK)
    ax.set_xlabel("f / Hz" if x == "f" else "τ / s")
    ax.set_ylabel("γ / Ω")
    if x == "f":
        ax.invert_xaxis()
    ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 1.25 * np.max(drt.gamma)))


def arrhenius_plot(ax, T_C, sigma_sets: dict, fits: dict | None = None):
    """log10(sigma T) vs 1000/T for one or more conductivity sets."""
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
    T = np.asarray(T_C, float) + 273.15
    x = 1000.0 / T
    for (name, sig), c in zip(sigma_sets.items(), colors):
        sig = np.asarray(sig, float)
        ax.plot(x, np.log10(sig * T), "o", ms=6, color=c, mec=SURFACE, mew=0.5, label=name)
        if fits and name in fits:
            ft = fits[name]
            xx = np.linspace(x.min(), x.max(), 50)
            yy = np.log10(ft["A_SKcm"]) - ft["Ea_eV"] / (8.617333262e-5 * np.log(10)) * xx / 1000
            ax.plot(xx, yy, "-", lw=2, color=c)
            j = int((0.15 + 0.3 * (list(sigma_sets).index(name) % 3)) * (len(xx) - 1))
            ax.annotate(f"{ft['Ea_eV']:.3f} eV", (xx[j], yy[j]), xytext=(4, 6),
                        textcoords="offset points", fontsize=8, color=INK,
                        fontweight="bold")
    ax.set_xlabel("1000 / T  (K⁻¹)")
    ax.set_ylabel("log₁₀(σT / S K cm⁻¹)")
    top = ax.secondary_xaxis("top", functions=(lambda v: 1000 / np.maximum(v, 1e-9) - 273.15,
                                               lambda v: 1000 / (v + 273.15)))
    top.set_xlabel("T / °C", color=INK2)
    ax.legend(loc="upper right")


def series_overlay(ax, spectra, fits=None):
    """Nyquist overlay coloured by temperature on a sequential ramp."""
    Ts = [s.T_C for s in spectra]
    known = [t for t in Ts if t is not None]
    tmin, tmax = (min(known), max(known)) if known else (0, 1)
    for k, s in enumerate(spectra):
        t = s.T_C
        frac = (t - tmin) / (tmax - tmin) if (t is not None and tmax > tmin) else k / max(len(spectra) - 1, 1)
        c = SEQ(frac)
        lab = f"{t:g} °C" if t is not None else s.name
        ax.plot(s.Z.real, -s.Z.imag, "o", ms=3, color=c, label=lab)
        if fits and fits[k] is not None:
            zf = fits[k].model()
            ax.plot(zf.real, -zf.imag, "-", lw=1.2, color=c)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Z′ / Ω")
    ax.set_ylabel("−Z″ / Ω")
    ax.legend(fontsize=7, ncol=2, loc="upper left")


def fit_report_figure(spectrum, fit_result=None, kk_result=None, drt_result=None, zoom=True):
    """Four-panel summary: Nyquist, Bode, residuals, DRT."""
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 0.65, 0.65], hspace=0.45, wspace=0.28)
    ax_n = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 0])
    ax_p = fig.add_subplot(gs[2, 0], sharex=ax_m)
    ax_r = fig.add_subplot(gs[1:, 1])
    fz = fit_result.model() if fit_result is not None else None
    nyquist(ax_n, spectrum.f, spectrum.Z, fz, zoom=zoom)
    ax_n.set_title(spectrum.name, fontsize=10, loc="left")
    bode(ax_m, ax_p, spectrum.f, spectrum.Z, fz)
    if drt_result is not None:
        drt_plot(ax_d, drt_result)
        ax_d.set_title(f"DRT (λ = {drt_result.lam:.0e})", fontsize=10, loc="left")
    else:
        ax_d.axis("off")
    if fit_result is not None:
        rr, ri = fit_result.residuals()
        residual_plot(ax_r, spectrum.f, rr, ri, f"Fit residuals (χ² = {fit_result.chi2:.2e})")
    elif kk_result is not None:
        residual_plot(ax_r, spectrum.f, kk_result.res_real, kk_result.res_imag,
                      f"Lin-KK residuals (M = {kk_result.M})")
    else:
        ax_r.axis("off")
    return fig
