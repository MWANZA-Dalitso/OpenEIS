"""HTML summary of a project's fit results (one self-contained file).

Figures are embedded as PNG (base64), so the file can be e-mailed or opened
on any computer without the data.
"""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from . import __version__
from . import plotting as P

CSS = """
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f5f5f3;color:#1b1b1a}
header{background:#1f3b63;color:#fff;padding:18px 32px}
header h1{margin:0;font-size:22px} header p{margin:4px 0 0;opacity:.8;font-size:13px}
main{max-width:1100px;margin:0 auto;padding:16px 24px 40px}
section{background:#fff;border:1px solid #e1e0dc;border-radius:6px;margin:18px 0;padding:14px 18px}
h2{font-size:17px;margin:4px 0 10px} h3{font-size:14px;margin:14px 0 6px;color:#3d3d3a}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0}
th,td{border:1px solid #e4e3df;padding:3px 8px;text-align:right}
th{background:#f0efec;text-align:left} td.l{text-align:left}
.bad{color:#c62d2d;font-weight:600} .muted{color:#6b6a66;font-size:12px}
img{max-width:100%} nav a{margin-right:10px;font-size:13px}
"""


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _g(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if v == 0:
        return "0"
    return f"{v:.{d}g}" if 1e-3 <= abs(v) < 1e5 else f"{v:.{d - 1}e}"


def _fit_figure(s, r):
    fig = Figure(figsize=(10, 3.4), layout="constrained")
    a, b, c = fig.subplots(1, 3)
    ff = np.logspace(np.log10(r.f.max()), np.log10(r.f.min()), 300)
    zf = r.circuit.impedance(r.params, ff)
    a.plot(s.Z.real[s.mask], -s.Z.imag[s.mask], "o", ms=3.5, color=P.BLUE, mec="white", mew=.4)
    if (~s.mask).any():
        a.plot(s.Z.real[~s.mask], -s.Z.imag[~s.mask], "x", ms=4, color=P.MASKED)
    a.plot(zf.real, -zf.imag, "-", color=P.ORANGE, lw=1.6)
    a.set_aspect("equal", adjustable="datalim")
    a.set_xlabel("Z′ / Ω")
    a.set_ylabel("−Z″ / Ω")
    b.loglog(s.f, np.abs(s.Z), "o", ms=3, color=P.BLUE, mec="white", mew=.4)
    b.loglog(ff, np.abs(zf), "-", color=P.ORANGE)
    b2 = b.twinx()
    b2.semilogx(s.f, -np.angle(s.Z, deg=True), "s", ms=2.5, color=P.AQUA)
    b2.semilogx(ff, -np.angle(zf, deg=True), "-", color=P.AQUA, lw=1)
    b.set_xlabel("f / Hz")
    b.set_ylabel("|Z| / Ω")
    b2.set_ylabel("−phase / °")
    rr, ri = r.residuals()
    P.residual_plot(c, r.f, rr, ri, f"χ² = {r.chi2:.2e}")
    return fig


def project_report(path, project, title="OpenEIS fit results", notes: str = "") -> Path:
    """Write an HTML summary of every fitted spectrum in `project`."""
    from .analysis import information_criteria
    from .library import find

    path = Path(path)
    pr = project
    fitted = [s for s in pr.spectra if s.name in pr.fits]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
           f"<style>{CSS}</style></head><body><header><h1>{html.escape(title)}</h1>"
           f"<p>{len(fitted)} fitted of {len(pr.spectra)} spectra · L = "
           f"{pr.thickness_cm * 10:.3f} mm, A = {pr.area_cm2:.4f} cm² · {now} · "
           f"OpenEIS {__version__}</p></header><main>"]
    if notes:
        out.append(f"<section><p>{html.escape(notes)}</p></section>")
    # overview
    out.append("<section><h2>Overview</h2><table><tr><th>Spectrum</th><th>T / °C</th>"
               "<th>Circuit</th><th>χ²</th><th>Points</th><th>Resistances / Ω</th>"
               "<th>σ (ΣR) / S cm⁻¹</th></tr>")
    for k, s in enumerate(fitted):
        r = pr.fits[s.name]
        Rs = {n: r.circuit.resistance_of(n, r.params) for n in r.circuit.resistors()}
        tot = sum(Rs.values())
        sig = pr.thickness_cm / (tot * pr.area_cm2) if tot > 0 else np.nan
        out.append(f"<tr><td class='l'><a href='#s{k}'>{html.escape(s.name)}</a></td>"
                   f"<td>{_g(s.T_C)}</td><td class='l'>{html.escape(r.circuit.string)}</td>"
                   f"<td>{r.chi2:.2e}</td><td>{s.n_active}/{s.f.size}</td><td class='l'>"
                   + ", ".join(f"{n} {_g(v)}" for n, v in Rs.items())
                   + f"</td><td>{_g(sig, 3)}</td></tr>")
    out.append("</table></section>")
    with P.theme("light"):
        for k, s in enumerate(fitted):
            r = pr.fits[s.name]
            ic = information_criteria(r)
            lib = find(r.circuit.string)
            out.append(f"<section id='s{k}'><h2>{html.escape(s.name)}</h2><p class='muted'>"
                       f"T = {_g(s.T_C)} °C · {html.escape(r.circuit.string)}"
                       + (f" ({html.escape(lib.name)})" if lib else "")
                       + f" · χ² = {r.chi2:.3e} · AIC {ic['AIC']:.1f} · BIC {ic['BIC']:.1f} · "
                       f"{html.escape(r.method or '')}</p>")
            fig = _fit_figure(s, r)
            out.append(f"<img src='{_png(fig)}' alt='fit'>")
            out.append("<h3>Parameters</h3><table><tr><th>Parameter</th><th>Value</th>"
                       "<th>Error %</th><th>Unit</th></tr>")
            rel = r.rel_err
            for n, u, v in zip(r.circuit.param_names, r.circuit.param_units, r.params):
                if n in r.fixed:
                    e, cls = "fixed", ""
                elif n in r.at_bound:
                    e, cls = "at bound", "bad"
                else:
                    e = "–" if not np.isfinite(rel[n]) else f"{rel[n]:.1f}"
                    cls = "bad" if np.isfinite(rel[n]) and rel[n] > 50 else ""
                out.append(f"<tr><td class='l'>{n}</td><td>{_g(float(v), 5)}</td>"
                           f"<td class='{cls}'>{e}</td><td class='l'>{html.escape(u)}</td></tr>")
            out.append("</table>")
            pairs = r.circuit.rc_pairs(r.params)
            if pairs:
                out.append("<h3>Relaxations</h3><table><tr><th>Block</th><th>R / Ω</th>"
                           "<th>C_eff / F</th><th>f_peak / Hz</th><th>σ / S cm⁻¹</th></tr>")
                for lab, d in pairs.items():
                    sig = pr.thickness_cm / (d["R"] * pr.area_cm2)
                    out.append(f"<tr><td class='l'>{lab}</td><td>{_g(d['R'])}</td>"
                               f"<td>{_g(d['C_eff'], 3)}</td><td>{_g(d['f_peak'], 3)}</td>"
                               f"<td>{_g(sig, 3)}</td></tr>")
                out.append("</table>")
            out.append("</section>")
    out.append("</main></body></html>")
    path.write_text("\n".join(out), encoding="utf-8")
    return path
