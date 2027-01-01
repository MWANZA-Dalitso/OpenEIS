"""OpenEIS graphical interface (Streamlit).

Start with:  python -m openeis      or   streamlit run openeis/app.py
"""
from __future__ import annotations

import io
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import streamlit as st

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openeis import (PRESETS, Circuit, CircuitError, arrhenius, compute_drt, conductivity,  # noqa: E402
                     fit, fit_series, lin_kk, read_file, results_table)
from openeis import plotting as P  # noqa: E402
from openeis.readers import Spectrum  # noqa: E402

st.set_page_config(page_title="OpenEIS", layout="wide")
ss = st.session_state
ss.setdefault("spectra", [])
ss.setdefault("file_key", None)
ss.setdefault("fits", {})
ss.setdefault("series", None)
ss.setdefault("circuit", PRESETS["Pellet, blocking electrodes (bulk + GB + electrode)"])


# ---------------------------------------------------------------- helpers

def fig_bytes(fig, fmt="png"):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt)
    return buf.getvalue()


def load_uploads(files):
    spectra, errors = [], []
    for up in files:
        suffix = Path(up.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(up.getvalue())
            path = tmp.name
        try:
            spectra += read_file(path, name=up.name)
        except Exception as exc:  # show the reason, keep the other files
            errors.append(f"{up.name}: {exc}")
        finally:
            Path(path).unlink(missing_ok=True)
    return spectra, errors


def working(spec: Spectrum) -> Spectrum:
    """Spectrum after the global frequency trim from the sidebar."""
    return spec.trimmed(ss.get("fmin") or None, ss.get("fmax") or None, ss.get("drop_ind", False))


def spectrum_picker(key):
    names = [s.name for s in ss.spectra]
    name = st.selectbox("Spectrum", names, key=key)
    return next(s for s in ss.spectra if s.name == name)


def parse_circuit(text):
    try:
        return Circuit(text), None
    except CircuitError as exc:
        return None, str(exc)


SCI = st.column_config.NumberColumn(format="%.3e")


def sci_cols(df, skip=("peak", "points", "R²", "T_C", "T (°C)")):
    """Number formats: errors in %.1f, energies in %.3f, everything else scientific."""
    cfg = {}
    for c in df.columns:
        if df[c].dtype.kind != "f" or c in skip:
            continue
        if "err%" in c or c.endswith("%"):
            cfg[c] = st.column_config.NumberColumn(format="%.1f")
        elif "(eV)" in c:
            cfg[c] = st.column_config.NumberColumn(format="%.3f")
        else:
            cfg[c] = SCI
    return cfg


def show_table(df, **kw):
    st.dataframe(df, column_config=sci_cols(df), hide_index=True, **kw)


def param_frame(circ: Circuit, fr=None):
    vals = fr.params if fr is not None else [np.nan] * circ.n_params
    errs = list(fr.rel_err.values()) if fr is not None else [np.nan] * circ.n_params
    fixed = fr.fixed if fr is not None else {}
    return pd.DataFrame({
        "parameter": circ.param_names,
        "value": vals,
        "unit": circ.param_units,
        "error %": errs,
        "fixed": [n in fixed for n in circ.param_names],
    })


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("OpenEIS")
    st.caption("Impedance analysis for solid electrolytes")
    files = st.file_uploader(
        "Data files", accept_multiple_files=True,
        type=["mpt", "mpr", "dta", "z", "csv", "txt", "dat"],
        help="Biologic .mpt/.mpr, Gamry .DTA, ZView .z, or text columns f, Z', Z''. "
             "Temperatures are read from names like NZSP_25C or run_m20C.")
    if st.button("Load demo data", help="Synthetic NASICON pellet, -60 to -10 °C, "
                                          "known parameters (see openeis/demo.py)."):
        from openeis.demo import demo_series
        ss.spectra, ss.file_key, ss.fits, ss.series = demo_series(), "demo", {}, None
    key = tuple((f.name, f.size) for f in files) if files else None
    if key is None and ss.file_key == "demo":
        key = "demo"
    if key != ss.file_key:
        ss.spectra, errs = load_uploads(files) if files else ([], [])
        ss.file_key, ss.fits, ss.series = key, {}, None
        for e in errs:
            st.error(e)

    st.subheader("Pellet geometry")
    c1, c2 = st.columns(2)
    ss.thick_mm = c1.number_input("Thickness (mm)", 0.001, 100.0, 1.0, 0.01, format="%.3f")
    ss.diam_mm = c2.number_input("Diameter (mm)", 0.01, 100.0, 10.0, 0.1, format="%.2f")
    area_cm2 = np.pi * (ss.diam_mm / 20) ** 2
    thick_cm = ss.thick_mm / 10
    st.caption(f"Area {area_cm2:.4f} cm²   L/A {thick_cm / area_cm2:.4f} cm⁻¹")

    st.subheader("Data range")
    c1, c2 = st.columns(2)
    ss.fmin = c1.number_input("f min (Hz)", 0.0, value=0.0, format="%g")
    ss.fmax = c2.number_input("f max (Hz)", 0.0, value=0.0, format="%g",
                              help="0 means no limit")
    ss.drop_ind = st.checkbox("Drop inductive points (Z'' > 0)")
    ss.weighting = st.radio("Fit weighting", ["modulus", "unit"], horizontal=True,
                            help="Modulus (1/|Z|) suits spectra spanning decades of |Z|.")

if not ss.spectra:
    st.header("OpenEIS")
    st.write("Upload one or more impedance files in the sidebar to begin.")
    st.stop()

tab_data, tab_fit, tab_kk, tab_drt, tab_series = st.tabs(
    ["Spectra", "Circuit fit", "Kramers–Kronig", "DRT", "Series & Arrhenius"])

# ---------------------------------------------------------------- spectra tab
with tab_data:
    st.subheader("Loaded spectra")
    table = pd.DataFrame({
        "spectrum": [s.name for s in ss.spectra],
        "T (°C)": [s.T_C for s in ss.spectra],
        "points": [s.f.size for s in ss.spectra],
        "f max (Hz)": [s.f.max() for s in ss.spectra],
        "f min (Hz)": [s.f.min() for s in ss.spectra],
    })
    edited = st.data_editor(table, disabled=["spectrum", "points", "f max (Hz)", "f min (Hz)"],
                            hide_index=True, width="stretch", key="t_editor")
    for s, t in zip(ss.spectra, edited["T (°C)"]):
        s.T_C = None if pd.isna(t) else float(t)
    st.caption("Edit temperatures here if they were not found in the file names.")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    P.series_overlay(ax, [working(s) for s in ss.spectra])
    st.pyplot(fig)
    with st.expander("Column detection per file"):
        for s in ss.spectra:
            st.text(f"{s.name}: {s.meta.get('columns', '')}")

# ---------------------------------------------------------------- fit tab
with tab_fit:
    left, right = st.columns([1, 1.6])
    with left:
        spec = working(spectrum_picker("fit_spec"))
        preset = st.selectbox("Circuit preset", ["(custom)"] + list(PRESETS))
        if preset != "(custom)" and st.session_state.get("last_preset") != preset:
            ss.circuit = PRESETS[preset]
        ss.last_preset = preset
        ss.circuit = st.text_input("Circuit", ss.circuit,
                                   help="Series '-', parallel p(A,B). Elements R C L CPE W Ws Wo G.")
        circ, err = parse_circuit(ss.circuit)
        if err:
            st.error(err)
            st.stop()
        prev = ss.fits.get(spec.name)
        if prev is not None and prev.circuit.string != circ.string:
            prev = None

        c1, c2 = st.columns(2)
        do_auto = c1.button("Auto-fit", type="primary", width="stretch")
        do_refine = c2.button("Refine from table", width="stretch",
                              disabled=prev is None)
        st.caption("Auto-fit needs no starting values. Edit values or tick 'fixed', "
                   "then refine.")
        ptab = st.data_editor(param_frame(circ, prev), hide_index=True,
                              disabled=["parameter", "unit", "error %"],
                              column_config={"value": st.column_config.NumberColumn(format="%.4e"),
                                             "error %": st.column_config.NumberColumn(format="%.1f")},
                              key=f"ptab_{spec.name}_{circ.string}")

        if do_auto or do_refine:
            fixed = {r.parameter: float(r.value) for r in ptab.itertuples() if r.fixed}
            with st.spinner("Fitting"):
                try:
                    if do_auto:
                        fr = fit(circ, spec.f, spec.Z, weighting=ss.weighting, fixed=fixed)
                    else:
                        fr = fit(circ, spec.f, spec.Z, p0=ptab["value"].to_numpy(float),
                                 weighting=ss.weighting, fixed=fixed)
                    ss.fits[spec.name] = fr
                    st.rerun()
                except Exception as exc:
                    st.error(f"Fit failed: {exc}")

        if prev is not None:
            st.metric("χ² (weighted, reduced)", f"{prev.chi2:.3e}")
            pairs = prev.circuit.rc_pairs(prev.params)
            if pairs:
                show_table(pd.DataFrame([
                    {"block": r if r == d["with"] else f"{r} ‖ {d['with']}", "R (Ω)": d["R"],
                     "C_eff (F)": d["C_eff"], "f peak (Hz)": d["f_peak"],
                     "σ (S/cm)": float(conductivity(d["R"], thick_cm, area_cm2))}
                    for r, d in pairs.items()]))
                st.caption("Typical C_eff: bulk 1e-12–1e-11 F, grain boundary 1e-11–1e-8 F, "
                           "electrode or interface 1e-7–1e-5 F.")
            bad = [n for n, e in prev.rel_err.items() if n not in prev.fixed and e > 50]
            if bad:
                st.warning("Poorly determined (error > 50 %): " + ", ".join(bad) +
                           ". The data may not contain that feature, or the circuit has "
                           "more elements than the spectrum supports.")
    with right:
        zoom = st.toggle("Zoom Nyquist to the arcs", value=True)
        fig = P.fit_report_figure(spec, prev, zoom=zoom)
        st.pyplot(fig)
        if prev is not None:
            c1, c2 = st.columns(2)
            c1.download_button("Figure (PNG)", fig_bytes(fig), f"{Path(spec.name).stem}_fit.png")
            curve = pd.DataFrame({"f_Hz": spec.f, "Zre": spec.Z.real, "Zim": spec.Z.imag,
                                  "Zre_fit": prev.model().real, "Zim_fit": prev.model().imag})
            c2.download_button("Data + fit (CSV)", curve.to_csv(index=False),
                               f"{Path(spec.name).stem}_fit.csv")

# ---------------------------------------------------------------- KK tab
with tab_kk:
    left, right = st.columns([1, 1.6])
    with left:
        spec = working(spectrum_picker("kk_spec"))
        low_phase = -np.angle(spec.Z[-1], deg=True)
        add_c = st.checkbox("Include series capacitor", value=lin_kk(spec.f, spec.Z).capacitor,
                            help="Turn on for blocking electrodes, where the low-frequency "
                                 "branch keeps rising.")
        c_mu = st.slider("μ threshold", 0.5, 0.95, 0.85, 0.05)
        kk = lin_kk(spec.f, spec.Z, c=c_mu, add_capacitance=add_c)
        verdict = kk.verdict()
        st.metric("Mean |residual|", f"{kk.mean_residual_pct:.2f} %",
                  help="Below about 1 % with random scatter: data are KK-consistent.")
        st.write(f"Max |residual| {kk.max_residual_pct:.2f} %   ·   RC elements M = {kk.M}   "
                 f"·   μ = {kk.mu:.2f}   ·   pseudo-χ² = {kk.pseudo_chi2:.2e}")
        if verdict == "pass":
            st.success("Residuals are small. Fit the full frequency range with confidence.")
        else:
            st.warning("Residuals are large or trended. Look for drift (temperature not "
                       "settled, cell changing) or trim the affected frequency range.")
    with right:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6.5),
                                     gridspec_kw={"height_ratios": [1.4, 1]})
        P.nyquist(a1, spec.f, spec.Z, kk.Z_fit, fit_label="Lin-KK", decades=False, zoom=True)
        P.residual_plot(a2, spec.f, kk.res_real, kk.res_imag)
        fig.tight_layout()
        st.pyplot(fig)

# ---------------------------------------------------------------- DRT tab
with tab_drt:
    left, right = st.columns([1, 1.6])
    with left:
        raw = working(spectrum_picker("drt_spec"))
        lams = [10.0 ** k for k in range(-6, 1)]
        lam = st.select_slider("λ (regularisation)", options=lams, value=1e-2,
                               format_func=lambda v: f"{v:.0e}")
        fr = ss.fits.get(raw.name)
        Zuse, wz, note = raw.Z, None, "raw data"
        if fr is not None:
            subs = [e.label for e in fr.circuit.elements if e.kind in ("CPE", "C", "W", "Wo")]
            sub = st.multiselect("Subtract fitted elements first", subs,
                                 default=[subs[-1]] if subs and subs[-1].startswith("CPE") else [],
                                 help="Remove the blocking-electrode CPE so it does not "
                                      "create false slow peaks.")
            if sub:
                Zuse, wz, note = fr.subtracted(sub), raw.Z, "minus " + ", ".join(sub)
        else:
            st.info("Fit a circuit in the 'Circuit fit' tab to subtract the electrode spur. "
                    "Without that, use the series capacitor or trim f min.")
        inc_c = st.checkbox("Include series capacitor", value=False)
        ppd = st.slider("Points per decade", 5, 30, 10)
        prom = st.slider("Peak prominence (fraction of max)", 0.01, 0.3, 0.05, 0.01)
        drt = compute_drt(raw.f, Zuse, lam=lam, points_per_decade=ppd, include_C=inc_c,
                          peak_prominence=prom, weight_Z=wz)
        st.caption(f"DRT of {note}.  R∞ = {drt.R_inf:.4g} Ω,  R_pol = {drt.R_pol:.4g} Ω")
        if drt.peaks:
            show_table(pd.DataFrame([
                {"peak": i, "f (Hz)": p.f, "τ (s)": p.tau, "R (Ω)": p.R, "C_eff (F)": p.C_eff}
                for i, p in enumerate(drt.peaks, 1)]))
        sweep = st.checkbox("Show λ sweep", help="Real peaks keep their position over at "
                                                  "least a decade of λ.")
    with right:
        if sweep:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for k, lv in enumerate(lams[1:-1]):
                d = compute_drt(raw.f, Zuse, lam=lv, points_per_decade=ppd, include_C=inc_c,
                                weight_Z=wz)
                xv = 1 / (2 * np.pi * d.tau)
                ax.semilogx(xv, d.gamma, lw=1.5, color=P.SEQ(k / (len(lams) - 3)),
                            label=f"λ = {lv:.0e}")
            ax.invert_xaxis()
            ax.set_xlabel("f / Hz")
            ax.set_ylabel("γ / Ω")
            ax.legend(fontsize=8)
            st.pyplot(fig)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6.5),
                                     gridspec_kw={"height_ratios": [1.3, 1]})
        P.drt_plot(a1, drt)
        rr, ri = drt.residuals()
        P.residual_plot(a2, raw.f, rr, ri, "DRT reconstruction residuals")
        fig.tight_layout()
        st.pyplot(fig)
        out = pd.DataFrame({"tau_s": drt.tau, "f_Hz": 1 / (2 * np.pi * drt.tau),
                            "gamma_Ohm": drt.gamma})
        st.download_button("DRT (CSV)", out.to_csv(index=False),
                           f"{Path(raw.name).stem}_drt.csv")

# ---------------------------------------------------------------- series tab
with tab_series:
    circ, err = parse_circuit(ss.circuit)
    st.write(f"Circuit: `{ss.circuit}` (change it in the Circuit fit tab)")
    if err:
        st.error(err)
        st.stop()
    seq = st.checkbox("Start each fit from the previous temperature", value=True)
    if st.button("Fit all spectra", type="primary"):
        bar = st.progress(0.0)
        work = [working(s) for s in ss.spectra]
        fits = fit_series(work, circ, weighting=ss.weighting, sequential=seq,
                          progress=lambda i, n: bar.progress(i / n))
        ss.series = (work, fits)
        for s, r in zip(work, fits):
            ss.fits[s.name] = r

    if ss.series is not None:
        work, fits = ss.series
        if fits[0].circuit.string != circ.string:
            st.info("The circuit changed since the series was fitted. Fit again.")
        res_names = fits[0].circuit.resistors()
        c1, c2, c3 = st.columns(3)
        r_b = c1.multiselect("Bulk", res_names, default=res_names[1:2])
        r_gb = c2.multiselect("Grain boundary", res_names, default=res_names[2:3])
        r_tot = c3.multiselect("Total", res_names, default=res_names[1:3])
        assign = {k: v for k, v in {"bulk": r_b, "gb": r_gb, "total": r_tot}.items() if v}
        df = results_table(work, fits, thick_cm, area_cm2, assign)
        show_table(df, width="stretch")
        st.download_button("Results table (CSV)", df.to_csv(index=False), "series_results.csv")

        if df["T_C"].notna().sum() >= 2 and assign:
            keep = st.multiselect("Temperatures in the Arrhenius fit", list(df["T_C"]),
                                  default=list(df["T_C"]),
                                  help="Drop points where the arc of interest leaves the "
                                       "frequency window (large error %).")
            sub = df[df["T_C"].isin(keep)]
            sets, afits, rows = {}, {}, []
            for lab in assign:
                col = f"sigma_{lab}_Scm"
                sets[lab] = sub[col].to_numpy()
                try:
                    a = arrhenius(sub["T_C"], sub[col])
                    afits[lab] = a
                    rows.append({"contribution": lab, "Ea (eV)": a["Ea_eV"],
                                 "± (eV)": a["Ea_err_eV"], "σ at 25 °C (S/cm)": a["sigma_ref"],
                                 "R²": a["r2"], "points": a["n_points"]})
                except ValueError as exc:
                    st.warning(f"{lab}: {exc}")
            show_table(pd.DataFrame(rows))
            left, right = st.columns(2)
            fig, ax = plt.subplots(figsize=(6, 4.5))
            P.arrhenius_plot(ax, sub["T_C"].to_numpy(), sets, afits)
            left.pyplot(fig)
            left.download_button("Arrhenius plot (PNG)", fig_bytes(fig), "arrhenius.png")
            fig2, ax2 = plt.subplots(figsize=(6, 4.5))
            P.series_overlay(ax2, work, fits)
            right.pyplot(fig2)

            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as z:
                z.writestr("series_results.csv", df.to_csv(index=False))
                z.writestr("arrhenius.csv", pd.DataFrame(rows).to_csv(index=False))
                z.writestr("arrhenius.png", fig_bytes(fig))
                z.writestr("arrhenius.svg", fig_bytes(fig, "svg"))
                for s, r in zip(work, fits):
                    zf = r.model()
                    z.writestr(f"fits/{Path(s.name).stem}.csv", pd.DataFrame(
                        {"f_Hz": s.f, "Zre": s.Z.real, "Zim": s.Z.imag,
                         "Zre_fit": zf.real, "Zim_fit": zf.imag}).to_csv(index=False))
            st.download_button("Everything (ZIP)", zbuf.getvalue(), "openeis_series.zip")
