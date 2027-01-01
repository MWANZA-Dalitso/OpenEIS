"""Parameter-recovery tests on synthetic NASICON spectra (python -m pytest tests)."""
import numpy as np
import pytest

from openeis import Circuit, CircuitError, arrhenius, compute_drt, fit, fit_series, lin_kk
from openeis import results_table, temperature_from_name
from openeis.demo import AREA_CM2, CIRCUIT, THICK_CM, demo_series, make_spectrum, true_params


def test_parser():
    c = Circuit("R0-p(R1,CPE1)-p(R2,CPE2)-CPE3")
    assert c.param_names == ["R0", "R1", "CPE1_Q", "CPE1_n", "R2", "CPE2_Q", "CPE2_n",
                             "CPE3_Q", "CPE3_n"]
    with pytest.raises(CircuitError):
        Circuit("R0-p(R1)")
    with pytest.raises(CircuitError):
        Circuit("R0-X1")


def test_rc_impedance():
    c = Circuit("p(R1,C1)")
    f = np.array([1 / (2 * np.pi)])  # w = 1
    z = c.impedance([1.0, 1.0], f)[0]
    assert np.isclose(z, 1 / (1 + 1j))


@pytest.mark.parametrize("T", [-60, -50, -40])
def test_autofit_recovers_arcs(T):
    s = make_spectrum(T, seed=3)
    r = fit(CIRCUIT, s.f, s.Z)
    tp = true_params(T)
    for i in (1, 4, 7, 8):  # R_bulk, R_gb, electrode Q and n
        assert abs(r.params[i] / tp[i] - 1) < 0.05


def test_kk_passes_clean_data():
    s = make_spectrum(-50, seed=4)
    assert lin_kk(s.f, s.Z, add_capacitance=True).mean_residual_pct < 0.5


def test_kk_flags_drift():
    s = make_spectrum(-50, seed=4)
    # resistance creeping up 10 % during the sweep (e.g. temperature not settled)
    drift = 1 + 0.10 * np.linspace(0, 1, s.f.size)
    clean = lin_kk(s.f, s.Z, add_capacitance=True).mean_residual_pct
    drifted = lin_kk(s.f, s.Z.real * drift + 1j * s.Z.imag, add_capacitance=True)
    assert drifted.mean_residual_pct > 2 * clean


def test_drt_total_resistance():
    s = make_spectrum(-50, seed=5)
    r = fit(CIRCUIT, s.f, s.Z)
    d = compute_drt(s.f, r.subtracted(["CPE3"]), lam=1e-2, weight_Z=s.Z)
    tp = true_params(-50)
    assert abs((d.R_pol + d.R_inf) / (tp[0] + tp[1] + tp[4]) - 1) < 0.03
    assert abs(d.peaks[0].R / tp[1] - 1) < 0.05  # bulk peak


def test_series_arrhenius():
    sp = demo_series()
    fits = fit_series(sp, CIRCUIT)
    df = results_table(sp, fits, THICK_CM, AREA_CM2, {"bulk": ["R1"], "gb": ["R2"]})
    keep = df.T_C <= -30  # bulk arc still inside the frequency window
    assert abs(arrhenius(df.T_C[keep], df.sigma_bulk_Scm[keep])["Ea_eV"] - 0.28) < 0.02
    assert abs(arrhenius(df.T_C, df.sigma_gb_Scm)["Ea_eV"] - 0.38) < 0.01


def test_temperature_names():
    assert temperature_from_name("NZSP_25C.mpt") == 25
    assert temperature_from_name("run_m20C.txt") == -20
    assert abs(temperature_from_name("cell 298K.DTA") - 24.85) < 1e-9
    assert temperature_from_name("sample_A.csv") is None


# ---------------------------------------------------------------- v0.2 features

def test_zarc_matches_rcpe():
    from openeis import Circuit
    f = np.logspace(6, -1, 40)
    R, Q, n = 1000.0, 1e-8, 0.85
    tau = (R * Q) ** (1 / n)
    a = Circuit("p(R1,CPE1)").impedance([R, Q, n], f)
    b = Circuit("Zarc1").impedance([R, tau, n], f)
    assert np.allclose(a, b)


def test_canonical_order_zarc():
    s = make_spectrum(-50, seed=8)
    r = fit("R0-Zarc1-Zarc2-CPE3", s.f, s.Z)
    assert r.values["Zarc1_tau"] < r.values["Zarc2_tau"]


def test_kk_filter_finds_spikes():
    from openeis import kk_filter
    s = make_spectrum(-50, seed=3)
    Z = s.Z.copy()
    Z[40] *= 1.08
    Z[60] *= 0.93
    assert list(np.where(kk_filter(s.f, Z, add_capacitance=True))[0]) == [40, 60]
    assert not kk_filter(s.f, s.Z, add_capacitance=True).any()


def test_zhit_runs():
    from openeis import zhit
    s = make_spectrum(-50, seed=3)
    assert zhit(s.f, s.Z).mean_residual_pct < 2


def test_rank_models_picks_true_circuit():
    from openeis import rank_models
    s = make_spectrum(-50, seed=7)
    df, _ = rank_models(s.f, s.Z, circuits=["R0-p(R1,CPE1)-CPE2", CIRCUIT,
                                            "R0-p(R1,CPE1)-p(R2,CPE2)"])
    assert df.circuit[0] == CIRCUIT


def test_global_fit_shared_n():
    from openeis import global_fit
    sp = demo_series()[:3]
    g = global_fit(sp, CIRCUIT, shared=["CPE3_n"])
    vals = {round(r.values["CPE3_n"], 10) for r in g}
    assert len(vals) == 1 and abs(vals.pop() - 0.88) < 0.005


def test_bootstrap_errors_reasonable():
    from openeis import bootstrap
    s = make_spectrum(-50, seed=7)
    r = fit(CIRCUIT, s.f, s.Z)
    b = bootstrap(r, n=30)
    rel = b["std"][1] / r.params[1]
    assert 0 < rel < 0.05


def test_vft_recovers():
    from openeis import vft
    T = np.array([-20, 0, 20, 40, 60, 80.0])
    sig = 10 * np.exp(-1200 / (T + 273.15 - 180))
    out = vft(T, sig)
    assert abs(out["B_K"] - 1200) < 1 and abs(out["T0_K"] - 180) < 1


def test_project_roundtrip(tmp_path):
    from openeis import Project
    from openeis.project import load, save
    sp = demo_series()[:2]
    sp[0].mask[:5] = False
    pr = Project()
    pr.add(sp)
    pr.fits[sp[0].name] = fit(CIRCUIT, sp[0].f, sp[0].Z)
    save(pr, tmp_path / "p.oeis")
    pr2 = load(tmp_path / "p.oeis")
    assert [s.name for s in pr2.spectra] == [s.name for s in sp]
    assert pr2.spectra[0].mask.sum() == sp[0].mask.sum()
    assert np.allclose(pr2.fits[sp[0].name].params, pr.fits[sp[0].name].params)


def test_representations():
    from openeis.transforms import REPRESENTATIONS, representation
    s = make_spectrum(-50, seed=1)
    for kind in REPRESENTATIONS:
        x, y, *_ = representation(kind, s.f, s.Z, THICK_CM, AREA_CM2)
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    # sigma' at high frequency plateau ~ total bulk conductivity order
    x, y, *_ = representation("σ′ vs f", s.f, s.Z, THICK_CM, AREA_CM2)
    assert y.max() > y.min()


def test_excel_import(tmp_path):
    import pandas as pd
    from openeis import read_file
    s = make_spectrum(-30, seed=1)
    pd.DataFrame({"Freq (Hz)": s.f, "Z' (Ohm)": s.Z.real, "-Z'' (Ohm)": -s.Z.imag}).to_excel(
        tmp_path / "x_m30C.xlsx", index=False)
    out = read_file(tmp_path / "x_m30C.xlsx")
    assert np.allclose(out[0].Z, s.Z) and out[0].T_C == -30


# ---------------------------------------------------------------- instrument formats

def _ref():
    return make_spectrum(-40, seed=11)


def _close(spectra, s, rtol=1e-4):
    return len(spectra) == 1 and np.allclose(spectra[0].Z, s.Z, rtol=rtol) and \
        np.allclose(spectra[0].f, s.f, rtol=rtol)


def test_zplot2_classic(tmp_path):
    from openeis import read_file
    s = _ref()
    p = tmp_path / "sample_m40C.z"
    with open(p, "w") as fh:
        fh.write("ZPlot2 ASCII\nSource: Solartron 1260\nComments:\nEnd Comments\n")
        for i, (f, z) in enumerate(zip(s.f, s.Z)):
            fh.write(f"{f:.8e}\t1.0000e-02\t0\t{i}\t{z.real:.8e}\t{z.imag:.8e}\t0\t0\t3\n")
    out = read_file(p)
    assert _close(out, s) and out[0].T_C == -40


def test_zview_with_header_and_two_sweeps(tmp_path):
    from openeis import read_file
    s = _ref()
    p = tmp_path / "zv.z"
    with open(p, "w") as fh:
        fh.write("ZView data\nFreq(Hz),Ampl,Bias,Time(Sec),Z'(a),Z''(b),GD,Err,Range\n")
        for _ in range(2):
            for f, z in zip(s.f, s.Z):
                fh.write(f"{f:.8e},0.01,0,1,{z.real:.8e},{z.imag:.8e},0,0,1\n")
    out = read_file(p)
    assert len(out) == 2 and np.allclose(out[1].Z, s.Z, rtol=1e-4)


def test_smart_style_unicode_mod_phase(tmp_path):
    """SMaRT / ModuLab-style export with |Z| and θ in degrees, unicode headers, kΩ."""
    from openeis import read_file
    s = _ref()
    p = tmp_path / "smart_export.csv"
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("Measurement: impedance sweep\nFrequency (Hz),|Z| (kΩ),θ (°),Amplitude (V)\n")
        for f, z in zip(s.f, s.Z):
            fh.write(f"{f:.8e},{abs(z) / 1e3:.10e},{np.angle(z, deg=True):.8f},0.01\n")
    out = read_file(p)
    assert _close(out, s)


def test_modulab_style_tab_kohm(tmp_path):
    from openeis import read_file
    s = _ref()
    p = tmp_path / "modulab.txt"
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("Frequency (Hz)\tZ′ (kΩ)\t−Z″ (kΩ)\t|Z| (kΩ)\tPhase (Degrees)\n")
        for f, z in zip(s.f, s.Z):
            fh.write(f"{f:.8e}\t{z.real / 1e3:.10e}\t{-z.imag / 1e3:.10e}\t{abs(z) / 1e3:.10e}\t"
                     f"{np.angle(z, deg=True):.6f}\n")
    assert _close(read_file(p), s)


def test_phase_in_radians_mhz_columns(tmp_path):
    from openeis import read_file
    s = _ref()
    p = tmp_path / "rad.csv"
    with open(p, "w") as fh:
        fh.write("f (kHz);Zmod (Ohm);-Phase (rad)\n")
        for f, z in zip(s.f, s.Z):
            fh.write(f"{f / 1e3:.10e};{abs(z):.10e};{-np.angle(z):.10e}\n".replace(".", ","))
    assert _close(read_file(p), s)


def test_nova_style(tmp_path):
    from openeis import read_file
    s = _ref()
    p = tmp_path / "nova.txt"
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("Index;Frequency (Hz);Z' (Ω);-Z'' (Ω);Z (Ω);-Phase (°);Time (s)\n")
        for i, (f, z) in enumerate(zip(s.f, s.Z)):
            fh.write(f"{i};{f};{z.real};{-z.imag};{abs(z)};{-np.angle(z, deg=True)};{i}\n")
    assert _close(read_file(p), s)


def test_library_models_parse_and_document():
    from openeis.library import MODELS
    for m in MODELS:
        c = Circuit(m.circuit)
        assert set(m.meaning) <= {e.label for e in c.elements}, m.name


def test_new_elements_limits():
    f = np.array([1e-6])
    assert np.isclose(Circuit("Wsph1").impedance([100, 1], f)[0].real, 20, rtol=1e-3)
    assert np.isclose(Circuit("TLMq1").impedance([300, 500, 1e-5, 0.9], f)[0].real, 600, rtol=1e-2)
    assert np.allclose(Circuit("Wsn1").impedance([100, 1, 0.5], np.logspace(3, -3, 7)),
                       Circuit("Ws1").impedance([100, 1], np.logspace(3, -3, 7)))


# ---------------------------------------------------------------- reports

def test_fit_report_pdf(tmp_path):
    from openeis import Project, bootstrap
    from openeis.report import fit_report
    sp = demo_series()
    s = sp[1]
    pr = Project()
    pr.add(sp)
    r = fit(CIRCUIT, s.f, s.Z)
    pr.record(s.name, r)
    pr.record(s.name, fit(CIRCUIT, s.f, s.Z, p0=r.params))
    out = fit_report(tmp_path / "r.pdf", s, pr.fits[s.name], THICK_CM, AREA_CM2,
                     history=pr.history[s.name], bootstrap=bootstrap(r, n=20))
    data = out.read_bytes()
    assert data[:4] == b"%PDF" and data.count(b"/Type /Page\n") + data.count(b"/Type/Page") >= 5 \
        or len(data) > 50_000


def test_series_report_pdf(tmp_path):
    from openeis.report import series_report
    sp = demo_series()
    fits = fit_series(sp, CIRCUIT)
    out = series_report(tmp_path / "s.pdf", sp, fits, THICK_CM, AREA_CM2,
                        {"bulk": ["R1"], "gb": ["R2"]})
    assert out.read_bytes()[:4] == b"%PDF"


def test_runs_test_detects_misfit():
    from openeis.report import runs_test
    s = make_spectrum(-50, seed=2)
    good = fit(CIRCUIT, s.f, s.Z)
    bad = fit("R0-p(R1,CPE1)-CPE2", s.f, s.Z)
    assert abs(runs_test(*good.residuals())[2]) < 2.5
    assert abs(runs_test(*bad.residuals())[2]) > 3


# ---------------------------------------------------------------- real Solartron files

DATA = __import__("pathlib").Path(__file__).parent / "data"


def needs(folder):
    """Skip when the instrument files (not distributed) are absent."""
    return pytest.mark.skipif(not (DATA / folder).exists(), reason=f"tests/data/{folder} not distributed")


@needs("smart")
def test_smart_binary_reader():
    from openeis import read_file
    s = read_file(DATA / "smart" / "Exp2.dat")[0]
    assert s.f.size == 91 and s.f.max() == 1e6 and s.f.min() == 1.0
    assert np.isclose(s.Z[0], 307.58099365234375 - 122.41818237304688j)
    assert s.meta["range_changes_Hz"] and abs(s.meta["range_changes_Hz"][0] - 135935.6) < 1


@needs("smart")
def test_smart_experiment_opens_its_data():
    from openeis import read_file
    a = read_file(DATA / "smart" / "Exp2.exp")[0]
    b = read_file(DATA / "smart" / "Exp2.dat")[0]
    assert np.allclose(a.Z, b.Z)
    c = read_file(DATA / "smart" / "Exp1_data.exp")[0]     # data saved with .exp extension
    assert c.f.size == 61


@needs("modulab")
def test_modulab_binary_matches_csv():
    from openeis import read_file
    exp = DATA / "modulab" / "0-sample"
    via_csv = read_file(exp / "1; Constant level.csv")[0]
    via_bin = read_file(next(exp.glob("*.data/*_0.data")))[0]
    via_exp = read_file(exp / "exper.info")[0]
    assert np.allclose(via_csv.Z, via_bin.Z, rtol=1e-4)
    assert np.allclose(via_exp.Z, via_csv.Z)
    assert via_exp.meta["range_changes_Hz"] and abs(via_exp.meta["range_changes_Hz"][0] - 1e5) < 1
    proj = read_file(DATA / "modulab" / "proj.info")
    assert len(proj) == 1 and proj[0].f.size == 51


@needs("smart")
def test_kk_auto_capacitor_on_real_smart_data():
    from openeis import read_file
    s = read_file(DATA / "smart" / "Exp2.dat")[0]
    kk = lin_kk(s.f, s.Z)                       # auto: tries with and without C
    assert kk.capacitor and kk.mean_residual_pct < 0.5


@needs("modulab")
def test_range_artifact_flagged_on_real_modulab_data():
    from openeis import read_file
    from openeis.kk import range_artifacts
    s = read_file(DATA / "modulab" / "0-sample" / "exper.info")[0]
    flags = range_artifacts(s.f, s.Z, s.meta["range_changes_Hz"])
    assert flags.any() and np.isclose(s.f[flags].max(), 1e5, rtol=1e-3)
    good = fit("R0-p(R1,C1)-p(R2,CPE2)-CPE3", s.f[~flags], s.Z[~flags])
    raw = fit("R0-p(R1,C1)-p(R2,CPE2)-CPE3", s.f, s.Z)
    assert good.chi2 < raw.chi2


def test_robust_loss_resists_spike():
    s = make_spectrum(-50, seed=5)
    Z = s.Z.copy()
    Z[30] *= 1.3                                  # one bad point
    ls_fit = fit(CIRCUIT, s.f, Z)
    rob = fit(CIRCUIT, s.f, Z, loss="soft_l1")
    tp = true_params(-50)
    assert abs(rob.params[4] / tp[4] - 1) <= abs(ls_fit.params[4] / tp[4] - 1) + 1e-3


def test_parameter_at_bound_is_flagged():
    s = make_spectrum(-50, seed=5)
    r = fit("R0-p(R1,CPE1)-p(R2,CPE2)-CPE3", s.f, s.Z,
            bounds=[(1000, 1e5)] + [None] * 0 + list(
                __import__("openeis").fitting.default_bounds(Circuit(CIRCUIT), s.Z))[1:])
    assert "R0" in r.at_bound and not np.isfinite(r.stderr[0])


# ---------------------------------------------------------------- Bio-Logic MTZ-35 (MT-Lab .fra)

@needs("mtz")
def test_mtlab_fra_temperature_series():
    from openeis import read_file
    sp = read_file(DATA / "mtz" / "LATP-S900-Ag-RT-T14.fra")
    assert len(sp) == 3 and all(s.f.size == 72 for s in sp)
    assert [round(s.T_C) for s in sp] == [25, 30, 40]
    assert sp[0].meta["thickness_mm"] == 1.55 and abs(sp[0].meta["area_cm2"] - 1.003) < 1e-9
    assert np.isclose(sp[0].Z[0], 4.62524333615784 - 91.9707708627112j)
    assert lin_kk(sp[0].f, sp[0].Z).mean_residual_pct < 0.5


@needs("mtz")
def test_mtlab_fra_single_and_empty():
    from openeis import read_file
    s = read_file(DATA / "mtz" / "LATP-S900-Ag-RT-T12.fra")[0]
    assert s.f.size == 19 and s.T_C is None
    with pytest.raises(ValueError, match="without measured points"):
        read_file(DATA / "mtz" / "LATP-S900-Ag-RT-T11.fra")


def test_compensation_roundtrip():
    from openeis.transforms import compensate
    f = np.logspace(6, 0, 30)
    Zs = Circuit("R0-p(R1,CPE1)").impedance([10, 1000, 1e-7, 0.9], f)
    Zm = 1 / (1 / Zs + 1j * 2 * np.pi * f * 50e-12) + 2 + 1j * 2 * np.pi * f * 1e-7
    assert np.allclose(compensate(f, Zm, 50e-12, 2, 1e-7), Zs)


# ---------------------------------------------------------------- themes

def test_plot_theme_switch_and_light_reports(tmp_path):
    from openeis import plotting as P
    from openeis.report import fit_report
    P.set_theme("dark")
    try:
        assert P.SURFACE == "#1a1a19" and P.INK == "#f0efec"
        s = make_spectrum(-50, seed=1)
        out = fit_report(tmp_path / "r.pdf", s, fit(CIRCUIT, s.f, s.Z))
        assert out.exists() and P.THEME == "dark"        # restored after the report
    finally:
        P.set_theme("light")
    assert P.SURFACE == "#fcfcfb"


# ---------------------------------------------------------------- output folders

def test_results_beside_data_and_onedrive_guard(tmp_path, monkeypatch):
    from openeis import read_file
    from openeis.output import RESULTS, results_folder, write_fit_outputs
    from openeis.readers import Spectrum, write_csv
    d = tmp_path / "sm_eis_series"
    d.mkdir()
    s0 = make_spectrum(25, seed=2)
    write_csv(Spectrum("a", s0.f, s0.Z), d / "S_25C.csv")
    s = read_file(d / "S_25C.csv")[0]
    assert s.meta["source_dir"] == str(d.resolve())
    folder, note = results_folder([s])
    assert folder == d.resolve() / RESULTS and note is None
    r = fit(CIRCUIT, s.f, s.Z)
    files = write_fit_outputs(folder, "S_25C_fit", s, r, THICK_CM, AREA_CM2)
    assert all(p.exists() for p in files)
    write_fit_outputs(folder, "S_25C_fit2", s, r)
    lines = (folder / "fit_summary.csv").read_text().splitlines()
    assert len(lines) == 1 + 2 * len(r.params)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    s.meta["source_dir"] = str(tmp_path / "OneDrive - Example" / "data")
    folder, note = results_folder([s])
    assert "OneDrive" not in str(folder) and note and "OneDrive" in note
    folder, note = results_folder([s], allow_onedrive=True)
    assert "OneDrive" in str(folder) and note is None


# ---------------------------------------------------------------- interface ASR

def test_interfacial_asr_series():
    from openeis.interface import asr_table, interface_arrhenius, time_from_name, x_values
    from openeis.readers import Spectrum
    c = Circuit("R0-p(R1,CPE1)-p(R2,CPE2)")
    f = np.logspace(6.5, -1, 70)
    rng = np.random.default_rng(3)
    specs, fits = [], []
    for h in (0, 24, 48):
        p = [200, 150, 2e-9, 0.9, 300 * (1 + 0.02 * h), 5e-6, 0.85]
        Z = c.impedance(p, f) * (1 + 0.003 * rng.standard_normal(f.size))
        specs.append(Spectrum(f"NaNZSPNa_{h}h", f, Z))
        fits.append(fit(c, f, Z))
    df = asr_table(specs, fits, 0.5, x_values(specs, "time_name"))
    assert list(df["x"]) == [0, 24, 48]
    assert (df["interface"] == "R2").all()          # C_eff ~1e-5 F/cm2 -> interface
    true = np.array([300, 444, 588]) * 0.5 / 2
    assert np.allclose(df["ASR_Ohmcm2"], true, rtol=0.02)
    assert (df["ASR_err_Ohmcm2"] > 0).all()
    assert time_from_name("cell_30min") == 0.5 and time_from_name("NZSP_25C") is None
    a = interface_arrhenius([25, 50, 75], [100.0, 40.0, 18.0], [5, 2, 1])
    assert 0.25 < a["Ea_eV"] < 0.35 and a["weighted"]


# ---------------------------------------------------------------- DC polarization

def test_dc_polarization_blocking_and_bruce_vincent():
    from openeis.dcpol import analyse, bruce_vincent, read_chrono
    ch = read_chrono(DATA / "dcpol" / "Au_NZSP_Au_CA_0p5V.mpt")
    assert ch.V is not None and abs(ch.I[-1] - 2e-9) < 1e-10       # mA -> A
    r = analyse(ch, "blocking", thickness_cm=0.1, area_cm2=0.785, sigma_total=1e-3)
    assert r.steady and abs(r.I_ss - 2e-9) / 2e-9 < 0.01
    assert abs(r.sigma_e - 2e-9 * 0.1 / (0.5 * 0.785)) / r.sigma_e < 0.01
    assert r.t_ion > 0.9999
    g = read_chrono(DATA / "dcpol" / "NaNZSPNa_CA_10mV.DTA")
    r = analyse(g, "nonblocking", R0=300, Rss=300, R_total0=400)
    assert abs(r.t_plus - bruce_vincent(0.01 / 400, r.I_ss, 0.01, 300, 300)) < 1e-12
    assert 0 < r.t_plus < 1
    # a transient still decaying is flagged
    t = np.linspace(0, 3600, 400)
    from openeis.dcpol import Chrono
    r = analyse(Chrono("x", t, 1e-6 * np.exp(-t / 3000) + 1e-9), "blocking", V=0.5,
                thickness_cm=0.1, area_cm2=1)
    assert not r.steady and any("drift" in w for w in r.warnings)


# ---------------------------------------------------------------- RelaxIS-style tools

def test_monte_carlo_and_influence():
    from openeis.analysis import influence, monte_carlo
    s = make_spectrum(-40, seed=4)
    r = fit(CIRCUIT, s.f, s.Z)
    mc = monte_carlo(r, n=15)
    assert mc["samples"].shape[0] >= 10 and 0.001 < mc["noise"] < 0.01
    i = r.circuit.param_names.index("R2")
    assert mc["std"][i] / r.params[i] < 0.05
    inf = influence(r)
    eff = {d["name"]: d["effect"] for d in inf}
    assert eff["R2"] > 5 and inf[0]["effect"] >= inf[-1]["effect"]


def test_circle_and_line_tools():
    from openeis.shapes import arc_estimate, block_parameters, line_estimate
    c = Circuit("R0-p(R1,CPE1)")
    f = np.logspace(7, 0, 80)
    Z = c.impedance([100, 1000, 1e-8, 0.85], f)
    x, y = Z.real, -Z.imag
    k = int(np.argmax(y))
    est = arc_estimate([(x[10], y[10]), (x[k], y[k]), (x[60], y[60])], f, Z)
    assert abs(est["R"] - 1000) < 5 and abs(est["R_offset"] - 100) < 3
    assert abs(est["n"] - 0.85) < 0.02
    vals = block_parameters(c, "R1", est)
    assert abs(vals["CPE1_Q"] / 1e-8 - 1) < 0.15
    assert set(block_parameters(Circuit("R0-Zarc1"), "Zarc1", est)) == {"Zarc1_R", "Zarc1_tau",
                                                                       "Zarc1_n"}
    Zc = Circuit("CPE1").impedance([1e-6, 0.7], f)
    le = line_estimate([(Zc.real[70], -Zc.imag[70]), (Zc.real[79], -Zc.imag[79])], f, Zc)
    assert abs(le["n"] - 0.7) < 0.01 and abs(le["Q"] / 1e-6 - 1) < 0.01


def test_mott_schottky():
    from openeis.mott_schottky import EPS0, Q_E, bias_from_name, mott_schottky
    V = np.linspace(-0.5, 0.5, 6)
    C = 1 / np.sqrt(2 / (Q_E * 10 * EPS0 * 1e18) * (V + 0.7 - 0.0257))
    r = mott_schottky(V, C, 1.0, 10, T_C=25)
    assert r["type"] == "n" and abs(r["N_cm3"] / 1e18 - 1) < 1e-3
    assert abs(r["V_fb"] + 0.7) < 2e-3
    assert bias_from_name("MS_m200mV.txt") == -0.2 and bias_from_name("run_+0.5V") == 0.5
    assert bias_from_name("NZSP_25C.csv") is None


def test_import_wizard_layout(tmp_path):
    from openeis.readers import read_with_layout
    s = make_spectrum(0, seed=5)
    p = tmp_path / "odd.txt"
    rows = [f"{f / 1e3:.8g};{z.real / 1e3:.8g};{-z.imag / 1e3:.8g}".replace(".", ",")
            for f, z in zip(s.f, s.Z)]
    p.write_text("header\nmore header\nF;R;X\n" + "\n".join(rows + rows), encoding="utf-8")
    out = read_with_layout(p, 3, "semicolon", True, {0: "frequency", 1: "Z′", 2: "−Z″"},
                           1e3, 1e3)
    assert len(out) == 2 and np.allclose(out[0].Z, s.Z, rtol=1e-6)


def test_plugins_reader_and_element(tmp_path):
    from openeis import plugins
    from openeis.circuits import ELEMENTS
    from openeis.readers import read_file
    d = tmp_path / "plugins"
    d.mkdir()
    (d / "p.py").write_text(plugins.EXAMPLE, encoding="utf-8")
    plugins.load_plugins(d)
    assert "Fr" in ELEMENTS and ".eis3" in plugins.READERS
    c = Circuit("R0-Fr1")
    assert c.param_names == ["R0", "Fr1_R", "Fr1_tau"]
    assert "Fr1" in c.rc_pairs([1, 100, 1e-3])
    f = np.logspace(5, -1, 30)
    Z = c.impedance([10, 1000, 1e-3], f)
    np.savetxt(tmp_path / "x.eis3", np.column_stack([f, Z.real, Z.imag]))
    sp = read_file(tmp_path / "x.eis3")
    assert np.allclose(sp[0].Z, Z)
    r = fit(c, f, Z)
    assert abs(r.values["Fr1_R"] / 1000 - 1) < 0.01


def test_fit_wizard_and_html(tmp_path):
    from openeis import wizard
    from openeis.htmlreport import project_report
    from openeis.project import Project
    sp = demo_series()[:4]
    out = wizard.run(sp, "pellet", circuit=CIRCUIT, thickness_cm=THICK_CM, area_cm2=AREA_CM2)
    assert len(out["fits"]) == 4 and "gb" in out["arrhenius"]
    pr = Project()
    pr.add(sp)
    pr.fits.update(out["fits"])
    pr.assign_model([sp[0].name], CIRCUIT)
    assert pr.model_of(sp[0].name) == CIRCUIT
    html = project_report(tmp_path / "s.html", pr).read_text(encoding="utf-8")
    assert html.count("<section id=") == 4 and "data:image/png;base64" in html
