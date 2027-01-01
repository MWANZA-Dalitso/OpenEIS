"""LaTeX fit table: symbols, values rounded to errors, compiles-ready text."""
import numpy as np

from openeis.circuits import Circuit
from openeis.demo import demo_series
from openeis.fitting import autofit
from openeis.latex import fit_table, num, unit, val_err


def test_number_formats():
    assert num(3.4691e-11) == "3.47 \\times 10^{-11}"
    assert num(607.74) == "608"
    assert val_err(3.4691e-11, 0.56e-11) == "(3.47 \\pm 0.56) \\times 10^{-11}"
    assert val_err(987.0, 4.1) == "987.0 \\pm 4.1"
    assert unit("F s^(n-1)") == "\\mathrm{F\\,s^{a-1}}"
    assert unit("Ohm") == "\\Omega"


def test_table_has_every_parameter_with_paper_symbols():
    s = demo_series()[3]
    r = autofit(Circuit("Ro+Q1/R1+Q2/R2+Q3"), s.f, s.Z)
    t = fit_table(s.name, r, 0.1, 0.785, s.T_C)
    for sym in ("R_{\\mathrm{o}}", "Q_{\\mathrm{1}}", "a_{\\mathrm{1}}", "R_{\\mathrm{2}}"):
        assert sym in t
    body = [ln for ln in t.splitlines() if ln.strip().startswith("$") and "&" in ln]
    assert len(body) >= r.circuit.n_params
    assert t.count("\\begin{table}") == 1 and "\\bottomrule" in t
    # the value printed for R1 agrees with the fit to the shown precision
    r1 = float(r.params[r.circuit.param_names.index("R1")])
    line = next(ln for ln in body if ln.strip().startswith("$R_{\\mathrm{1}}$"))
    shown = float(line.split("&")[1].strip(" $").split("\\pm")[0])
    assert np.isclose(shown, r1, rtol=1e-2)


def test_ui_numbers_round_trip():
    from openeis.desktop.common import parse_float, sci
    for v in (3.4691e-11, 607.7, 1.003e5, -2.1e-7, 0.85):
        assert np.isclose(parse_float(sci(v, 5)), v, rtol=1e-4)
    assert sci(3.4691e-11) == "3.47 × 10⁻¹¹"
    assert parse_float("3.47x10^-11") == 3.47e-11


def test_series_table():
    from openeis.series import arrhenius, results_table
    from openeis.latex import series_table
    c = Circuit("Ro+Q1/R1+Q2/R2+Q3")
    sp = demo_series()
    fits = [autofit(c, s.f, s.Z) for s in sp]
    df = results_table(sp, fits, 0.1, 0.785, {"bulk": ["R1"]})
    t = series_table(df, {"bulk": arrhenius(df["T_C"], df["sigma_bulk_Scm"])}, c.paper)
    assert t.count("\\begin{table}") == 2 and "E_\\mathrm{a}" in t
    head = next(ln for ln in t.splitlines() if "$-60$" in ln)
    assert all(f"${T:g}$" in head for T in df["T_C"])      # one column per temperature


def test_a4_documents(tmp_path):
    import shutil
    import subprocess
    from openeis.latex import write_fit_tex
    s = demo_series()[3]
    r = autofit(Circuit("Ro+Q1/R1+Q2/R2+Q3"), s.f, s.Z)
    p = write_fit_tex(tmp_path / "fit.tex", s.name, r, 0.1, 0.785, s.T_C)
    t = p.read_text()
    assert "a4paper" in t and "\\documentclass" in t and t.rstrip().endswith("\\end{document}")
    if shutil.which("pdflatex"):
        out = subprocess.run(["pdflatex", "-interaction=nonstopmode", p.name], cwd=tmp_path,
                             capture_output=True, timeout=120)
        assert out.returncode == 0 and (tmp_path / "fit.pdf").exists()
