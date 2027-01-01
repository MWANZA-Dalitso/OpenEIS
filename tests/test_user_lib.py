"""My circuits library and custom elements (no GUI)."""
import json

import numpy as np
import pytest

from openeis import user_lib
from openeis.circuits import Circuit, CircuitError


def test_save_load_remove_circuit(tmp_path):
    p = tmp_path / "lib.json"
    e = user_lib.add_circuit("Randles", "R0-p(CPE1,R1-W1)", "Corrosion", "test",
                             {"R0": 10.0, "R1": 100.0, "bogus": 1.0}, ["R0"], path=p)
    assert e["circuit"] == Circuit("R0-p(CPE1,R1-W1)").string
    assert e["start"] == {"R0": 10.0, "R1": 100.0}          # unknown names dropped
    assert user_lib.circuits(p)[0]["fixed"] == ["R0"]
    user_lib.add_circuit("Randles", "R0-p(R1,C1)", path=p)    # same name replaces
    assert len(user_lib.circuits(p)) == 1
    user_lib.remove_circuit("Randles", path=p)
    assert user_lib.circuits(p) == []


def test_bad_circuit_and_name_rejected(tmp_path):
    p = tmp_path / "lib.json"
    with pytest.raises(CircuitError):
        user_lib.add_circuit("x", "R0-p(R1", path=p)
    with pytest.raises(ValueError):
        user_lib.add_circuit("  ", "R0", path=p)


def test_custom_element_matches_analytic(tmp_path):
    p = tmp_path / "lib.json"
    user_lib.add_element("Tz", ["R", "tau", "n"], ["Ohm", "s", ""], ["R", "tau", "n"],
                         "R / (1 + (j*w*tau)^n)", "Zarc-like", True, path=p)
    c = Circuit("R0-Tz1")
    f = np.logspace(-1, 6, 40)
    w = 2 * np.pi * f
    Z = c.impedance([5.0, 1e3, 1e-4, 0.8], f)
    ref = 5.0 + 1e3 / (1 + (1j * w * 1e-4) ** 0.8)
    assert np.allclose(Z, ref, rtol=1e-12)


@pytest.mark.parametrize("bad", ["__import__('os')", "R.real", "open('x')", "R*foo",
                                 "lambda: 1", "[R][0]"])
def test_formula_whitelist(bad):
    with pytest.raises(ValueError):
        user_lib.compile_formula(bad, ["R"])


def test_builtin_name_protected(tmp_path):
    with pytest.raises(ValueError):
        user_lib.add_element("CPE", ["R"], ["Ohm"], ["R"], "R", path=tmp_path / "l.json")


def test_export_import_roundtrip(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    user_lib.add_element("Gx", ["R", "tau"], ["Ohm", "s"], ["R", "tau"],
                         "R/sqrt(1+j*w*tau)", path=a)
    user_lib.add_circuit("with Gx", "R0-Gx1", path=a)
    out = user_lib.export_to(tmp_path / "share.json", path=a)
    assert json.loads(out.read_text())["circuits"][0]["name"] == "with Gx"
    n_c, n_e, errs = user_lib.import_from(out, path=b)
    assert (n_c, n_e, errs) == (1, 1, [])


def test_default_path_not_onedrive(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "OneDrive - Example" / "AppData"))
    assert "onedrive" not in str(user_lib.default_path()).lower()


# ------------------------------------------------------------ paper notation
@pytest.mark.parametrize("paper, internal", [
    ("R1+Q1/R2+W1", "R1-p(CPE1,R2)-W1"),
    ("Ro+Q1/(R1+W1)", "Ro-p(CPE1,R1-W1)"),
    ("R0+Q1/R1+Q2/R2+Q3", "R0-p(CPE1,R1)-p(CPE2,R2)-CPE3"),
    ("R0 + (R1/Q1) + Q2", "R0-p(R1,CPE1)-CPE2"),
])
def test_paper_notation_same_impedance(paper, internal):
    a, b = Circuit(paper), Circuit(internal)
    assert a.string == b.string
    p = np.linspace(1, 2, a.n_params) * 1e-3 + 0.5
    f = np.logspace(-1, 6, 30)
    assert np.allclose(a.impedance(p, f), b.impedance(p, f), rtol=1e-12)
    assert Circuit(a.paper).string == a.string          # round trip


def test_pretty_names():
    from openeis.circuits import pretty_param
    names = [pretty_param(n) for n in Circuit("R1+Q1/R2").param_names]
    assert names == ["R1", "Q1", "a1", "R2"]


@pytest.mark.parametrize("typed, ec_lab", [
    ("Ro+Q1/R1+Q2/R2", "R1+Q1/R2+Q2/R3"),
    ("R0-p(R1,CPE1)-p(R2,CPE2)", "R1+R2/Q1+R3/Q2"),        # the EC-Lab screenshot circuit
    ("R1+R2/Q1+R3/Q2", "R1+R2/Q1+R3/Q2"),                  # already EC-Lab: unchanged
])
def test_ec_lab_numbering(typed, ec_lab):
    from openeis.circuits import renumber
    assert Circuit(renumber(typed)).paper == ec_lab


def test_paper_errors():
    for bad in ("R1+/Q1", "R1+(Q1/R2", "R1+Q1+R1"):
        with pytest.raises(CircuitError):
            Circuit(bad)


def test_mt_lab_sparse_spectrum_passes_lin_kk(tmp_path):
    """6 points/decade, two ideal arcs: Lin-KK must call it consistent (it
    used to stop at M = 6 and report 6-10 % 'drift')."""
    from openeis.kk import lin_kk
    c = Circuit("R1+R2/Q1+R3/Q2")
    f = np.logspace(6, 0, 37)
    Z = c.impedance([497, 993, 1.0e-8, 0.995, 3565, 2.11e-6, 1.0], f)
    r = lin_kk(f, Z)
    assert np.mean(np.hypot(r.res_real, r.res_imag)) < 0.01


def test_full_mtz35_range_fit():
    """35 MHz down to 10 uHz at 20 points/decade: fit recovers the parameters."""
    from openeis.fitting import autofit
    c = Circuit("R1+R2/Q1+R3/Q2+Q3")
    p = [50, 2e3, 5e-11, 0.92, 8e3, 3e-9, 0.85, 2e-6, 0.8]
    f = np.logspace(np.log10(3.5e7), -5, 251)
    r = autofit(c, f, c.impedance(p, f))
    assert np.allclose(r.params, p, rtol=2e-3)
