"""Workflow: import -> Nyquist/Bode -> Lin-KK -> export, through the desktop GUI.

Uses synthetic spectra only (tests/data/synthetic/synthetic_pellet.csv).
"""
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from openeis import read_file
from openeis.kk import lin_kk, zhit
from openeis.validity import run_validity, spectrum_key, write_validity_csv

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "synthetic" / "synthetic_pellet.csv"
RTOL = 1e-10            # same data, same routine: results must agree to round-off


def _masked_fixture():
    s = read_file(FIXTURE)[0]
    s.mask[:3] = False                       # deactivate the 3 highest frequencies
    return s


# ---------------------------------------------------------------- core routine

def test_validity_matches_lin_kk_and_keeps_sign_and_units():
    s = _masked_fixture()
    raw_Z, raw_f = s.Z.copy(), s.f.copy()
    res = run_validity(s, mu=0.85, add_capacitance="auto")
    a = s.active()
    ref = lin_kk(a.f, a.Z, c=0.85, add_capacitance="auto")
    # same frequencies (Hz, unchanged) and the measured sign of Z''
    assert np.array_equal(res.f, a.f) and np.array_equal(res.Z, a.Z)
    assert np.all(res.Z.imag[res.Z.imag != 0] == a.Z.imag[a.Z.imag != 0])
    assert (res.Z.imag < 0).sum() > 0.8 * res.Z.size          # capacitive: negative
    np.testing.assert_allclose(res.kk.Z_fit, ref.Z_fit, rtol=RTOL)
    np.testing.assert_allclose(res.kk.res_real, ref.res_real, rtol=RTOL, atol=1e-15)
    assert res.kk.M == ref.M and res.kk.capacitor == ref.capacitor
    np.testing.assert_allclose(res.zh.mod_rec, zhit(a.f, a.Z).mod_rec, rtol=RTOL)
    # the analysis did not touch the spectrum
    assert np.array_equal(s.Z, raw_Z) and np.array_equal(s.f, raw_f)
    assert res.n_active == s.f.size - 3


def test_negating_imaginary_part_for_display_does_not_change_kk():
    """-Im(Z) is only for plotting; feeding the negated data gives a different fit."""
    s = _masked_fixture()
    res = run_validity(s)
    plotted_y = -res.Z.imag                                   # what the Nyquist axis shows
    assert np.all(plotted_y[res.Z.imag < 0] > 0)
    assert np.array_equal(res.Z.imag, s.active().Z.imag)      # source not flipped


def test_spectrum_key_follows_mask():
    s = _masked_fixture()
    k1 = spectrum_key(s)
    s.mask[5] = False
    assert spectrum_key(s) != k1 and spectrum_key(s)[0] == k1[0]


def test_csv_reproduces_result(tmp_path):
    s = _masked_fixture()
    res = run_validity(s)
    p = tmp_path / "kk.csv"
    write_validity_csv(p, res)
    head = {}
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            k, _, v = line[2:].partition(",")
            head[k] = v
        elif line[0].isdigit():
            rows.append([float(x) for x in line.split(",")])
    assert head["spectrum"] == s.name
    assert float(head["mean_residual_pct"]) == pytest.approx(res.kk.mean_residual_pct, abs=5.1e-7)   # written with 6 decimals
    arr = np.array(rows)
    np.testing.assert_allclose(arr[:, 0], res.f, rtol=1e-7)
    np.testing.assert_allclose(arr[:, 2], res.Z.imag, rtol=1e-7)       # sign as measured
    np.testing.assert_allclose(arr[:, 5], 100 * res.kk.res_real, atol=1e-6)


def test_synthetic_spectrum_passes_kk():
    """SYNTHETIC: R0-p(R1,CPE1)-p(R2,CPE2)-CPE3 with 0.3 % noise must pass Lin-KK."""
    from openeis.circuits import Circuit
    from openeis.readers import Spectrum
    c = Circuit("R0-p(R1,CPE1)-p(R2,CPE2)-CPE3")
    f = np.logspace(6, -1, 71)
    rng = np.random.default_rng(7)
    Z = c.impedance([50, 2000, 1e-10, .9, 3000, 1e-8, .8, 1e-6, .85], f)
    Z = Z * (1 + 0.003 * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)))
    res = run_validity(Spectrum("SYNTHETIC test spectrum", f, Z))
    assert res.kk.mean_residual_pct < 1 and res.verdict == "consistent"


# ---------------------------------------------------------------- desktop GUI

@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _wait(app, win, cond, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        app.processEvents()
        if cond() and not win._workers:
            for _ in range(5):
                app.processEvents()
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    QSettings("OpenEIS", "OpenEIS").clear()
    for n in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, n, staticmethod(lambda *a, **k: QMessageBox.Ok))
    from openeis.desktop.main import MainWindow
    w = MainWindow()
    w.settings.setValue("report_auto", False)
    yield w
    w.dirty = False
    w.close()


def _load(app, w, folder):
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / FIXTURE.name
    shutil.copy(FIXTURE, dst)
    w.load_paths([str(dst)])
    app.processEvents()
    return w.project.spectra[-1]


def test_gui_import_plots_kk_export(app, win, tmp_path):
    w = win
    s = _load(app, w, tmp_path / "sm_eis_series")
    s.mask[:3] = False
    w.data_changed()
    w.list.selectRow(len(w.project.spectra) - 1)
    # Nyquist and Bode in the Data Explorer use the same spectrum
    w.go(w.explorer)
    w.explorer.mode.setCurrentIndex(0)
    w.explorer.refresh()
    assert w.explorer.spectra()[0] is s
    # Lin-KK through the KK tab (worker)
    w.go(w.valid)
    w.valid.refresh()
    assert _wait(app, w, lambda: w.valid.shown is not None)
    shown = w.valid.shown
    ref = run_validity(s, *w.valid.settings())
    assert shown.key == spectrum_key(s)
    np.testing.assert_allclose(shown.kk.Z_fit, ref.kk.Z_fit, rtol=RTOL)
    assert shown.kk.mean_residual_pct == pytest.approx(ref.kk.mean_residual_pct, rel=RTOL)
    assert np.array_equal(shown.Z, s.active().Z)               # measured sign kept
    assert f"{ref.kk.mean_residual_pct:.3f} %" in w.valid.report.toPlainText()
    # export: PDF + CSV in OpenEIS_results beside the data
    w.valid.export()
    out = tmp_path / "sm_eis_series" / "OpenEIS_results"
    assert _wait(app, w, lambda: out.exists() and len(list(out.glob("*_LinKK.*"))) == 2)
    csv = next(out.glob("*_LinKK.csv"))
    txt = csv.read_text(encoding="utf-8")
    assert f"# spectrum,{s.name}" in txt
    assert f"# mean_residual_pct,{ref.kk.mean_residual_pct:.6f}" in txt
    assert f"# active_points,{s.n_active} of {s.f.size}" in txt
    pdf = next(out.glob("*_LinKK.pdf"))
    assert pdf.stat().st_size > 10000


def test_gui_result_stays_with_its_spectrum(app, win, tmp_path):
    w = win
    a = _load(app, w, tmp_path / "d1")
    from openeis.demo import demo_series
    w.add_spectra(demo_series()[:1])
    b = w.project.spectra[-1]
    w.go(w.valid)
    w.list.selectRow(0)                 # start the calculation for a …
    app.processEvents()
    w.list.selectRow(1)                 # … and switch to b at once
    assert _wait(app, w, lambda: len(w.valid.results) >= 2)
    ka = (spectrum_key(a), w.valid.settings())
    kb = (spectrum_key(b), w.valid.settings())
    assert w.valid.results[ka].name == a.name and w.valid.results[kb].name == b.name
    assert w.valid.shown.name == b.name
    # changing the mask makes a new key: the old result is not reused
    b.mask[0] = False
    w.data_changed()
    w.valid.refresh()
    assert _wait(app, w, lambda: w.valid.shown.key == spectrum_key(b))
    assert w.valid.shown.n_active == b.n_active


def test_gui_export_from_onedrive_asks_for_local_folder(app, win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    w = win
    od = tmp_path / "OneDrive - Example" / "data"
    _load(app, w, od)
    w.list.selectRow(len(w.project.spectra) - 1)
    local = tmp_path / "local_results"
    local.mkdir()
    asked = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: asked.append(1) or str(local)))
    w.go(w.valid)
    w.valid.export()
    out = local / "OpenEIS_results"
    assert _wait(app, w, lambda: out.exists() and len(list(out.glob("*_LinKK.*"))) == 2)
    assert asked, "the user must be asked for a local folder"
    assert not (od / "OpenEIS_results").exists(), "nothing may be written into OneDrive"
