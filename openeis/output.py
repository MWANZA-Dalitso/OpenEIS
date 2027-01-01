"""Where OpenEIS writes its results.

By default every report and results file goes into an ``OpenEIS_results``
folder inside the folder the data came from::

    sm_eis_series/
        sample_25C.dat
        sample_50C.dat
        OpenEIS_results/
            sample_25C_20261101-143000_auto-fit.pdf
            sample_25C_20261101-143000_auto-fit_params.csv
            sample_25C_20261101-143000_auto-fit_data.csv
            fit_summary.csv          (one line per parameter per fit, appended)

Folders synchronised by OneDrive are not written to unless the user allows
it: results then go to ``<home>/OpenEIS_results/<data folder name>`` and the
app says so.
"""
from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path

import numpy as np

RESULTS = "OpenEIS_results"


def data_folder(path) -> Path:
    """The folder a data file belongs to.

    ModuLab keeps each experiment in a sub-folder of the project (proj.info),
    so results of a ModuLab experiment go to the project folder.
    """
    p = Path(path).resolve()
    d = p if p.is_dir() else p.parent
    if (d / "exper.info").exists() and (d.parent / "proj.info").exists():
        return d.parent
    return d


def onedrive_root(path) -> str | None:
    """The OneDrive folder that contains `path`, or None."""
    p = str(Path(path).resolve() if Path(path).exists() else Path(path).absolute())
    low = p.replace("\\", "/").lower()
    for var in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        root = os.environ.get(var)
        if root:
            r = root.replace("\\", "/").lower().rstrip("/")
            if low == r or low.startswith(r + "/"):
                return root
    for part in Path(p).parts:
        if part.lower().startswith("onedrive"):
            return part
    return None


def local_fallback(name: str = "") -> Path:
    base = Path.home() / RESULTS
    return base / name if name else base


def safe_stem(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in Path(name).stem) or "spectrum"


def stamp() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}"


def results_folder(spectra=(), project_path=None, fixed=None,
                   allow_onedrive: bool = False) -> tuple[Path, str | None]:
    """Folder for the results of `spectra` and a note for the log (or None).

    fixed: a folder chosen by the user; used as it is.
    Otherwise: <data folder>/OpenEIS_results. Spectra from several folders
    share their common parent folder. Spectra without a source (demo data)
    use the project file's folder, else <home>/OpenEIS_results.
    """
    note = None
    if fixed:
        target = Path(fixed)
    else:
        dirs = sorted({s.meta.get("source_dir") for s in spectra if s.meta.get("source_dir")})
        if dirs:
            try:
                base = Path(os.path.commonpath(dirs)) if len(dirs) > 1 else Path(dirs[0])
            except ValueError:            # different drives
                base = Path(dirs[0])
            if len(base.parts) <= 1:      # common parent is a drive root
                base = Path(dirs[0])
            target = base / RESULTS
        elif project_path:
            target = Path(project_path).parent / RESULTS
        else:
            target = local_fallback()
    od = onedrive_root(target)
    if od and not allow_onedrive:
        name = target.parent.name if target.name == RESULTS else target.name
        new = local_fallback(name)
        note = (f"{target} is inside OneDrive ({od}); results were saved locally in {new} "
                "instead. Allow OneDrive folders in the report settings to change this.")
        target = new
    return target, note


# ------------------------------------------------------------------ files

def write_fit_outputs(folder, stem, spectrum, result, thickness_cm=None, area_cm2=None):
    """Write <stem>_params.csv and <stem>_data.csv and append to fit_summary.csv.

    Returns the list of files written.
    """
    from .circuits import ec_name
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    c = result.circuit
    rel = result.rel_err
    params = folder / f"{stem}_params.csv"
    with open(params, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value", "unit", "stderr", "rel_err_%", "status"])
        for n, u, v, e in zip(c.param_names, c.param_units, result.params, result.stderr):
            status = "fixed" if n in result.fixed else ("at bound" if n in result.at_bound else "")
            w.writerow([ec_name(n), f"{v:.6e}", u, "" if not np.isfinite(e) else f"{e:.4e}",
                        "" if not np.isfinite(rel[n]) else f"{rel[n]:.2f}", status])
        for r, d in c.rc_pairs(result.params).items():
            w.writerow([f"Ceff_{r}", f"{d['C_eff']:.6e}", "F", "", "", ""])
            w.writerow([f"{r}_fpeak", f"{d['f_peak']:.6e}", "Hz", "", "", ""])
            if area_cm2:
                w.writerow([f"{r}_Ceff_per_area", f"{d['C_eff'] / area_cm2:.6e}", "F/cm2",
                            "", "", ""])
        w.writerow([])
        w.writerow(["circuit", c.paper])
        w.writerow(["chi2", f"{result.chi2:.6e}"])
        w.writerow(["weighting", result.weighting])
        w.writerow(["method", result.method])
        if spectrum.T_C is not None:
            w.writerow(["T_C", spectrum.T_C])
        if thickness_cm and area_cm2:
            w.writerow(["thickness_cm", thickness_cm])
            w.writerow(["area_cm2", area_cm2])
        if spectrum.meta.get("source_file"):
            w.writerow(["source_file", spectrum.meta["source_file"]])

    data = folder / f"{stem}_data.csv"
    zf = c.impedance(result.params, spectrum.f)
    act = spectrum.mask.astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (spectrum.Z - zf) / np.abs(spectrum.Z)
    arr = np.column_stack([spectrum.f, spectrum.Z.real, spectrum.Z.imag, act,
                           zf.real, zf.imag, 100 * res.real, 100 * res.imag])
    np.savetxt(data, arr, delimiter=",", comments="", fmt="%.8e",
               header="freq_Hz,Zre_Ohm,Zim_Ohm,active,Zre_fit_Ohm,Zim_fit_Ohm,"
                      "res_re_%,res_im_%")

    summary = folder / "fit_summary.csv"
    new = not summary.exists()
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "spectrum", "T_C", "circuit", "method", "chi2",
                        "parameter", "value", "stderr", "rel_err_%", "status"])
        t = datetime.now().isoformat(timespec="seconds")
        for n, v, e in zip(c.param_names, result.params, result.stderr):
            status = "fixed" if n in result.fixed else ("at bound" if n in result.at_bound else "")
            w.writerow([t, spectrum.name, "" if spectrum.T_C is None else spectrum.T_C,
                        c.paper, result.method, f"{result.chi2:.4e}", ec_name(n), f"{v:.6e}",
                        "" if not np.isfinite(e) else f"{e:.4e}",
                        "" if not np.isfinite(rel[n]) else f"{rel[n]:.2f}", status])
    return [params, data, summary]
