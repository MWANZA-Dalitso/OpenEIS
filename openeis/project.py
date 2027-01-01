"""Project files (.oeis): spectra, masks, temperatures, fits and settings.

Stored as gzip-compressed JSON so a project is a single portable file that
is still readable without OpenEIS (gunzip, then any JSON viewer).
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field

import numpy as np

from .circuits import Circuit
from .fitting import FitResult
from .readers import Spectrum

FORMAT_VERSION = 1


@dataclass
class Project:
    spectra: list = field(default_factory=list)          # list[Spectrum]
    fits: dict = field(default_factory=dict)             # name -> FitResult
    history: dict = field(default_factory=dict)          # name -> list of fit records
    settings: dict = field(default_factory=lambda: {
        "thickness_mm": 1.0, "diameter_mm": 10.0, "weighting": "modulus",
        "circuit": "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3"})

    def spectrum(self, name):
        return next((s for s in self.spectra if s.name == name), None)

    def unique_name(self, name):
        names = {s.name for s in self.spectra}
        if name not in names:
            return name
        i = 2
        while f"{name} ({i})" in names:
            i += 1
        return f"{name} ({i})"

    def add(self, spectra):
        for s in spectra:
            s.name = self.unique_name(s.name)
            self.spectra.append(s)

    def remove(self, name):
        self.spectra = [s for s in self.spectra if s.name != name]
        self.fits.pop(name, None)
        self.history.pop(name, None)
        self.settings.setdefault("models", {}).pop(name, None)

    # each spectrum can have its own equivalent circuit ("model")
    def model_of(self, name):
        """The circuit assigned to a spectrum, else that of its fit, else None."""
        m = self.settings.setdefault("models", {}).get(name)
        if m:
            return m
        r = self.fits.get(name)
        return r.circuit.string if r is not None else None

    def assign_model(self, names, circuit: str):
        models = self.settings.setdefault("models", {})
        for n in names:
            models[n] = circuit

    def rename(self, old, new):
        for d in (self.fits, self.history, self.settings.setdefault("models", {})):
            if old in d:
                d[new] = d.pop(old)

    def variables(self):
        """Names of the user metadata variables used by any spectrum."""
        out = []
        for s in self.spectra:
            for k in s.meta.get("vars", {}):
                if k not in out:
                    out.append(k)
        return out

    def record(self, name, result, action=None):
        """Store a fit as current and append it to the refinement history."""
        from datetime import datetime

        self.fits[name] = result
        self.history.setdefault(name, []).append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "action": action or result.method or "fit",
            "circuit": result.circuit.string,
            "chi2": float(result.chi2),
            "params": [float(v) for v in result.params],
            "n_points": int(result.f.size),
            "fixed": sorted(result.fixed),
        })

    @property
    def thickness_cm(self):
        return self.settings["thickness_mm"] / 10

    @property
    def area_cm2(self):
        return np.pi * (self.settings["diameter_mm"] / 20) ** 2


def _spec_to_dict(s: Spectrum):
    return {"name": s.name, "T_C": s.T_C, "f": s.f.tolist(), "Zre": s.Z.real.tolist(),
            "Zim": s.Z.imag.tolist(), "mask": s.mask.astype(int).tolist(),
            "meta": {k: v for k, v in s.meta.items() if isinstance(v, (str, int, float, list, dict))}}


def _fit_to_dict(r: FitResult):
    return {"circuit": r.circuit.string, "params": r.params.tolist(),
            "stderr": np.nan_to_num(r.stderr).tolist(), "chi2": r.chi2,
            "weighting": r.weighting, "fixed": r.fixed, "message": r.message,
            "method": r.method, "nfev": r.nfev, "loss": r.loss,
            "corr": None if r.corr is None else np.nan_to_num(r.corr, nan=9.0).tolist(),
            "f": r.f.tolist(), "Zre": r.Z.real.tolist(), "Zim": r.Z.imag.tolist()}


def save(project: Project, path):
    data = {"format": "openeis-project", "version": FORMAT_VERSION,
            "settings": project.settings,
            "spectra": [_spec_to_dict(s) for s in project.spectra],
            "fits": {k: _fit_to_dict(v) for k, v in project.fits.items() if v is not None},
            "history": project.history}
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(data, fh)


def load(path) -> Project:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("format") != "openeis-project":
        raise ValueError("Not an OpenEIS project file")
    pr = Project()
    pr.settings.update(data.get("settings", {}))
    for d in data["spectra"]:
        pr.spectra.append(Spectrum(d["name"], np.array(d["f"]),
                                   np.array(d["Zre"]) + 1j * np.array(d["Zim"]),
                                   d.get("T_C"), d.get("meta", {}),
                                   np.array(d["mask"], bool)))
    pr.history = data.get("history", {})
    for name, d in data.get("fits", {}).items():
        pr.fits[name] = FitResult(
            circuit=Circuit(d["circuit"]), params=np.array(d["params"]),
            stderr=np.array(d["stderr"]), f=np.array(d["f"]),
            Z=np.array(d["Zre"]) + 1j * np.array(d["Zim"]), chi2=d["chi2"],
            weighting=d["weighting"], success=True, message=d.get("message", ""),
            fixed=d.get("fixed", {}), method=d.get("method", ""), nfev=d.get("nfev", 0),
            loss=d.get("loss", "linear"),
            corr=None if d.get("corr") is None else
            np.where(np.array(d["corr"]) == 9.0, np.nan, np.array(d["corr"])))
    return pr
