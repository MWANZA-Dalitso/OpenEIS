"""Data-validity analysis of one spectrum (Lin-KK and Z-HIT) as a reusable unit.

The desktop KK tab, its export and the tests all go through `run_validity`, so the
plot, the numbers on screen and the exported report come from the same call with
the same settings, on the same frequencies and the same active mask.

Sign convention: Z is complex with the measured sign (capacitive Z'' < 0). Plots
show -Z''; nothing here or in kk.py changes the sign of the data.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .kk import KKResult, lin_kk, zhit


def spectrum_key(spectrum) -> tuple:
    """Identity of a spectrum *and* its mask: (name, hash of f, Z and mask)."""
    h = hashlib.sha1()
    for arr in (np.asarray(spectrum.f, float), np.asarray(spectrum.Z, complex),
                np.asarray(spectrum.mask, bool)):
        h.update(np.ascontiguousarray(arr).tobytes())
    return spectrum.name, h.hexdigest()


@dataclass
class ValidityResult:
    name: str
    key: tuple
    f: np.ndarray                 # active frequencies, Hz, as measured
    Z: np.ndarray                 # active impedance, Ohm, measured sign
    kk: KKResult
    zh: object
    settings: dict
    n_total: int
    n_active: int
    source_file: str = ""
    T_C: float | None = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def verdict(self) -> str:
        return "consistent" if self.kk.mean_residual_pct < 1 else "check for drift"

    def summary_lines(self) -> list[str]:
        k, z = self.kk, self.zh
        return [
            f"Lin-KK: {self.verdict}",
            f"  mean |residual| {k.mean_residual_pct:.3f} %",
            f"  max |residual|  {k.max_residual_pct:.3f} %",
            f"  RC elements M = {k.M}, μ = {k.mu:.3f}",
            f"  pseudo-χ² = {k.pseudo_chi2:.3e}",
            f"  series C: {'yes' if k.capacitor else 'no'}",
            "",
            "Z-HIT",
            f"  mean |Δ|Z|| {z.mean_residual_pct:.3f} %",
            f"  max |Δ|Z||  {z.max_residual_pct:.3f} %",
        ]


def run_validity(spectrum, mu: float = 0.85, add_capacitance="auto",
                 phase_noise_deg: float = 0.0) -> ValidityResult:
    """Lin-KK and Z-HIT on the active points of `spectrum` (its mask is respected)."""
    key = spectrum_key(spectrum)
    a = spectrum.active()
    if a.f.size < 8:
        raise ValueError(f"{spectrum.name}: at least 8 active points are needed")
    f = np.array(a.f, float, copy=True)
    Z = np.array(a.Z, complex, copy=True)
    kk = lin_kk(f, Z, c=mu, add_capacitance=add_capacitance)
    zh = zhit(f, Z, phase_noise_deg=phase_noise_deg)
    return ValidityResult(
        name=spectrum.name, key=key, f=f, Z=Z, kk=kk, zh=zh,
        settings={"mu": float(mu), "add_capacitance": add_capacitance,
                  "phase_noise_deg": float(phase_noise_deg)},
        n_total=int(spectrum.f.size), n_active=int(f.size),
        source_file=str(spectrum.meta.get("source_file", "")), T_C=spectrum.T_C)


def write_validity_csv(path, res: ValidityResult) -> None:
    """Data, Lin-KK fit and residuals, with a header identifying the spectrum."""
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["# OpenEIS Lin-KK / Z-HIT result"])
        for k, v in (("spectrum", res.name), ("source_file", res.source_file),
                     ("T_C", "" if res.T_C is None else res.T_C),
                     ("active_points", f"{res.n_active} of {res.n_total}"),
                     ("mask_id", res.key[1][:12]), ("created", res.created),
                     ("mu", res.settings["mu"]),
                     ("series_C_setting", res.settings["add_capacitance"]),
                     ("series_C_used", res.kk.capacitor), ("M", res.kk.M),
                     ("mu_final", f"{res.kk.mu:.6f}"),
                     ("mean_residual_pct", f"{res.kk.mean_residual_pct:.6f}"),
                     ("max_residual_pct", f"{res.kk.max_residual_pct:.6f}"),
                     ("pseudo_chi2", f"{res.kk.pseudo_chi2:.6e}"),
                     ("zhit_mean_residual_pct", f"{res.zh.mean_residual_pct:.6f}"),
                     ("verdict", res.verdict),
                     ("sign_convention", "Zim as measured (capacitive < 0)")):
            w.writerow([f"# {k}", v])
        w.writerow(["freq_Hz", "Zre_Ohm", "Zim_Ohm", "Zre_KK_Ohm", "Zim_KK_Ohm",
                    "res_re_pct", "res_im_pct", "absZ_ZHIT_Ohm", "res_ZHIT_pct"])
        for i in range(res.f.size):
            w.writerow([f"{res.f[i]:.8e}", f"{res.Z.real[i]:.8e}", f"{res.Z.imag[i]:.8e}",
                        f"{res.kk.Z_fit.real[i]:.8e}", f"{res.kk.Z_fit.imag[i]:.8e}",
                        f"{100 * res.kk.res_real[i]:.6f}", f"{100 * res.kk.res_imag[i]:.6f}",
                        f"{res.zh.mod_rec[i]:.8e}", f"{100 * res.zh.res_mod[i]:.6f}"])
