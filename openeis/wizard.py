"""Fit wizard: one-call evaluation of a conductivity (or symmetric-cell) series.

Steps
1. Data quality: inductive points and range-switch artefacts are masked,
   then Lin-KK removes isolated bad points (optional).
2. Model choice: candidate circuits for the sample type are ranked on a
   reference spectrum (the one in the middle of the temperature range);
   the best supported model is used for the whole series unless a circuit
   is given.
3. Sequential fit of every spectrum with that model, poor fits redone with
   the global search.
4. Evaluation: conductivities and Arrhenius fits (pellet), or interfacial
   ASR (symmetric cell).
"""
from __future__ import annotations

import numpy as np

from .analysis import rank_models
from .kk import kk_filter, lin_kk, range_artifacts
from .series import arrhenius, fit_series, results_table

SAMPLE_TYPES = {
    "pellet": ("Pellet with ion-blocking electrodes (Au, Pt, Ag)", [
        "R0-p(R1,CPE1)-CPE3",
        "p(R1,CPE1)-p(R2,CPE2)-CPE3",
        "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3",
        "p(R1,C1)-p(R2,CPE2)-CPE3",
        "R0-Zarc1-Zarc2-CPE3",
        "p(R1-p(R2,CPE2),C1)-CPE3",
    ]),
    "symmetric": ("Symmetric cell with non-blocking electrodes (Na|SE|Na, Li|SE|Li)", [
        "R0-p(R1,CPE1)",
        "R0-p(R1,CPE1)-p(R2,CPE2)",
        "R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)",
        "L0-R0-p(R1,CPE1)-p(R2,CPE2)",
        "R0-p(R1,CPE1)-p(R2,CPE2)-Ws3",
    ]),
    "dielectric": ("Dielectric / insulating sample", [
        "p(R1,C1)",
        "p(R1,CPE1)",
        "p(R1,CPE1,C1)",
        "p(R1,C1)-p(R2,CPE2)",
        "HN1",
    ]),
}


def clean(spectrum, kk=True):
    """Mask inductive points, range-switch artefacts and KK outliers. Returns notes."""
    notes = []
    ind = spectrum.Z.imag > 0
    if ind.any() and ind.sum() < 0.3 * spectrum.f.size:
        spectrum.mask &= ~ind
        notes.append(f"{int(ind.sum())} inductive points masked")
    rc = spectrum.meta.get("range_changes_Hz")
    if rc:
        a = spectrum.active()
        bad = range_artifacts(a.f, a.Z, rc)
        if np.any(bad):
            bad_f = set(np.round(a.f[bad], 9))
            m = np.array([round(x, 9) in bad_f for x in spectrum.f])
            spectrum.mask &= ~m
            notes.append(f"{int(m.sum())} range-switch points masked")
    if kk and spectrum.n_active > 12:
        a = spectrum.active()
        try:
            out = np.asarray(kk_filter(a.f, a.Z), bool)
        except Exception:  # noqa: BLE001
            out = None
        if out is not None and out.sum() and out.sum() < 0.1 * a.f.size:
            bad_f = set(np.round(a.f[out], 9))
            m = np.array([round(x, 9) in bad_f for x in spectrum.f])
            spectrum.mask &= ~m
            notes.append(f"{int(m.sum())} KK outliers masked")
    return notes


def run(spectra, sample_type="pellet", circuit=None, thickness_cm=0.1, area_cm2=0.785,
        kk=True, weighting="modulus", progress=None) -> dict:
    """Run the whole evaluation. Spectra masks are modified in place."""
    log = []
    if not spectra:
        raise ValueError("No spectra")
    for s in spectra:
        n = clean(s, kk)
        if n:
            log.append(f"{s.name}: " + "; ".join(n))
    order = sorted(range(len(spectra)), key=lambda i: (spectra[i].T_C is None, spectra[i].T_C or 0))
    ref = spectra[order[len(order) // 2]]
    ranking = None
    if circuit is None:
        cands = SAMPLE_TYPES[sample_type][1]
        a = ref.active()
        ranking, _ = rank_models(a.f, a.Z, cands, weighting)
        good = ranking[ranking["supported"]] if "supported" in ranking else ranking
        circuit = (good if len(good) else ranking)["circuit"].iloc[0]
        log.append(f"Model chosen on {ref.name}: {circuit}")
    work = [s.active() for s in spectra]
    fits = fit_series(work, circuit, weighting=weighting, progress=progress)
    kk_res = []
    for s in work:
        try:
            kk_res.append(lin_kk(s.f, s.Z).mean_residual_pct)
        except Exception:  # noqa: BLE001
            kk_res.append(np.nan)
    out = {"circuit": circuit, "fits": dict(zip([s.name for s in spectra], fits)),
           "ranking": ranking, "log": log, "reference": ref.name, "kk_pct": kk_res}
    if sample_type == "symmetric":
        from .interface import asr_table

        out["asr"] = asr_table(spectra, fits, area_cm2, thickness_cm=thickness_cm)
    else:
        res = fits[0].circuit.resistors()
        body = res[1:] if res and res[0] == "R0" else res
        assign = {"total": body[:2]}
        if len(body) >= 2:
            assign["bulk"], assign["gb"] = body[:1], body[1:2]
        df = results_table(spectra, fits, thickness_cm, area_cm2, assign)
        out["table"], out["assign"] = df, assign
        if df["T_C"].notna().sum() >= 2:
            arr = {}
            for lab in assign:
                try:
                    arr[lab] = arrhenius(df["T_C"], df[f"sigma_{lab}_Scm"])
                except ValueError:
                    pass
            out["arrhenius"] = arr
    return out
