"""Run the whole workflow on the synthetic series and save figures + tables.

    python examples/demo_report.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from openeis import arrhenius, compute_drt, fit_series, lin_kk, results_table
from openeis import plotting as P
from openeis.demo import AREA_CM2, CIRCUIT, THICK_CM, demo_series

out = Path("demo_output")
out.mkdir(exist_ok=True)

spectra = demo_series()
fits = fit_series(spectra, CIRCUIT)
df = results_table(spectra, fits, THICK_CM, AREA_CM2,
                   {"bulk": ["R1"], "gb": ["R2"], "total": ["R1", "R2"]})
df.to_csv(out / "series_results.csv", index=False)

s, r = spectra[1], fits[1]  # -50 C
kk = lin_kk(s.f, s.Z, add_capacitance=True)
drt = compute_drt(s.f, r.subtracted(["CPE3"]), lam=1e-2, weight_Z=s.Z)
print(r.table())
print(f"Lin-KK mean residual {kk.mean_residual_pct:.2f} %")
print(drt.peak_table())
P.fit_report_figure(s, r, kk, drt).savefig(out / "fit_report_m50C.png")

keep = df.T_C <= -30
sets = {"bulk": df.sigma_bulk_Scm[keep], "gb": df.sigma_gb_Scm[keep]}
afits = {k: arrhenius(df.T_C[keep], v) for k, v in sets.items()}
for k, a in afits.items():
    print(f"{k}: Ea = {a['Ea_eV']:.3f} ± {a['Ea_err_eV']:.3f} eV, sigma(25 C) = {a['sigma_ref']:.2e} S/cm")
fig, ax = plt.subplots(figsize=(5.5, 4.2))
P.arrhenius_plot(ax, df.T_C[keep].to_numpy(), sets, afits)
fig.savefig(out / "arrhenius.png")
print(f"Saved to {out.resolve()}")
