# OpenEIS

A free desktop program for electrochemical impedance analysis, written for
solid-electrolyte work (NASICON pellets, Na|SE|Na cells) but general enough
for any EIS data. It covers the everyday RelaxIS workflow and adds a few
things RelaxIS does not do.

![tabs](docs/screenshot_fit.png)

## Install on Windows

**Option A: build a stand-alone OpenEIS.exe (recommended).**
Install Python 3.12 from python.org (tick *Add python.exe to PATH*), unzip
this folder, double-click `build_windows.bat`. After a few minutes you get
`dist\OpenEIS\OpenEIS.exe` and a desktop shortcut. The `dist\OpenEIS`
folder runs on any Windows PC without Python.

**Option B: run from source.** Double-click `run_openeis.bat`. The first
start installs the dependencies into `.venv`; later starts are instant.

**Option C: let GitHub build it.** Push the folder to a GitHub repository.
The workflow in `.github/workflows/build.yml` runs the tests and builds the
Windows app; download *OpenEIS-windows* from the Actions tab.

Bio-Logic `.mpr` files need the optional package galvani
(`pip install galvani`), which is GPLv3+ and therefore not bundled. `.mpt`
exports work without it.

Linux / macOS: `pip install -r requirements-desktop.txt`, then
`python -m openeis.desktop`.

## What it does

| Tab | Functions |
|---|---|
| **Window** | Ribbon toolbar (Main, Data and Quality, Fitting, Fit Results, Plotting, Extras) with grouped icon buttons, a Spectra Explorer listing each spectrum's temperature, assigned model, fit status, points, frequency range and χ² (right-click for metadata, raw-data editing, model assignment, sorting), and tabs for each analysis. |
| **Data Explorer** | Several views at once: main plot in any of 13 representations, a second view (Bode by default), and live DRT and Lin-KK residuals that update while you browse the spectra. Single spectrum or overlay of the selection; 3D waterfall against spectrum number, temperature or any metadata variable. |
| **Starting values and checks** | Circle tool (three clicks on an arc give R, n, C or τ of a block, plus the series offset) and line tool (two clicks on the spur give the CPE n and Q). Live preview of the table values (a test fit without fitting). Parameter influence tester: every parameter raised and lowered, with an effect score against the noise. Monte-Carlo errors next to the bootstrap. |
| **Metadata and results** | Your own variables per spectrum (composition, sintering temperature, bias, ageing time…), typed or pasted from Excel or read from names. *Results* tab: any fitted parameter or derived value (σ, C_eff, f_peak) against temperature, 1000/T, spectrum number or a variable, with linear, quadratic, Arrhenius, VFT or power-law fits weighted by the fit errors. Each spectrum can carry its own circuit. |
| **Mott–Schottky** | Bias series (bias from MT-Lab files, a 'bias' variable or names like `_0.5V`, `_-200mV`): 1/C² against V from −1/(ωZ″) at one frequency or from a fitted element; carrier density, n/p type and flat-band potential. |
| **Automation** | Fit wizard (clean → choose the model by ranking → sequential fit → Arrhenius or ASR, one click). Watch folder: new files written by the instrument are imported, fitted and reported automatically. |
| **Import wizard and plugins** | Any column-based text file: header lines, separator, decimal comma, units, and the role of each column, remembered for the next file. Plugins (Python files in `<home>/OpenEIS/plugins`) add file readers and circuit elements. |
| **Exports** | PDF reports per fit, per series, for ASR and DC polarization; one-page HTML summary of all fits with embedded figures; Excel; CSV of parameters and fitted data; graph images (PNG, SVG, PDF, 600 dpi TIFF) with saved graph-style templates; circuit images. |
| **Spectra** (left panel) | Import Solartron **SMaRT native data files** (binary Exp*.dat; a SMaRT .exp set-up file opens its data file), **ModuLab XM projects** (proj.info folder, exper.info, binary *_0.data or the CSV export), ZPlot/ZView .z, Biologic .mpt/.mpr, Gamry .DTA, Excel, CSV/TXT (Autolab NOVA, Zahner, Ivium, PalmSense…), single files, folders, or drag and drop. Z′/Z″ or \|Z\|/phase columns, unicode headers, kΩ/MΩ, kHz/MHz and decimal commas are recognised; the Log shows the columns used. Multi-loop files are split. Temperatures read from names (`NZSP_25C`, `run_m20C`, `cell_298K`, or your own regular expression) and editable in the table. Pellet thickness and diameter. |
| **Range switches** | SMaRT and ModuLab files record the instrument's V/I ranges. Switches are marked on the plots and logged on import; one button deactivates the KK-inconsistent points just after a switch (seen at 100–150 kHz in every real file tested). |
| **Data & masking** | 13 representations: Nyquist (Ω or Ω cm²), Bode, Z′/Z″ vs f, σ′(f), ε′ and ε″, M″(f), M″ vs M′, C′(f), admittance. Overlay a temperature series on a sequential colour scale. Mask points by click, box, frequency range, inductive points, or automatically with the Lin-KK outlier filter. Masked points are kept and can be restored. |
| **KK & Z-HIT** | Lin-KK (Schönleber 2014) with automatic M, series capacitor for blocking electrodes. Z-HIT (Ehm 2000) rebuilding \|Z\| from the phase. Residual plots and verdict. |
| **Circuit fit** | Circuit language `R0-p(R1,CPE1)-p(R2,CPE2)-CPE3` with live schematic; any topology can be typed. 17 element types: R, C, L, CPE, W, Ws, Wo, generalised Warburgs Wsn/Won, spherical diffusion Wsph, Gerischer G, Voigt K, Zarc, Havriliak-Negami HN, Cole-Davidson CD, transmission lines TLM (blocking) and TLMq (faradaic). **Model library** of 64 circuits in 11 categories (solid electrolytes, symmetric cells, mixed conductors, batteries, porous/composite electrodes, fuel cells, corrosion, capacitors, dielectrics, semiconductors, building blocks), each with a schematic and the physical meaning of every element. Auto-fit without starting values (standard multistart or thorough differential evolution); ordinary or robust (soft-L1, Cauchy) least squares; editable value, bounds and fixed flags; refine; parameters stopped at a bound are flagged instead of shown with a false 0 % error. Covariance and bootstrap errors. Model suggestion: supported models (every parameter determined) first, then BIC. Effective capacitance (Brug), peak frequency and σ for every arc, with C_eff ranges for assigning bulk / GB / electrode. Fit all selected spectra from the current values. |
| **DRT** | Tikhonov DRT with non-negativity, choice of penalty, automatic λ (discrepancy principle), λ sweep, overlay of a temperature series, subtraction of fitted electrode elements first, peak table with R, τ, C_eff and σ. |
| **Series & Arrhenius** | Sequential batch fit seeded from the neighbouring temperature, or a global fit with parameters shared across the series. Results table, assignment of resistors to bulk / GB / total, Arrhenius (Eₐ ± error, σ at 25 °C) and VFT fits, any parameter against temperature, Excel export. |
| **Interface ASR** | Symmetric cells (Na\|NZSP\|Na): ASR of one interface = R_int·A/2 from the fit, with errors that include the parameter correlations. Interface arcs are picked by capacitance (≥ 1e-7 F/cm²) or by hand. ASR against ageing time (read from names such as `cell_12h`, `30min`, `day3`), elapsed file time, cycle number or temperature (weighted Arrhenius gives the interfacial Ea). PDF report and CSV. |
| **DC polarization** | Chronoamperometry from EC-Lab .mpt, Gamry .DTA, CSV/TXT or Excel. Ion-blocking electrodes: σₑ = I_ss·L/(ΔV·A), tₑ and t_ion against σ_total from EIS. Na electrodes: Bruce–Vincent t₊ with R₀ and R_ss taken from the fits before and after polarization. Steady state is checked by the drift over the last part of the run and by an exponential extrapolation. PDF report and CSV. |
| **PDF reports** | Written automatically after every fit or refinement (on by default; saved in an `OpenEIS_results` folder next to the data, see below), or on demand. Five pages: sample and data, model with annotated schematic, fit statistics (χ², AIC, BIC, dof), automatic assessment (KK, residual level vs noise, runs test for systematic misfit, poorly determined parameters, strongest correlation); Nyquist, Bode and residual plots; parameter table with σ, % error, bootstrap 95 % intervals and physical meaning; relaxation table with C_eff, f_peak, σ and likely origin (Irvine et al. 1990 capacitance ranges); correlation heat map; DRT compared with the fitted arcs; Lin-KK and Z-HIT; full refinement history with parameter changes. A **series report** adds the Arrhenius analysis, parameter tables and trends, and every spectrum with its fit. |
| **Themes** | View ▸ Theme: follow system, light or dark (Ctrl+Shift+D toggles). Dark plots use a separately validated colour palette; a one-click "Dark mode / Light mode" button sits at the top right of the window. In dark mode the plot panels stay white by default (View ▸ Theme ▸ White plot panels in dark mode, untick for dark plots). PDF reports are always printed on white. |
| **Simulator** | Spectrum from any circuit and values, any frequency range and density, optional noise; keep several models on one overlay plot; send a simulated spectrum to the project. |
| **Projects** | Everything (data, masks, temperatures, fits, settings) saved in one `.oeis` file. |

## Compared with RelaxIS 3

Based on RelaxIS's public feature list and manual. OpenEIS was written from the
published literature; no RelaxIS code was used or decompiled.

| RelaxIS feature | OpenEIS |
|---|---|
| Robust, customisable fitting; autofit without initial values | yes (multistart or differential evolution; ordinary, soft-L1, Cauchy losses; bounds; fixed values) |
| Initial values from shapes drawn in the spectrum; genetic algorithm | circle and line tools; differential evolution |
| Monte-Carlo parameter uncertainties | Monte Carlo and residual bootstrap |
| Parameter influence tester | yes |
| Import wizard for column-based text; native instrument formats | yes; Solartron SMaRT/ModuLab/ZView, Bio-Logic EC-Lab and MT-Lab, Gamry, Excel |
| Any number of spectra; metadata; raw-data editing | yes |
| Dielectric data, unknown geometry | permittivity, modulus, conductivity, capacitance representations; capacitance and admittance need no geometry |
| Different circuits for different spectra | yes (Model column of the Spectra Explorer) |
| Circuit screening | model ranking (supported models first, then BIC) |
| Impedance / admittance / capacitance views, Nyquist and Bode, several plots at once | 13 representations; Data Explorer with four views |
| Live DRT / KK while browsing | yes |
| Overlay and 3D overlay | yes |
| Template-based graph styles | graph-style templates (JSON) |
| Library of circuits | 64 circuits in 11 categories |
| Live preview, test fit | yes |
| Batch, global and multi-spectrum fits | sequential, batch and global fits |
| Fit wizard | yes (pellet, symmetric cell, dielectric) |
| Parameters with metadata-based models in a global fit | not yet (fit, then fit the trend in the Results tab) |
| Result preview against metadata, Arrhenius, VFT | yes, plus linear, quadratic and power law, weighted by fit errors |
| Mott–Schottky | yes |
| RelaxIS Remote (autonomous evaluation) | watch folder |
| SDK, plugins, code editor, WCF link | Python plugins for readers and elements; the engine is a Python library you can call from scripts. No built-in code editor or WCF link. |
| DRT, Lin-KK, Z-HIT, residuals | yes |
| Simulator with several models, noise, export to data | yes |
| Exports; HTML reports | Excel, CSV, PDF, HTML, images |

## Scripting

```python
from openeis import read_file, fit, lin_kk, compute_drt, select_lambda, rank_models

s = read_file("NZSP_m40C.mpt")[0]
print(lin_kk(s.f, s.Z, add_capacitance=True).mean_residual_pct)

r = fit("R0-p(R1,CPE1)-p(R2,CPE2)-CPE3", s.f, s.Z)        # auto-fit
print(r.table())

Zc = r.subtracted(["CPE3"])                               # remove electrode spur
lam, *_ = select_lambda(s.f, Zc, weight_Z=s.Z)
print(compute_drt(s.f, Zc, lam=lam, weight_Z=s.Z).peak_table())

df, fits = rank_models(s.f, s.Z)                          # which circuit?
print(df[["circuit", "ΔBIC", "max err %"]])
```

`examples/demo_report.py` runs a whole temperature series. Tests:
`python -m pytest tests` (parameter recovery on synthetic NASICON
spectra, Eₐ recovery, readers, KK filter, global fit, bootstrap, projects). Tests that need real
SMaRT, ModuLab or MT-Lab files are skipped: those files are not distributed.

The older browser interface is still included: `pip install streamlit`, then
`python -m openeis`.

## Validation on synthetic NZSP spectra (0.3 % noise, 7 MHz – 0.1 Hz)

| Quantity | True | Recovered |
|---|---|---|
| Bulk Eₐ (−60 to −30 °C) | 0.280 eV | 0.279 ± 0.002 eV |
| GB Eₐ | 0.380 eV | 0.380 ± 0.0004 eV |
| R_bulk, R_gb at −50 °C | 1857, 4579 Ω | within 1 % |
| Electrode n, global fit | 0.880 | 0.880 |
| DRT R_pol at −50 °C | 6436 Ω | 6410–6436 Ω |
| Best model by BIC | 3-arc circuit | 3-arc circuit (ΔBIC 12 to the next) |

## Where results are saved

Every report and results file goes into an `OpenEIS_results` folder inside the folder the data came from:

```
sm_eis_series\
    NaNZSPNa_0h.csv
    NaNZSPNa_12h.csv
    OpenEIS_results\
        NaNZSPNa_0h_20261101-143000_auto-fit.pdf
        NaNZSPNa_0h_20261101-143000_auto-fit_params.csv   (parameters, errors, C_eff, f_peak)
        NaNZSPNa_0h_20261101-143000_auto-fit_data.csv     (data, fit, residuals)
        fit_summary.csv                                    (every fit, appended)
        interface_ASR_....pdf / .csv
        series_report_....pdf
```

ModuLab experiments save to the project folder. The fit tab can switch to one fixed folder instead and has an *Open results folder* button. Folders synchronised by OneDrive are not written to unless *Allow saving inside OneDrive folders* is ticked; results then go to `C:\Users\<you>\OpenEIS_results\<data folder name>` and the log says so.

## Things to know

* Above about −20 °C the NZSP bulk arc moves past 7 MHz; R1 then shows a
  large error. Drop those temperatures from the bulk Arrhenius fit or use
  `R0-p(R1,CPE1)-CPE2` with R0 as the bulk resistance.
* R0 in a blocking-electrode pellet is often poorly determined.
* The DRT of blocking-electrode data needs the electrode CPE subtracted
  first (ticked by default once a fit exists). Automatic λ picks the
  smoothest DRT consistent with the noise; keep only peaks that survive the
  λ sweep.
* Z-HIT is an approximation: 0.5–1 % residuals are normal.
* Lin-KK runs with and without a series capacitor and keeps the better one.
  The old rule (capacitor only if the low-frequency phase exceeds 60°)
  falsely flagged the SMaRT spectra, whose spur ends at 55°, as drifting.
* Solartron SMaRT and ModuLab keep data in their own project databases. Export
  the sweep as text/CSV or as a ZView .z file and import that. If an export
  is not recognised, the Log says which columns were assumed; send the file
  and a reader can be added.
* Every library model was simulated with random parameters and 0.2 % noise
  and auto-fitted back (192 of 192 fits reached the noise level).

## Lessons taken from real data and from the SciPy 1.0 paper

Real Solartron data (6 ModuLab spectra, 2 SMaRT spectra) changed the engine:
range-switch detection, the automatic KK capacitor choice, at-bound flags,
support-first model ranking, early stopping of the escalated search, and
DRT peak picking that is not swamped by an electrode spur.

From Virtanen et al., *SciPy 1.0*, Nat. Methods 17, 261 (2020): robust
least-squares losses, differential evolution as a thorough global search,
a structured (column-grouped) Jacobian for global fits (14 spectra: 0.8 s
instead of 1.7 s dense or 29 s with a sparse iterative solver), the
Shapiro–Wilk residual test in reports, and a benchmark suite:
`python -m openeis.benchmark` simulates and refits every library model
(64/64 reach the noise level).

## Screenshots and example reports

All figures in `docs/` were made with synthetic data.

## Licence

MIT, see `LICENSE`. The bundled Plus Jakarta Sans font is under the SIL Open
Font License (`openeis/desktop/fonts/OFL.txt`). RelaxIS is a product of its
owner; OpenEIS is independent and not affiliated with it.
