"""Fit diagnostics: bootstrap errors, model ranking, simultaneous (global) fits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .circuits import CANDIDATES, Circuit
from .fitting import LN10, FitResult, default_bounds, fit


# ------------------------------------------------------------------ bootstrap

def bootstrap(result: FitResult, n: int = 100, seed: int = 0, progress=None) -> dict:
    """Residual bootstrap of a fit.

    The weighted residuals of the best fit are resampled (real and imaginary
    parts of a point kept together), added back to the model, and the
    circuit is refitted from the best parameters. The spread of the refits is
    a model-agnostic error that does not assume a linear model, unlike the
    covariance errors. Returns {'std', 'p2.5', 'p97.5', 'samples'}.
    """
    rng = np.random.default_rng(seed)
    f, Z = result.f, result.Z
    Zm = result.model()
    w = 1.0 / np.abs(Z) if result.weighting == "modulus" else np.full(Z.size, 1 / np.max(np.abs(Z)))
    res = (Z - Zm) * w
    samples = []
    for i in range(n):
        idx = rng.integers(0, Z.size, Z.size)
        Zb = Zm + res[idx] / w
        try:
            rb = fit(result.circuit, f, Zb, p0=result.params, weighting=result.weighting,
                     fixed=result.fixed, global_search=False)
            samples.append(rb.params)
        except Exception:
            pass
        if progress:
            progress(i + 1, n)
    S = np.array(samples)
    return {
        "std": S.std(axis=0, ddof=1),
        "p2.5": np.percentile(S, 2.5, axis=0),
        "p97.5": np.percentile(S, 97.5, axis=0),
        "samples": S,
    }


# ------------------------------------------------------------------ model ranking

def information_criteria(r: FitResult) -> dict:
    m = 2 * r.f.size
    k = r.circuit.n_params - len(r.fixed)
    ssr = r.chi2 * max(m - k, 1)
    aic = m * np.log(ssr / m) + 2 * k
    aicc = aic + 2 * k * (k + 1) / max(m - k - 1, 1)
    bic = m * np.log(ssr / m) + k * np.log(m)
    return {"k": k, "SSR": ssr, "AIC": aic, "AICc": aicc, "BIC": bic}


def rank_models(f, Z, circuits=None, weighting="modulus", progress=None, max_err=50.0,
                **fit_kw):
    """Fit candidate circuits and rank them.

    A model is 'supported' when every free parameter is determined: none stopped
    at a bound and all relative errors below `max_err` %. Supported models are
    ranked first, then by BIC (lower is better; a difference above ~10 is
    decisive). Ranking by BIC alone favours circuits whose extra elements
    collapse onto a bound (R -> 0, n -> 1); on real data that happened for most
    spectra tested, so the support test comes first.
    Returns (DataFrame, {circuit: FitResult}).
    """
    circuits = circuits or CANDIDATES
    rows, fits = [], {}
    for i, c in enumerate(circuits):
        try:
            r = fit(c, f, Z, weighting=weighting, **fit_kw)
        except Exception as exc:  # noqa: BLE001
            rows.append({"circuit": c, "error": str(exc)})
            continue
        ic = information_criteria(r)
        errs = [e for n, e in r.rel_err.items() if n not in r.fixed and n not in r.at_bound]
        worst = float(np.nanmax(errs)) if errs else 0.0
        supported = not r.at_bound and np.isfinite(worst) and worst < max_err
        rows.append({"circuit": c, "supported": bool(supported), "chi2": r.chi2, **ic,
                     "max err %": worst, "at bound": ", ".join(r.at_bound)})
        fits[c] = r
        if progress:
            progress(i + 1, len(circuits))
    df = pd.DataFrame(rows)
    if "BIC" in df:
        df["ΔBIC"] = df["BIC"] - df["BIC"].min()
        df = df.sort_values(["supported", "BIC"], ascending=[False, True]).reset_index(drop=True)
    return df, fits


# ------------------------------------------------------------------ global fit

def global_fit(spectra, circuit, shared: list[str], weighting="modulus", fixed=None,
               initial: list[FitResult] | None = None) -> list[FitResult]:
    """Fit several spectra at once with some parameters common to all.

    Typical use: one electrode CPE exponent n for a whole temperature series,
    or one geometric capacitance. Sharing well-chosen parameters reduces the
    correlation between the remaining ones.

    initial: individual fits used as starting values (fitted if None).
    Returns one FitResult per spectrum; shared parameters carry the global
    value and error.
    """
    from .series import fit_series

    if isinstance(circuit, str):
        circuit = Circuit(circuit)
    fixed = dict(fixed or {})
    names = circuit.param_names
    bad = set(shared) - set(names)
    if bad:
        raise ValueError(f"Unknown shared parameters: {sorted(bad)}")
    if initial is None:
        initial = fit_series(spectra, circuit, weighting=weighting, fixed=fixed)
    ns, k = len(spectra), circuit.n_params
    is_shared = np.array([n in shared and n not in fixed for n in names])
    is_local = np.array([n not in shared and n not in fixed for n in names])
    fixed_vec = np.array([np.log10(fixed[n]) if n in fixed else 0.0 for n in names])

    P0 = np.log10(np.array([r.params for r in initial]))
    x_sh = np.median(P0[:, is_shared], axis=0)
    x_lo = P0[:, is_local].ravel()
    x0 = np.concatenate([x_sh, x_lo])

    lbs, ubs = [], []
    for s in spectra:
        b = default_bounds(circuit, s.Z)
        lbs.append(np.log10([v[0] for v in b]))
        ubs.append(np.log10([v[1] for v in b]))
    lb_all, ub_all = np.min(lbs, axis=0), np.max(ubs, axis=0)
    lb = np.concatenate([lb_all[is_shared]] + [lbs[i][is_local] for i in range(ns)])
    ub = np.concatenate([ub_all[is_shared]] + [ubs[i][is_local] for i in range(ns)])
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)

    n_sh, n_lo = int(is_shared.sum()), int(is_local.sum())
    wts = [1 / np.abs(s.Z) if weighting == "modulus" else np.full(s.Z.size, 1 / np.max(np.abs(s.Z)))
           for s in spectra]

    def unpack(x):
        out = np.tile(fixed_vec, (ns, 1))
        out[:, is_shared] = x[:n_sh]
        out[:, is_local] = x[n_sh:].reshape(ns, n_lo)
        return out

    def resid(x):
        P = 10 ** unpack(x)
        parts = []
        for i, s in enumerate(spectra):
            d = (circuit.impedance(P[i], s.f) - s.Z) * wts[i]
            parts += [d.real, d.imag]
        return np.concatenate(parts)

    # Block-structured Jacobian (column grouping, as in SciPy's jac_sparsity):
    # spectrum i depends only on the shared parameters and its own local
    # block, so local parameter l of every spectrum can be perturbed in the
    # same evaluation. One Jacobian then costs n_sh + n_lo residual
    # evaluations instead of n_sh + ns*n_lo, and stays dense so the fast
    # exact trust-region solver can be used.
    row_slices, r0 = [], 0
    for sp in spectra:
        row_slices.append(slice(r0, r0 + 2 * sp.f.size))
        r0 += 2 * sp.f.size

    def jac(x):
        f0 = resid(x)
        J = np.zeros((f0.size, x.size))
        h = 1e-7 * np.maximum(1.0, np.abs(x))
        for j in range(n_sh):
            xp = x.copy()
            xp[j] += h[j]
            J[:, j] = (resid(xp) - f0) / h[j]
        for l in range(n_lo):
            xp = x.copy()
            cols = [n_sh + i * n_lo + l for i in range(ns)]
            xp[cols] += h[cols]
            d = resid(xp) - f0
            for i, c in enumerate(cols):
                J[row_slices[i], c] = d[row_slices[i]] / h[c]
        return J

    ls = least_squares(resid, x0, jac=jac, bounds=(lb, ub), method="trf", x_scale="jac",
                       xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=20000)
    m = ls.fun.size
    dof = max(m - x0.size, 1)
    chi2_all = float(np.sum(ls.fun ** 2)) / dof
    cov = np.linalg.pinv(ls.jac.T @ ls.jac) * chi2_all
    sx = np.sqrt(np.clip(np.diag(cov), 0, None))
    P = 10 ** unpack(ls.x)

    results = []
    for i, s in enumerate(spectra):
        se = np.zeros(k)
        se[is_shared] = P[i, is_shared] * LN10 * sx[:n_sh]
        se[is_local] = P[i, is_local] * LN10 * sx[n_sh + i * n_lo: n_sh + (i + 1) * n_lo]
        d = (circuit.impedance(P[i], s.f) - s.Z) * wts[i]
        chi2 = float(np.sum(d.real ** 2 + d.imag ** 2)) / max(2 * s.f.size - n_lo, 1)
        results.append(FitResult(circuit=circuit, params=P[i], stderr=se, f=s.f, Z=s.Z,
                                 chi2=chi2, weighting=weighting, success=bool(ls.success),
                                 message="global fit; shared: " + ", ".join(shared),
                                 fixed=fixed, method="global fit"))
    return results


# ------------------------------------------------------------------ Monte Carlo

def noise_level(result: FitResult) -> float:
    """Relative noise per real/imaginary component estimated from the fit residuals."""
    d = (result.Z - result.model()) / np.abs(result.Z)
    dof = max(1, 2 * result.Z.size - len(result.params) + len(result.fixed))
    return float(np.sqrt((np.sum(d.real ** 2) + np.sum(d.imag ** 2)) / dof))


def monte_carlo(result: FitResult, n: int = 100, noise: float | None = None, seed: int = 0,
                progress=None) -> dict:
    """Monte-Carlo parameter uncertainties.

    Synthetic spectra are made from the fitted model plus normally
    distributed noise of relative size `noise` on each component (default:
    the level seen in the residuals) and refitted. Unlike the bootstrap this
    assumes white noise, so it does not pick up systematic misfit.
    Returns {'std', 'p2.5', 'p97.5', 'samples', 'noise'}.
    """
    rng = np.random.default_rng(seed)
    noise = noise_level(result) if noise is None else float(noise)
    Zm = result.model()
    samples = []
    for i in range(n):
        Zs = Zm + noise * np.abs(Zm) * (rng.standard_normal(Zm.size)
                                         + 1j * rng.standard_normal(Zm.size))
        try:
            r = fit(result.circuit, result.f, Zs, p0=result.params, weighting=result.weighting,
                    fixed=result.fixed, global_search=False)
            samples.append(r.params)
        except Exception:  # noqa: BLE001
            pass
        if progress:
            progress(i + 1, n)
    S = np.array(samples)
    return {"std": S.std(axis=0, ddof=1), "p2.5": np.percentile(S, 2.5, axis=0),
            "p97.5": np.percentile(S, 97.5, axis=0), "samples": S, "noise": noise}


# ------------------------------------------------------------------ parameter influence

def influence(result: FitResult, rel: float = 0.2, f=None) -> list[dict]:
    """How strongly each parameter shapes the fitted spectrum.

    Each parameter is changed by a factor (1 ± rel) (exponents n, a, b by
    ± rel/4 absolute, clipped to [0.05, 1]) with the others kept. Returns one
    dict per parameter, sorted by influence: name, value, the spectra for the
    two changes, and 'effect' = mean relative change of Z divided by the
    residual noise (above ~1 the data can see the parameter).
    """
    c = result.circuit
    f = result.f if f is None else np.asarray(f, float)
    Z0 = c.impedance(result.params, f)
    noise = max(noise_level(result), 1e-6)
    out = []
    for i, (name, kind) in enumerate(zip(c.param_names, c.param_kinds)):
        pl, pm = np.array(result.params, float), np.array(result.params, float)
        if kind in ("n", "b"):
            pl[i] = min(1.0, pl[i] + rel / 4)
            pm[i] = max(0.05, pm[i] - rel / 4)
        else:
            pl[i] *= 1 + rel
            pm[i] *= 1 - rel
        Zp, Zn = c.impedance(pl, f), c.impedance(pm, f)
        eff = 0.5 * (np.mean(np.abs(Zp - Z0) / np.abs(Z0)) + np.mean(np.abs(Zn - Z0) / np.abs(Z0)))
        out.append({"name": name, "value": float(result.params[i]), "Z_plus": Zp, "Z_minus": Zn,
                    "f": f, "effect": float(eff / noise), "fixed": name in result.fixed})
    return sorted(out, key=lambda d: -d["effect"])
