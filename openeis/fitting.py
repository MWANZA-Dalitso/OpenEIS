"""Complex non-linear least-squares fitting of equivalent circuits.

All parameters are positive, so the optimiser works on log10(parameter).
That keeps values spanning 1e-12 F to 1e6 Ohm on a common scale and
removes the need for good starting values in most cases.

`fit(..., p0=None)` is the one-click "auto-fit": a quasi-random (Sobol)
screen of the whole bounded parameter space, short trust-region fits from
the best candidates, and a full fit from the winner.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from .circuits import Circuit

LN10 = np.log(10.0)


def default_bounds(circuit: Circuit, Z) -> list[tuple[float, float]]:
    """Wide physical bounds, scaled to the magnitude of the data."""
    zmax = float(np.max(np.abs(Z)))
    zmin = float(np.min(np.abs(Z)))
    table = {
        # lower R bound from the smallest |Z|: with a blocking-electrode spur
        # |Z|max can be 1e6 times larger than the series resistance
        "R": (1e-6 * zmin, 100 * zmax),
        "C": (1e-15, 1.0),
        "Q": (1e-15, 1.0),
        "L": (1e-13, 1e-2),
        "n": (0.3, 1.0),
        "b": (0.2, 1.0),
        "tau": (1e-10, 1e6),
    }
    return [table[k] for k in circuit.param_kinds]


def _weights(Z, weighting):
    if weighting == "modulus":
        return 1.0 / np.abs(Z)
    if weighting == "unit":
        return np.full(Z.shape, 1.0 / np.max(np.abs(Z)))
    raise ValueError("weighting must be 'modulus' or 'unit'")


@dataclass
class FitResult:
    circuit: Circuit
    params: np.ndarray
    stderr: np.ndarray
    f: np.ndarray
    Z: np.ndarray
    chi2: float  # weighted sum of squares / (2N - k)
    weighting: str
    success: bool
    message: str
    fixed: dict = field(default_factory=dict)
    corr: np.ndarray | None = None   # parameter correlation matrix (NaN for fixed)
    nfev: int = 0
    method: str = ""                 # "auto-fit", "refine", "global fit", ...
    loss: str = "linear"             # least-squares loss used
    at_bound: list = field(default_factory=list)  # parameters stopped at a bound

    def model(self, f=None):
        f = self.f if f is None else np.asarray(f)
        return self.circuit.impedance(self.params, f)

    @property
    def values(self) -> dict:
        return dict(zip(self.circuit.param_names, self.params))

    @property
    def rel_err(self) -> dict:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = 100 * self.stderr / self.params
        return dict(zip(self.circuit.param_names, rel))

    def subtracted(self, labels):
        """Data with the fitted impedance of the named elements removed.

        Typical use: subtract the blocking-electrode CPE, then run the DRT on
        what is left so the spur does not create artificial slow peaks.
        """
        Zc = self.Z.copy()
        for lab in labels:
            Zc = Zc - self.circuit.element_impedance(lab, self.params, self.f)
        return Zc

    def residuals(self):
        """Relative residuals (Z_data - Z_fit)/|Z_data| for real and imaginary parts."""
        d = (self.Z - self.model()) / np.abs(self.Z)
        return d.real, d.imag

    def table(self) -> str:
        lines = [f"Circuit {self.circuit.string}   chi2 = {self.chi2:.3e}"]
        for name, unit, v, e in zip(
            self.circuit.param_names, self.circuit.param_units, self.params, self.stderr
        ):
            fixed = "  (fixed)" if name in self.fixed else ""
            if name in self.at_bound:
                fixed = "  (at bound: not determined)"
            err = "" if fixed else f" ± {100 * e / v:.1f} %"
            lines.append(f"  {name:<10} {v:.4e} {unit}{err}{fixed}")
        for r, d in self.circuit.rc_pairs(self.params).items():
            tag = r if r == d["with"] else f"{r}|{d['with']}"
            lines.append(
                f"  [{tag}] C_eff = {d['C_eff']:.3e} F, f_peak = {d['f_peak']:.3e} Hz"
            )
        return "\n".join(lines)

    def to_row(self) -> dict:
        row = {"chi2": self.chi2}
        for name, v, e in zip(self.circuit.param_names, self.params, self.stderr):
            row[name] = v
            row[f"{name}_err%"] = 100 * e / v if name not in self.fixed else 0.0
        for r, d in self.circuit.rc_pairs(self.params).items():
            row[f"{r}_Ceff"] = d["C_eff"]
            row[f"{r}_fpeak"] = d["f_peak"]
        return row


LOSSES = ("linear", "soft_l1", "huber", "cauchy")


def fit(circuit, f, Z, p0=None, bounds=None, weighting: str = "modulus",
        fixed: dict | None = None, global_search: bool | None = None, seed: int = 0,
        n_screen: int = 512, n_starts: int = 12, escalate: bool = True,
        loss: str = "linear", f_scale: float | None = None,
        search: str = "multistart") -> FitResult:
    """Fit `circuit` to impedance data.

    p0       starting values; None triggers the global auto-fit
    bounds   list of (low, high) per parameter; defaults to default_bounds()
    fixed    {param_name: value} held constant during the fit
    escalate when the auto-fit residual is clearly above the noise level of
             the data, search again with more and different starting points
             and keep the best result
    loss     "linear" (ordinary least squares) or a robust loss from
             scipy.optimize.least_squares: "soft_l1", "huber", "cauchy".
             Robust losses reduce the pull of points far off the curve
             (range-switch glitches, mains pickup) without deleting them.
    f_scale  residual size (relative, for modulus weighting) where the robust
             loss starts to flatten; default 2x the estimated noise level
    search   "multistart" (Sobol screen + local fits, default) or "de"
             (differential evolution, slower, for stubborn fits)
    """
    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    if global_search is None:
        global_search = p0 is None
    noise = None
    if loss != "linear" and f_scale is None:
        noise = _noise_level(np.asarray(f, float), np.asarray(Z, complex))
        # spline estimate runs ~3x low in variance: sigma ~ sqrt(3 noise)
        f_scale = max(2 * np.sqrt(3 * noise), 1e-4)
    r = _fit_once(circuit, f, Z, p0, bounds, weighting, fixed, global_search, seed,
                  n_screen, n_starts, loss=loss, f_scale=f_scale or 1.0, search=search)
    if not (global_search and escalate) or loss != "linear":
        return r
    noise = _noise_level(r.f, r.Z) if weighting == "modulus" else 0.0
    # the spline estimate runs ~3x low, so 12x is about 4x the true noise
    if r.chi2 <= max(12 * noise, 1e-8):
        return r
    for k in range(1, 4):
        r2 = _fit_once(r.circuit, f, Z, None, bounds, weighting, fixed, True, seed + k,
                       4 * n_screen, 2 * n_starts, search="de" if k == 3 else search)
        improved = r2.chi2 < 0.98 * r.chi2
        if r2.chi2 < r.chi2:
            r = r2
        # stop when the data are reached, or when a wider search finds nothing
        # better: the remaining misfit is in the data or the model, not the search
        if r.chi2 <= 12 * noise or not improved:
            break
    return r


def _noise_level(f, Z):
    """Mean squared relative noise of a spectrum.

    Z'(log f) and Z''(log f) are smooth for any physical system, so a
    smoothing spline with the smoothing chosen by generalised cross-validation
    follows the signal and leaves the noise. Returned on the same scale as
    the modulus-weighted chi2, i.e. the chi2 a perfect model would reach.
    """
    try:
        from scipy.interpolate import make_smoothing_spline

        order = np.argsort(f)
        x = np.log10(np.asarray(f)[order])
        z = np.asarray(Z)[order]
        m = np.abs(z)
        res = []
        for y in (z.real / m, z.imag / m):
            spl = make_smoothing_spline(x, y)
            res.append(y - spl(x))
        r = np.concatenate(res)
        return float(np.mean(r ** 2))
    except Exception:  # noqa: BLE001
        return 0.0


def _fit_once(
    circuit: Circuit | str,
    f,
    Z,
    p0=None,
    bounds=None,
    weighting: str = "modulus",
    fixed: dict | None = None,
    global_search: bool | None = None,
    seed: int = 0,
    n_screen: int = 512,
    n_starts: int = 12,
    loss: str = "linear",
    f_scale: float = 1.0,
    search: str = "multistart",
) -> FitResult:
    if isinstance(circuit, str):
        circuit = Circuit(circuit)
    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    fixed = dict(fixed or {})
    unknown = set(fixed) - set(circuit.param_names)
    if unknown:
        raise ValueError(f"Unknown fixed parameters: {sorted(unknown)}")

    k_all = circuit.n_params
    free = np.array([n not in fixed for n in circuit.param_names])
    bounds = list(bounds) if bounds is not None else default_bounds(circuit, Z)
    lb = np.log10([b[0] for b in bounds])
    ub = np.log10([b[1] for b in bounds])

    full = np.zeros(k_all)
    for i, n in enumerate(circuit.param_names):
        if n in fixed:
            full[i] = np.log10(fixed[n])

    wts = _weights(Z, weighting)

    def expand(x):
        out = full.copy()
        out[free] = x
        return out

    def resid(x):
        zm = circuit.impedance(10 ** expand(x), f)
        d = (zm - Z) * wts
        return np.concatenate([d.real, d.imag])

    lbf, ubf = lb[free], ub[free]
    if global_search is None:
        global_search = p0 is None

    span = ubf - lbf

    def polish(x0, nfev=5000):
        x0 = np.clip(x0, lbf + 1e-9 * span, ubf - 1e-9 * span)
        return least_squares(resid, x0, bounds=(lbf, ubf), method="trf", x_scale="jac",
                             xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=nfev,
                             loss=loss, f_scale=f_scale)

    if global_search and search == "de":
        from scipy.optimize import differential_evolution

        def cost(x):
            r = resid(x)
            if loss == "linear":
                return float(np.sum(r ** 2))
            z = (r / f_scale) ** 2
            rho = {"soft_l1": 2 * (np.sqrt(1 + z) - 1), "huber": np.where(z <= 1, z, 2 * np.sqrt(z) - 1),
                   "cauchy": np.log1p(z)}[loss]
            return float(np.sum(rho))

        de = differential_evolution(cost, list(zip(lbf, ubf)), seed=seed, maxiter=400,
                                    popsize=25, tol=1e-10, polish=False, init="sobol",
                                    mutation=(0.5, 1.0), recombination=0.7)
        ls = polish(de.x)
    elif global_search:
        # multi-start: screen a Sobol cloud, run short local fits from the best
        # candidates, then a full fit from the winner
        sob = qmc.Sobol(d=lbf.size, seed=seed).random(n_screen)
        cloud = lbf + sob * span
        costs = np.array([np.sum(resid(x) ** 2) for x in cloud])
        starts = cloud[np.argsort(costs)[:n_starts]]
        trials = [polish(x, nfev=200) for x in starts]
        best = min(trials, key=lambda t: t.cost)
        ls = polish(best.x)
    else:
        ls = polish(np.log10(np.asarray(p0, dtype=float))[free])

    m, k = 2 * f.size, int(free.sum())
    dof = max(m - k, 1)
    ssq = float(np.sum(ls.fun ** 2))
    chi2 = ssq / dof

    params = 10 ** expand(ls.x)
    stderr = np.zeros(k_all)
    tol = 1e-4 * np.maximum(span, 1e-12)
    hit = (ls.x <= lbf + tol) | (ls.x >= ubf - tol)
    at_bound = [n for n, h in zip(np.array(circuit.param_names)[free], hit) if h]
    corr = np.full((k_all, k_all), np.nan)
    try:
        J = ls.jac
        cov = np.linalg.pinv(J.T @ J) * chi2
        sx = np.sqrt(np.clip(np.diag(cov), 0, None))
        stderr[free] = params[free] * LN10 * sx
        for i, n in enumerate(circuit.param_names):
            if n in at_bound:
                stderr[i] = np.nan   # an error at a bound is meaningless
        with np.errstate(divide="ignore", invalid="ignore"):
            cf = cov / np.outer(sx, sx)
        idx = np.where(free)[0]
        corr[np.ix_(idx, idx)] = np.clip(cf, -1, 1)
    except np.linalg.LinAlgError:
        stderr[free] = np.nan

    if not fixed:
        # put interchangeable RC blocks in a fixed order (fastest first) so that
        # R1 is always the high-frequency arc; errors follow their parameters
        perm = circuit.canonical_order(params)
        params, stderr = params[perm], stderr[perm]
        corr = corr[np.ix_(perm, perm)]
        at_idx = {circuit.param_names.index(n) for n in at_bound}
        at_bound = [circuit.param_names[j] for j in range(k_all) if perm[j] in at_idx]

    return FitResult(
        circuit=circuit,
        params=params,
        stderr=stderr,
        f=f,
        Z=Z,
        chi2=chi2,
        weighting=weighting,
        success=bool(ls.success),
        message=str(ls.message),
        fixed=fixed,
        corr=corr,
        nfev=int(ls.nfev),
        method="auto-fit" if global_search else "refine",
        loss=loss,
        at_bound=at_bound,
    )


def autofit(circuit, f, Z, weighting="modulus", fixed=None, n_seeds=2):
    """Global fit repeated from several random seeds; returns the best."""
    best = None
    for s in range(n_seeds):
        r = fit(circuit, f, Z, weighting=weighting, fixed=fixed, seed=s)
        if best is None or r.chi2 < best.chi2:
            best = r
    return best
