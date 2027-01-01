"""Distribution of relaxation times by Tikhonov regularisation.

Z(w) = R_inf + j w L + 1/(j w C) + integral gamma(ln tau) / (1 + j w tau) d ln tau

gamma is discretised on a log-uniform tau grid that extends `extend`
decades past the measured range, and solved with a non-negativity
constraint and a penalty lambda * ||D gamma||^2 on its first or second
derivative (as in DRTtools; Wan et al., Electrochim. Acta 184 (2015) 483).
gamma is returned in Ohm per unit ln(tau), so the area under a peak is the
resistance of that process.

The answer depends on lambda. Use lambda_sweep() and keep only peaks that
stay put over at least a decade of lambda.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import find_peaks


@dataclass
class DRTPeak:
    tau: float
    f: float
    R: float
    C_eff: float
    gamma_max: float
    lo: int
    hi: int


@dataclass
class DRTResult:
    tau: np.ndarray
    gamma: np.ndarray  # Ohm per unit ln(tau)
    R_inf: float
    L: float
    C: float | None
    f: np.ndarray
    Z: np.ndarray
    Z_fit: np.ndarray
    lam: float
    peaks: list = field(default_factory=list)
    Z_weight: np.ndarray | None = None

    @property
    def R_pol(self):
        dlt = np.log(self.tau[1] / self.tau[0])
        return float(np.sum(self.gamma) * dlt)

    def residuals(self):
        ref = self.Z if self.Z_weight is None else self.Z_weight
        d = (self.Z - self.Z_fit) / np.abs(ref)
        return d.real, d.imag

    def peak_table(self) -> str:
        lines = [f"lambda = {self.lam:.1e}   R_inf = {self.R_inf:.4g} Ohm   R_pol = {self.R_pol:.4g} Ohm"]
        for i, p in enumerate(self.peaks, 1):
            lines.append(
                f"  peak {i}: f = {p.f:.3e} Hz  tau = {p.tau:.3e} s  R = {p.R:.4g} Ohm  "
                f"C_eff = {p.C_eff:.3e} F"
            )
        return "\n".join(lines)


def _diff_matrix(n, order):
    if order == 0:
        return np.eye(n)
    D = np.diff(np.eye(n), n=order, axis=0)
    return D


def compute_drt(f, Z, lam: float = 1e-2, points_per_decade: int = 10,
                extend: float = 1.0, order: int = 2, include_L: bool = True,
                include_C: bool = False, peak_prominence: float = 0.05,
                weight_Z=None) -> DRTResult:
    """Tikhonov DRT with non-negative gamma.

    include_C   add a series capacitor; turn on for blocking-electrode data
                (otherwise the capacitive spur is forced into slow fake peaks)
    weight_Z    impedance used for the 1/|Z| weights. Pass the raw data when Z
                has had an element subtracted: the subtraction leaves the noise
                of the large electrode impedance behind, and weighting by the
                small remainder would make those noisy points dominate.
    """
    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    w = 2 * np.pi * f
    scale = float(np.max(np.abs(Z)))
    Zn = Z / scale
    wt = 1.0 / np.abs(Zn if weight_Z is None else np.asarray(weight_Z) / scale)

    lo = np.log10(1 / w.max()) - extend
    hi = np.log10(1 / w.min()) + extend
    n = int(round((hi - lo) * points_per_decade)) + 1
    tau = np.logspace(lo, hi, n)
    dlt = np.log(tau[1] / tau[0])

    A_rc = dlt / (1 + 1j * w[:, None] * tau[None, :])
    extra = [np.ones_like(w, dtype=complex)]  # R_inf
    names = ["R_inf"]
    if include_L:
        extra.append(1j * w)
        names.append("L")
    if include_C:
        extra.append(1.0 / (1j * w))  # coefficient is 1/C
        names.append("invC")
    ne = len(extra)
    A = np.column_stack(extra + [A_rc])

    Ar = np.vstack([A.real * wt[:, None], A.imag * wt[:, None]])
    b = np.concatenate([Zn.real * wt, Zn.imag * wt])

    D = _diff_matrix(n, order)
    reg = np.hstack([np.zeros((D.shape[0], ne)), np.sqrt(lam) * D * dlt])
    M = np.vstack([Ar, reg])
    rhs = np.concatenate([b, np.zeros(D.shape[0])])

    lb = np.zeros(ne + n)
    ub = np.full(ne + n, np.inf)
    if include_L:
        lb[names.index("L")] = -np.inf  # allow capacitive "negative inductance" artefacts
    sol = lsq_linear(M, rhs, bounds=(lb, ub), method="bvls", lsmr_tol="auto", max_iter=5000)
    x = sol.x

    coeff = dict(zip(names, x[:ne]))
    gamma = x[ne:] * scale
    Z_fit = (A @ x) * scale
    R_inf = coeff["R_inf"] * scale
    L = coeff.get("L", 0.0) * scale
    C = None
    if include_C:
        inv = coeff["invC"] * scale
        C = 1.0 / inv if inv > 0 else np.inf

    res = DRTResult(tau=tau, gamma=gamma, R_inf=R_inf, L=L, C=C, f=f, Z=Z,
                    Z_fit=Z_fit, lam=lam,
                    Z_weight=None if weight_Z is None else np.asarray(weight_Z, dtype=complex))
    res.peaks = find_drt_peaks(tau, gamma, peak_prominence,
                               window=(1 / w.max(), 1 / w.min()))
    return res


def find_drt_peaks(tau, gamma, prominence: float = 0.05, window=None) -> list[DRTPeak]:
    """Peak picking with integration between the neighbouring minima.

    The prominence threshold is a fraction of the largest gamma inside the
    measured time-constant window. gamma in the extrapolated region beyond
    the lowest frequency (where an electrode spur piles up) is not used as
    the reference, so arcs are still found next to a dominant spur. Peaks
    whose maximum lies outside the window are dropped.
    """
    if np.max(gamma) <= 0:
        return []
    inside = np.ones(tau.size, bool) if window is None else \
        (tau >= window[0] / 1.5) & (tau <= window[1] * 1.5)
    ref = np.max(gamma[inside]) if inside.any() else np.max(gamma)
    idx, _ = find_peaks(gamma, prominence=prominence * ref)
    if window is not None:
        idx = idx[inside[idx]]
    if idx.size == 0:
        return []
    dlt = np.log(tau[1] / tau[0])
    # outer limits: the lowest point between the outermost peaks and the
    # array ends, so a rising spur beyond the last arc is not counted in it
    first = int(np.argmin(gamma[:idx[0] + 1]))
    last = idx[-1] + int(np.argmin(gamma[idx[-1]:]))
    if gamma[-1] > gamma[last] * 1.05 or last == len(gamma) - 1:
        last = last if last < len(gamma) - 1 else len(gamma) - 1
    bounds = [first]
    for a, b in zip(idx[:-1], idx[1:]):
        bounds.append(a + int(np.argmin(gamma[a:b + 1])))
    bounds.append(last)
    peaks = []
    for k, i in enumerate(idx):
        lo, hi = bounds[k], bounds[k + 1]
        R = float(np.sum(gamma[lo:hi + 1]) * dlt)
        t = float(tau[i])
        peaks.append(DRTPeak(tau=t, f=1 / (2 * np.pi * t), R=R,
                             C_eff=t / R if R > 0 else np.nan,
                             gamma_max=float(gamma[i]), lo=lo, hi=hi))
    return peaks


def lambda_sweep(f, Z, lams=None, **kwargs):
    """DRT over a range of lambda. Returns list of (lam, DRTResult)."""
    if lams is None:
        lams = np.logspace(-6, 0, 7)
    return [(lam, compute_drt(f, Z, lam=lam, **kwargs)) for lam in lams]


def select_lambda(f, Z, method: str = "discrepancy", lams=None, weight_Z=None,
                  safety: float = 1.05, **kwargs):
    """Automatic lambda.

    method="discrepancy" (default): Morozov's discrepancy principle. The noise
        level is estimated from the Lin-KK residuals of the raw data, and the
        largest lambda whose DRT reconstruction error stays within `safety`
        times that noise is chosen: as smooth as the data allow, no smoother.
    method="gcv": generalised cross-validation on the unconstrained problem
        (see _gcv). Tends to oversmooth when an electrode element has been
        subtracted.

    Returns (best_lambda, lams, score) where score is the RMS residual
    (discrepancy) or the GCV function.
    """
    from .kk import lin_kk

    if lams is None:
        # capped at 0.1: above that, overlapping arcs merge while the residual
        # hardly changes, so the discrepancy test can no longer tell them apart
        lams = np.logspace(-5, -1, 17)
    lams = np.asarray(lams, float)
    if method == "gcv":
        return _gcv(f, Z, lams=lams, weight_Z=weight_Z, **kwargs)
    raw = np.asarray(Z if weight_Z is None else weight_Z, complex)
    f = np.asarray(f, float)
    kk = lin_kk(f, raw)
    noise = float(np.sqrt(np.mean(np.concatenate([kk.res_real, kk.res_imag]) ** 2)))
    rms = []
    for lam in lams:
        d = compute_drt(f, Z, lam=lam, weight_Z=weight_Z, **kwargs)
        rr, ri = d.residuals()
        rms.append(float(np.sqrt(np.mean(np.concatenate([rr, ri]) ** 2))))
    rms = np.array(rms)
    ok = np.where(rms <= safety * max(noise, rms.min()))[0]
    best = lams[ok.max()] if ok.size else lams[int(np.argmin(rms))]
    return float(best), lams, rms


def _gcv(f, Z, lams=None, points_per_decade: int = 10, extend: float = 1.0,
         order: int = 2, include_L: bool = True, include_C: bool = False,
         weight_Z=None, **_):
    """Choose lambda by generalised cross-validation (GCV).

    GCV(lam) = m ||(I - H) b||^2 / tr(I - H)^2 with H the hat matrix of the
    unconstrained ridge problem (Saccoccio et al., Electrochim. Acta 147
    (2014) 470). The non-negativity constraint is ignored here, which is the
    usual approximation; check the choice against the lambda sweep.

    Returns (best_lambda, lams, gcv_values).
    """
    if lams is None:
        lams = np.logspace(-6, 0, 31)
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    w = 2 * np.pi * f
    scale = float(np.max(np.abs(Z)))
    Zn = Z / scale
    wt = 1.0 / np.abs(Zn if weight_Z is None else np.asarray(weight_Z) / scale)
    lo = np.log10(1 / w.max()) - extend
    hi = np.log10(1 / w.min()) + extend
    n = int(round((hi - lo) * points_per_decade)) + 1
    tau = np.logspace(lo, hi, n)
    dlt = np.log(tau[1] / tau[0])
    cols = [np.ones_like(w, dtype=complex)]
    if include_L:
        cols.append(1j * w)
    if include_C:
        cols.append(1.0 / (1j * w))
    ne = len(cols)
    A = np.column_stack(cols + [dlt / (1 + 1j * w[:, None] * tau[None, :])])
    Ar = np.vstack([A.real * wt[:, None], A.imag * wt[:, None]])
    b = np.concatenate([Zn.real * wt, Zn.imag * wt])
    D = _diff_matrix(n, order) * dlt
    Lr = np.hstack([np.zeros((D.shape[0], ne)), D])
    LtL = Lr.T @ Lr + 1e-12 * np.eye(Ar.shape[1])
    AtA, Atb = Ar.T @ Ar, Ar.T @ b
    m = b.size
    vals = []
    for lam in lams:
        K = AtA + lam * LtL
        x = np.linalg.solve(K, Atb)
        H_tr = np.trace(np.linalg.solve(K, AtA))
        r = b - Ar @ x
        vals.append(m * float(r @ r) / (m - H_tr) ** 2)
    vals = np.array(vals)
    return float(lams[int(np.argmin(vals))]), np.asarray(lams), vals
