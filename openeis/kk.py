"""Linear Kramers-Kronig validity test (Lin-KK).

Schönleber, Klotz & Ivers-Tiffée, Electrochim. Acta 131 (2014) 20-27.
The spectrum is fitted with a series of M Voigt (RC) elements whose time
constants are fixed and log-spaced over the measured range; only the
resistances are fitted, so the problem is linear. M is increased until the
over-fit measure mu = 1 - sum|R_k<0| / sum R_k>=0 drops below `c`.
Spectra that obey causality, linearity and stability are reproduced with
small, random residuals. Drift shows up as a systematic trend.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KKResult:
    f: np.ndarray
    Z: np.ndarray
    Z_fit: np.ndarray
    M: int
    mu: float
    res_real: np.ndarray  # (Z' - Z'_fit)/|Z|
    res_imag: np.ndarray
    pseudo_chi2: float
    capacitor: bool = False   # whether a series capacitor was included

    @property
    def max_residual_pct(self):
        return 100 * float(max(np.max(np.abs(self.res_real)), np.max(np.abs(self.res_imag))))

    @property
    def mean_residual_pct(self):
        return 100 * float(np.mean(np.abs(np.concatenate([self.res_real, self.res_imag]))))

    def verdict(self, limit_pct: float = 1.0) -> str:
        return "pass" if self.mean_residual_pct < limit_pct else "check"


def lin_kk(f, Z, c: float = 0.85, max_M: int | None = None,
           add_capacitance="auto", add_inductance: bool = True,
           extend_decades: float = 0.0) -> KKResult:
    """Lin-KK test. add_capacitance="auto" (default) runs the test with and
    without a series capacitor and keeps the one with the smaller residual."""
    if add_capacitance == "auto":
        a = _lin_kk(f, Z, c, max_M, False, add_inductance, extend_decades)
        b = _lin_kk(f, Z, c, max_M, True, add_inductance, extend_decades)
        best = b if b.pseudo_chi2 < a.pseudo_chi2 else a
        best.capacitor = best is b
        return best
    r = _lin_kk(f, Z, c, max_M, bool(add_capacitance), add_inductance, extend_decades)
    r.capacitor = bool(add_capacitance)
    return r


def _lin_kk(f, Z, c, max_M, add_capacitance, add_inductance, extend_decades) -> KKResult:
    """Run the Lin-KK test.

    add_capacitance  include a series capacitor; use it for blocking-electrode
                     spectra whose low-frequency branch rises without limit
    extend_decades   widen the tau range beyond 1/w_max ... 1/w_min
    """
    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    w = 2 * np.pi * f
    wt = 1.0 / np.abs(Z)
    if max_M is None:
        max_M = min(f.size - 2, 100)
    # at least 2.5 RC elements per decade before the mu test may stop the scan:
    # with one per decade the mu test fired at M = 6 on a clean 6-decade MT-Lab
    # spectrum (6 points/decade) and left 10 % residuals that looked like drift
    min_M = min(max_M, max(3, int(np.ceil(2.5 * np.log10(f.max() / f.min())))))

    best = None
    for M in range(1, max_M + 1):
        tau = np.logspace(np.log10(1 / w.max()) - extend_decades,
                          np.log10(1 / w.min()) + extend_decades, M)
        cols = [np.ones_like(w, dtype=complex)]
        cols += [1.0 / (1 + 1j * w * t) for t in tau]
        if add_capacitance:
            cols.append(1.0 / (1j * w))
        if add_inductance:
            cols.append(1j * w)
        A = np.column_stack(cols)
        Ar = np.vstack([A.real * wt[:, None], A.imag * wt[:, None]])
        b = np.concatenate([Z.real * wt, Z.imag * wt])
        x, *_ = np.linalg.lstsq(Ar, b, rcond=None)
        Rk = x[1: 1 + M]
        pos = Rk[Rk >= 0].sum()
        neg = np.abs(Rk[Rk < 0]).sum()
        mu = 1.0 - neg / pos if pos > 0 else 0.0
        Zf = A @ x
        best = (M, mu, Zf)
        # the mu test can fire spuriously at very small M (one large negative
        # R_k), so require at least one RC element per decade first
        if mu <= c and M >= min_M:
            break

    M, mu, Zf = best
    rr = (Z.real - Zf.real) / np.abs(Z)
    ri = (Z.imag - Zf.imag) / np.abs(Z)
    return KKResult(f=f, Z=Z, Z_fit=Zf, M=M, mu=float(mu), res_real=rr, res_imag=ri,
                    pseudo_chi2=float(np.sum(rr ** 2 + ri ** 2)))


# ------------------------------------------------------------------ Z-HIT

@dataclass
class ZHITResult:
    f: np.ndarray
    Z: np.ndarray
    mod_rec: np.ndarray      # reconstructed |Z|
    res_mod: np.ndarray      # (|Z| - |Z|_rec)/|Z|
    phase_smooth: np.ndarray  # rad

    @property
    def mean_residual_pct(self):
        return 100 * float(np.mean(np.abs(self.res_mod)))

    @property
    def max_residual_pct(self):
        return 100 * float(np.max(np.abs(self.res_mod)))


def zhit(f, Z, phase_noise_deg: float = 0.0, ref_window=None) -> ZHITResult:
    """Z-HIT: rebuild |Z| from the phase (Ehm et al., J. Electroanal. Chem. 2000).

    ln|Z(w0)| = C + (2/pi) integral_{w_start}^{w0} phi d ln w + gamma dphi/dln w,
    gamma = -pi/6. The phase is usually measured more reliably than |Z|, so a
    mismatch between measured and rebuilt |Z| points to drift or artefacts in
    the modulus. The constant C is fitted over `ref_window` = (fmin, fmax);
    the default skips the outer 10 % of the log-frequency range, where the
    spline derivative is least reliable. Expect ~0.5-1 % residuals even for
    perfect data: Z-HIT is an approximation.

    phase_noise_deg: expected phase noise; > 0 smooths the phase spline.
    """
    from scipy.interpolate import UnivariateSpline

    f = np.asarray(f, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    order = np.argsort(f)          # ascending frequency
    fa, Za = f[order], Z[order]
    x = np.log(2 * np.pi * fa)
    phi = np.angle(Za)
    s = x.size * np.deg2rad(phase_noise_deg) ** 2 if phase_noise_deg > 0 else 0
    spl = UnivariateSpline(x, phi, k=3, s=s)
    phis = spl(x)
    dphi = spl.derivative()(x)
    # cumulative trapezoid integral from the lowest frequency
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (phis[1:] + phis[:-1]) * np.diff(x))])
    lnrec = (2 / np.pi) * integ - (np.pi / 6) * dphi
    lnmod = np.log(np.abs(Za))
    lo_x, hi_x = x.min(), x.max()
    m = (x >= lo_x + 0.1 * (hi_x - lo_x)) & (x <= hi_x - 0.1 * (hi_x - lo_x))
    if ref_window is not None:
        lo, hi = ref_window
        m = (fa >= lo) & (fa <= hi)
        if m.sum() < 3:
            m[:] = True
    C = float(np.mean(lnmod[m] - lnrec[m]))
    rec = np.exp(lnrec + C)
    res = (np.abs(Za) - rec) / np.abs(Za)
    back = np.argsort(order)        # return in the caller's order
    return ZHITResult(f=f, Z=Z, mod_rec=rec[back], res_mod=res[back], phase_smooth=phis[back])


def kk_filter(f, Z, k: float = 3.0, max_remove: int = 10, **kk_kwargs):
    """Find isolated bad points (e.g. mains pickup at 50 Hz) with Lin-KK.

    The worst point is removed while its residual lies above the Tukey upper
    fence (Q3 + k IQR), the test is repeated without it, up to `max_remove`
    times. Removing one point at a time stops a single spike from dragging its
    neighbours over the fence.

    Returns a boolean array, True = outlier.
    """
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    keep = np.ones(f.size, bool)
    for _ in range(max_remove):
        idx = np.where(keep)[0]
        res = lin_kk(f[idx], Z[idx], **kk_kwargs)
        r = np.hypot(res.res_real, res.res_imag)
        q1, q3 = np.percentile(r, [25, 75])
        worst = int(np.argmax(r))
        if r[worst] <= q3 + k * (q3 - q1) or r[worst] < 0.005:
            break
        keep[idx[worst]] = False
    return ~keep


def range_artifacts(f, Z, change_freqs, factor: float = 3.0, max_decades: float = 1.5,
                    **kk_kwargs):
    """Points disturbed by an instrument range switch.

    Many analysers (Solartron 1260/ModuLab among them) produce a step or a
    few KK-inconsistent points just after the current or voltage range
    changes. Starting at each switch frequency and moving to lower
    frequencies, points are flagged while their Lin-KK residual exceeds
    `factor` times the median residual, within `max_decades` of the switch.

    Returns a boolean array (True = disturbed), in the order of f.
    """
    f = np.asarray(f, float)
    Z = np.asarray(Z, complex)
    flags = np.zeros(f.size, bool)
    if not len(change_freqs) or f.size < 8:
        return flags
    kk = lin_kk(f, Z, **kk_kwargs)
    r = np.hypot(kk.res_real, kk.res_imag)
    thr = factor * np.median(r)
    order = np.argsort(-f)                       # high to low frequency
    for fc in change_freqs:
        start = int(np.argmin(np.abs(np.log(f[order] / fc))))
        for j in order[start:]:
            if np.log10(fc / f[j]) > max_decades or r[j] <= thr:
                break
            flags[j] = True
    return flags
