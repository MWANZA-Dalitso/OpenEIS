"""Fitting benchmark over the model library.

In the spirit of SciPy's benchmark suite (Virtanen et al., Nat. Methods 17,
261 (2020)): every library model is simulated with random parameters and
noise, fitted back with the auto-fit, and scored. Run it after changing the
fitting engine to check nothing got worse:

    python -m openeis.benchmark            # all models, 1 repetition
    python -m openeis.benchmark 3          # 3 random parameter sets each
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from .circuits import Circuit
from .fitting import fit
from .library import MODELS

TYPICAL = {"R": (2, 3.5), "C": (-10, -6), "Q": (-10, -6), "L": (-7, -7), "tau": (-5, 0)}


def _draw(kind, rng):
    if kind in TYPICAL:
        lo, hi = TYPICAL[kind]
        return 10 ** rng.uniform(lo, hi)
    if kind == "n":
        return rng.uniform(0.7, 0.95)
    return rng.uniform(0.5, 0.9)          # "b"


def run_benchmark(repeats: int = 1, noise: float = 0.002, seed: int = 1, models=None,
                  progress=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = np.logspace(6.8, -1, 79)
    models = models or MODELS
    rows = []
    total = repeats * len(models)
    k = 0
    for rep in range(repeats):
        for m in models:
            c = Circuit(m.circuit)
            p = np.array([_draw(kd, rng) for kd in c.param_kinds])
            Z = c.impedance(p, f)
            Z = Z * (1 + noise * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)))
            t = time.time()
            r = fit(c, f, Z)
            dt = time.time() - t
            ok = r.chi2 < 5 * (noise ** 2) * 2
            rows.append({"model": m.name, "circuit": m.circuit, "repeat": rep, "chi2": r.chi2,
                         "reached_noise": bool(ok), "seconds": dt, "nfev": r.nfev})
            k += 1
            if progress:
                progress(k, total)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> str:
    n = len(df)
    ok = int(df.reached_noise.sum())
    return (f"{ok}/{n} fits reached the noise level; median {df.seconds.median():.2f} s, "
            f"slowest {df.seconds.max():.1f} s ({df.loc[df.seconds.idxmax(), 'circuit']})")


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out = run_benchmark(reps, progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True))
    print()
    print(out.groupby("circuit")[["reached_noise", "seconds"]].mean().to_string())
    print(summary(out))
