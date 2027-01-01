"""Starting values from shapes drawn on a Nyquist plot.

Circle tool: three points on an arc (or any three points on the circle)
define the circle. Where it crosses the real axis gives the series offset
and the arc resistance R; how far the centre sits below the axis gives the
depression (CPE exponent n); the measured point nearest the top of the arc
gives the relaxation frequency and so tau, C or Q.

Line tool: two points along a straight capacitive spur give its angle to
the real axis, theta = n * 90 deg, and Q from the impedance at the end point.
"""
from __future__ import annotations

import numpy as np


def circle_from_points(p1, p2, p3):
    """Centre (xc, yc) and radius of the circle through three points (x, y)."""
    (x1, y1), (x2, y2), (x3, y3) = p1, p2, p3
    a = np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]], float)
    b = 0.5 * np.array([x2 ** 2 - x1 ** 2 + y2 ** 2 - y1 ** 2,
                        x3 ** 2 - x1 ** 2 + y3 ** 2 - y1 ** 2])
    if abs(np.linalg.det(a)) < 1e-12 * max(1.0, np.abs(a).max() ** 2):
        raise ValueError("The three points lie on a line")
    xc, yc = np.linalg.solve(a, b)
    return float(xc), float(yc), float(np.hypot(x1 - xc, y1 - yc))


def arc_estimate(points, f, Z):
    """Estimate an RC arc from three points in the Nyquist plane (Z', -Z'').

    Returns dict with R_offset (left intercept), R, n, f_apex, tau, C (ideal
    RC), Q (for p(R,CPE)), and the circle (xc, yc, r) for drawing.
    """
    xc, yc, r = circle_from_points(*points)
    if r <= abs(yc):
        raise ValueError("The circle does not cross the real axis; click points on the arc")
    half = np.sqrt(r ** 2 - yc ** 2)
    x_left, x_right = xc - half, xc + half
    R = x_right - x_left
    # centre below the axis (yc < 0 in the -Z'' plane) means a depressed arc
    depth = max(0.0, -yc)
    n = float(np.clip(1 - (2 / np.pi) * np.arctan(2 * depth / R), 0.3, 1.0))
    apex = np.array([xc, yc + r])
    pts = np.column_stack([np.real(Z), -np.imag(Z)])
    i = int(np.argmin(np.hypot(*(pts - apex).T)))
    f_apex = float(np.asarray(f)[i])
    tau = 1 / (2 * np.pi * f_apex)
    return {"R_offset": float(x_left), "R": float(R), "n": n, "f_apex": f_apex, "tau": tau,
            "C": tau / R, "Q": tau ** n / R, "circle": (xc, yc, r)}


def line_estimate(points, f, Z):
    """CPE from two points on a straight spur: n from the angle, Q from the end point."""
    (x1, y1), (x2, y2) = points
    theta = np.arctan2(abs(y2 - y1), abs(x2 - x1))
    n = float(np.clip(theta / (np.pi / 2), 0.2, 1.0))
    pts = np.column_stack([np.real(Z), -np.imag(Z)])
    end = np.array([x2, y2]) if y2 >= y1 else np.array([x1, y1])
    i = int(np.argmin(np.hypot(*(pts - end).T)))
    w = 2 * np.pi * float(np.asarray(f)[i])
    mz = -float(np.imag(Z[i]))
    Q = np.sin(n * np.pi / 2) / (w ** n * mz) if mz > 0 else np.nan
    return {"n": n, "Q": float(Q), "angle_deg": float(np.degrees(theta)),
            "f_end": float(np.asarray(f)[i])}


def block_parameters(circuit, label, est):
    """Parameter values for one block of `circuit` from an arc estimate.

    label: resistor label of a p(R,C)/p(R,CPE) block, or a tau element
    (K, Zarc, HN, CD, ...). Returns {param_name: value}.
    """
    out = {}
    el = circuit.element(label)
    if el.kind == "R":
        out[label] = est["R"]
        info = circuit.rc_pairs([1.0] * circuit.n_params)
        partner = info.get(label, {}).get("with")
        if partner and partner != label:
            pel = circuit.element(partner)
            if pel.kind == "C":
                out[partner] = est["C"]
            elif pel.kind == "CPE":
                out[f"{partner}_Q"] = est["Q"]
                out[f"{partner}_n"] = est["n"]
        return out
    names = circuit.param_names[el.start:el.start + el.n]
    for nm in names:
        suffix = nm.split("_")[-1]
        if suffix == "R":
            out[nm] = est["R"]
        elif suffix == "tau":
            out[nm] = est["tau"]
        elif suffix in ("n", "a"):
            out[nm] = est["n"]
        elif suffix == "b":
            out[nm] = 1.0
    return out
