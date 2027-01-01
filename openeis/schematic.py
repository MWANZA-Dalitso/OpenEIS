"""Draw an equivalent-circuit schematic from a Circuit tree with matplotlib."""
from __future__ import annotations

import numpy as np

from .circuits import Circuit

EW, EH = 1.6, 0.9      # element cell width / height
LEAD = 0.35            # horizontal lead before/after a parallel block
GAP = 0.25             # vertical gap between parallel branches
INK = "#0b0b0b"
MUTED = "#52514e"
ACCENT = "#2a78d6"
FILL = "white"        # element box fill (theme-dependent, set by plotting.set_theme)
BOX = "#cde2fb"       # fill of labelled element boxes


def _size(node):
    if node[0] == "e":
        return EW, EH
    sizes = [_size(c) for c in node[1]]
    if node[0] == "s":
        return sum(w for w, _ in sizes), max(h for _, h in sizes)
    return max(w for w, _ in sizes) + 2 * LEAD, sum(h for _, h in sizes) + GAP * (len(sizes) - 1)


def _line(ax, x0, y0, x1, y1, **kw):
    ax.plot([x0, x1], [y0, y1], color=kw.get("color", INK), lw=kw.get("lw", 1.4),
            solid_capstyle="round")


def _symbol(ax, el, x, y, values=None):
    """Element occupying [x, x+EW] centred on y."""
    xc = x + EW / 2
    kind = el.kind
    if kind == "R":
        _line(ax, x, y, xc - 0.4, y)
        _line(ax, xc + 0.4, y, x + EW, y)
        ax.add_patch(_rect(xc - 0.4, y - 0.14, 0.8, 0.28))
    elif kind == "C":
        _line(ax, x, y, xc - 0.07, y)
        _line(ax, xc + 0.07, y, x + EW, y)
        _line(ax, xc - 0.07, y - 0.25, xc - 0.07, y + 0.25, lw=2.2, color=ACCENT)
        _line(ax, xc + 0.07, y - 0.25, xc + 0.07, y + 0.25, lw=2.2, color=ACCENT)
    elif kind == "CPE":
        _line(ax, x, y, xc - 0.12, y)
        _line(ax, xc + 0.08, y, x + EW, y)
        for dx in (-0.12, 0.08):
            _line(ax, xc + dx + 0.1, y + 0.25, xc + dx, y, lw=2.0, color=ACCENT)
            _line(ax, xc + dx, y, xc + dx + 0.1, y - 0.25, lw=2.0, color=ACCENT)
    elif kind == "L":
        _line(ax, x, y, xc - 0.4, y)
        _line(ax, xc + 0.4, y, x + EW, y)
        t = np.linspace(np.pi, 0, 30)
        for k in range(4):
            cx = xc - 0.3 + 0.2 * k
            ax.plot(cx + 0.1 * np.cos(t), y + 0.12 * np.sin(t), color=ACCENT, lw=1.6)
    else:
        _line(ax, x, y, xc - 0.45, y)
        _line(ax, xc + 0.45, y, x + EW, y)
        ax.add_patch(_rect(xc - 0.45, y - 0.18, 0.9, 0.36, fill=BOX))
        ax.text(xc, y, kind, ha="center", va="center", fontsize=8, color=INK)
    from .circuits import pretty_label
    ax.text(xc, y - 0.33, pretty_label(el.label, math=True), ha="center", va="top",
            fontsize=9, color=MUTED)
    if values is not None:
        ax.text(xc, y + 0.3, values, ha="center", va="bottom", fontsize=6.5, color=MUTED)


def _rect(x, y, w, h, fill=None):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), w, h, facecolor=fill or FILL, edgecolor=INK, lw=1.4, zorder=3)


def _draw(ax, node, x, y, values):
    """Draw node with its left terminal at (x, y); returns the right terminal x."""
    if node[0] == "e":
        _symbol(ax, node[1], x, y, values.get(node[1].label) if values else None)
        return x + EW
    if node[0] == "s":
        for c in node[1]:
            x = _draw(ax, c, x, y, values)
        return x
    w, h = _size(node)
    inner = w - 2 * LEAD
    sizes = [_size(c) for c in node[1]]
    top = y + h / 2
    ys = []
    for cw, ch in sizes:
        ys.append(top - ch / 2)
        top -= ch + GAP
    bl, br = x + 0.15, x + w - 0.15     # bus bars, inset so blocks do not touch
    _line(ax, x, y, bl, y)
    _line(ax, br, y, x + w, y)
    _line(ax, bl, ys[0], bl, ys[-1])
    _line(ax, br, ys[0], br, ys[-1])
    for c, (cw, ch), yc in zip(node[1], sizes, ys):
        x0 = x + LEAD + (inner - cw) / 2
        _line(ax, bl, yc, x0, yc)
        xe = _draw(ax, c, x0, yc, values)
        _line(ax, xe, yc, br, yc)
    return x + w


def draw_circuit(ax, circuit: Circuit | str, params=None):
    """Draw the schematic on `ax`. With params, values are printed above elements."""
    if isinstance(circuit, str):
        circuit = Circuit(circuit)
    values = None
    if params is not None:
        values = {}
        p = np.asarray(params)
        for el in circuit.elements:
            vals = p[el.start: el.start + el.n]
            values[el.label] = " ".join(f"{v:.2g}" for v in vals[:2])
    ax.clear()
    w, h = _size(circuit.tree)
    end = _draw(ax, circuit.tree, 0.3, 0.0, values)
    _line(ax, 0.0, 0.0, 0.3, 0.0)
    _line(ax, end, 0.0, end + 0.3, 0.0)
    for xt in (0.0, end + 0.3):
        ax.plot(xt, 0, "o", ms=5, mfc=FILL, mec=INK, zorder=4)
    ax.set_xlim(-0.2, end + 0.5)
    ax.set_ylim(-h / 2 - 0.5, h / 2 + 0.45)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
