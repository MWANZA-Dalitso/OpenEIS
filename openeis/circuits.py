"""Equivalent-circuit strings and impedance evaluation.

Syntax (compatible with impedance.py):
    series     A-B-C
    parallel   p(A,B[,C...])   nesting allowed
    elements   label = type + any suffix: R0, CPE1, Zarc2, Wo3

Element types
    R     resistor                       R
    C     capacitor                      C
    L     inductor                       L
    CPE   constant phase element         Q, n         Z = 1/(Q (jw)^n)
    W     semi-infinite Warburg          sigma        Z = sigma (1-j)/sqrt(w)
    Ws    finite-length Warburg          R, tau       Z = R tanh(s)/s,  s = sqrt(jw tau)
    Wo    finite-space Warburg           R, tau       Z = R coth(s)/s
    G     Gerischer                      R, tau       Z = R/sqrt(1 + jw tau)
    K     Voigt RC element               R, tau       Z = R/(1 + jw tau)
    Zarc  Cole-Cole (R||CPE in one)      R, tau, n    Z = R/(1 + (jw tau)^n)
    HN    Havriliak-Negami               R, tau, a, b Z = R/(1 + (jw tau)^a)^b
    TLM   transmission line, blocking    R, tau, n    porous electrode: ionic R, interfacial CPE
    TLMq  transmission line, faradaic    R, Rct, Q, n porous electrode with Rct || CPE interface
    Wsn   generalised finite Warburg     R, tau, n    Z = R tanh(x)/x,  x = (jw tau)^n
    Won   generalised finite-space W.    R, tau, n    Z = R coth(x)/x
    Wsph  spherical diffusion            R, tau       Z = R tanh(s)/(s - tanh(s))
    CD    Cole-Davidson                  R, tau, b    Z = R/(1 + jw tau)^b

Examples
    "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3"   pellet with blocking electrodes
    "R0-Zarc1-Zarc2-CPE3"             same physics, tau-based parameters
    "L0-R0-p(R1,CPE1)-p(R2,CPE2)"     symmetric Na|SE|Na cell

Parameter names: one-parameter elements use the label itself (R1, C2, L0);
multi-parameter elements get a suffix (CPE1_Q, CPE1_n, Zarc2_tau).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


def _r(p, w):
    return np.full(w.shape, p[0], dtype=complex)


def _c(p, w):
    return 1.0 / (1j * w * p[0])


def _l(p, w):
    return 1j * w * p[0]


def _cpe(p, w):
    return 1.0 / (p[0] * (1j * w) ** p[1])


def _w(p, w):
    return p[0] * (1 - 1j) / np.sqrt(w)


def _ws(p, w):
    s = np.sqrt(1j * w * p[1])
    return p[0] * np.tanh(s) / s


def _wo(p, w):
    s = np.sqrt(1j * w * p[1])
    return p[0] / (s * np.tanh(s))


def _g(p, w):
    return p[0] / np.sqrt(1 + 1j * w * p[1])


def _k(p, w):
    return p[0] / (1 + 1j * w * p[1])


def _zarc(p, w):
    return p[0] / (1 + (1j * w * p[1]) ** p[2])


def _hn(p, w):
    return p[0] / (1 + (1j * w * p[1]) ** p[2]) ** p[3]


def _tlm(p, w):
    # de Levie line with ionic resistance R and interfacial CPE characterised by
    # tau (= (R Q)^(1/n)) and n; blocking (reflective) end
    R, tau, n = p
    x = (1j * w * tau) ** n          # R / Z_interface
    s = np.sqrt(x)
    return R * (1.0 / np.tanh(s)) / s


def _wsn(p, w):
    # generalised finite-length Warburg (anomalous transmissive diffusion)
    x = (1j * w * p[1]) ** p[2]
    return p[0] * np.tanh(x) / x


def _won(p, w):
    # generalised finite-space Warburg (anomalous reflective diffusion)
    x = (1j * w * p[1]) ** p[2]
    return p[0] / (x * np.tanh(x))


def _wsph(p, w):
    # diffusion into a sphere with a reflective centre (Jacobsen & West 1995)
    s = np.sqrt(1j * w * p[1])
    t = np.tanh(s)
    return p[0] * t / (s - t)


def _cd(p, w):
    # Cole-Davidson
    return p[0] / (1 + 1j * w * p[1]) ** p[2]


def _tlmq(p, w):
    # de Levie porous electrode with faradaic interface: ionic resistance R,
    # interface = Rct || CPE(Q, n), reflective (blocking) end
    R, Rct, Q, n = p
    Zi = Rct / (1 + Rct * Q * (1j * w) ** n)
    s = np.sqrt(R / Zi)
    return np.sqrt(R * Zi) / np.tanh(s)


# type -> (parameter names, units, kinds used for bounds, function)
ELEMENTS = {
    "R": (("R",), ("Ohm",), ("R",), _r),
    "C": (("C",), ("F",), ("C",), _c),
    "L": (("L",), ("H",), ("L",), _l),
    "CPE": (("Q", "n"), ("F s^(n-1)", ""), ("Q", "n"), _cpe),
    "W": (("sigma",), ("Ohm s^-0.5",), ("R",), _w),
    "Ws": (("R", "tau"), ("Ohm", "s"), ("R", "tau"), _ws),
    "Wo": (("R", "tau"), ("Ohm", "s"), ("R", "tau"), _wo),
    "G": (("R", "tau"), ("Ohm", "s"), ("R", "tau"), _g),
    "K": (("R", "tau"), ("Ohm", "s"), ("R", "tau"), _k),
    "Zarc": (("R", "tau", "n"), ("Ohm", "s", ""), ("R", "tau", "n"), _zarc),
    "HN": (("R", "tau", "a", "b"), ("Ohm", "s", "", ""), ("R", "tau", "n", "b"), _hn),
    "TLM": (("R", "tau", "n"), ("Ohm", "s", ""), ("R", "tau", "n"), _tlm),
    "TLMq": (("R", "Rct", "Q", "n"), ("Ohm", "Ohm", "F s^(n-1)", ""), ("R", "R", "Q", "n"), _tlmq),
    "Wsn": (("R", "tau", "n"), ("Ohm", "s", ""), ("R", "tau", "n"), _wsn),
    "Won": (("R", "tau", "n"), ("Ohm", "s", ""), ("R", "tau", "n"), _won),
    "Wsph": (("R", "tau"), ("Ohm", "s"), ("R", "tau"), _wsph),
    "CD": (("R", "tau", "b"), ("Ohm", "s", ""), ("R", "tau", "b"), _cd),
}

BUILTIN_ELEMENTS = frozenset(ELEMENTS)     # shipped elements; user elements cannot replace these

ELEMENT_HELP = {
    "R": "resistor", "C": "capacitor", "L": "inductor",
    "CPE": "constant phase element (Q, n)", "W": "semi-infinite Warburg",
    "Ws": "finite-length (transmissive) Warburg", "Wo": "finite-space (reflective) Warburg",
    "G": "Gerischer", "K": "Voigt RC (R, tau)", "Zarc": "Cole-Cole arc (R, tau, n)",
    "HN": "Havriliak-Negami (R, tau, a, b)", "TLM": "transmission line, blocking end",
    "TLMq": "transmission line with faradaic interface (R, Rct, Q, n)",
    "Wsn": "generalised finite-length Warburg (R, tau, n)",
    "Won": "generalised finite-space Warburg (R, tau, n)",
    "Wsph": "spherical diffusion, reflective centre (R, tau)",
    "CD": "Cole-Davidson (R, tau, b)",
}

# elements carrying their own relaxation time; used for ordering and C_eff
_TAU_ELEMENTS = ("K", "Zarc", "HN", "CD", "G", "Ws", "Wo", "Wsn", "Won", "Wsph", "TLM")

# longer names first, so "Wsn1" is a Wsn element and "CD2" a Cole-Davidson
_ELEM_RE = re.compile(
    r"^(CPE|Zarc|HN|CD|TLMq|TLM|Wsph|Wsn|Won|Ws|Wo|W|G|K|R|C|L)([A-Za-z0-9_]*)$")
_TOKEN_RE = re.compile(r"p\(|\(|\)|,|-|[A-Za-z][A-Za-z0-9_]*")


def _rebuild_element_re():
    global _ELEM_RE
    names = sorted(ELEMENTS, key=len, reverse=True)
    _ELEM_RE = re.compile(r"^(" + "|".join(map(re.escape, names)) + r")([A-Za-z0-9_]*)$")


def register_element(kind: str, params, units, kinds, func, help_text: str = "",
                     tau_element: bool = False):
    """Add a circuit element type (used by plugins).

    kind: type name (letters, must start with a capital), e.g. 'Gfin'.
    params/units/kinds: tuples of parameter names, units and bound kinds
    ('R', 'C', 'L', 'Q', 'n', 'tau', 'b'). func(p, w) returns Z for the
    parameter vector p and angular frequencies w. tau_element: the first two
    parameters are R and tau (enables C_eff and ordering).
    """
    global _TAU_ELEMENTS
    if not re.fullmatch(r"[A-Z][A-Za-z]*", kind):
        raise ValueError(f"Element type '{kind}' must be letters starting with a capital")
    if kind == "p":
        raise ValueError("'p' is reserved for parallel blocks")
    if not (len(params) == len(units) == len(kinds)):
        raise ValueError("params, units and kinds need the same length")
    ELEMENTS[kind] = (tuple(params), tuple(units), tuple(kinds), func)
    ELEMENT_HELP[kind] = help_text or kind
    if tau_element and kind not in _TAU_ELEMENTS:
        _TAU_ELEMENTS = _TAU_ELEMENTS + (kind,)
    _rebuild_element_re()


@dataclass
class Element:
    kind: str
    label: str
    start: int  # index of first parameter in the global vector

    @property
    def n(self):
        return len(ELEMENTS[self.kind][0])


class CircuitError(ValueError):
    pass


class _Parser:
    def __init__(self, text):
        compact = text.replace(" ", "")
        self.tokens = _TOKEN_RE.findall(compact)
        if "".join(self.tokens) != compact:
            raise CircuitError(f"Unrecognised characters in circuit '{text}'")
        self.i = 0
        self.elements: list[Element] = []
        self.nparam = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise CircuitError("Circuit string ended unexpectedly")
        self.i += 1
        return tok

    def series(self):
        items = [self.term()]
        while self.peek() == "-":
            self.take()
            items.append(self.term())
        return items[0] if len(items) == 1 else ("s", items)

    def term(self):
        tok = self.take()
        if tok == "p(":
            branches = [self.series()]
            while self.peek() == ",":
                self.take()
                branches.append(self.series())
            if self.take() != ")":
                raise CircuitError("Missing ')' in parallel block")
            if len(branches) < 2:
                raise CircuitError("p(...) needs at least two branches")
            return ("p", branches)
        if tok == "(":
            node = self.series()
            if self.take() != ")":
                raise CircuitError("Missing ')'")
            return node
        m = _ELEM_RE.match(tok)
        if not m:
            raise CircuitError(
                f"Unknown element '{tok}'. Types: " + ", ".join(ELEMENTS) + " plus a label.")
        if any(e.label == tok for e in self.elements):
            raise CircuitError(f"Element label '{tok}' is used twice")
        el = Element(m.group(1), tok, self.nparam)
        self.elements.append(el)
        self.nparam += el.n
        return ("e", el)

    def parse(self):
        if not self.tokens:
            raise CircuitError("Empty circuit string")
        tree = self.series()
        if self.peek() is not None:
            raise CircuitError(f"Unexpected token '{self.peek()}'")
        return tree


def _evaluate(node, p, w):
    tag = node[0]
    if tag == "e":
        el = node[1]
        return ELEMENTS[el.kind][3](p[el.start: el.start + el.n], w)
    parts = [_evaluate(child, p, w) for child in node[1]]
    if tag == "s":
        return np.sum(parts, axis=0)
    return 1.0 / np.sum([1.0 / z for z in parts], axis=0)


def _signature(node):
    if node[0] == "e":
        return node[1].kind
    return node[0] + "(" + ",".join(_signature(c) for c in node[1]) + ")"


def _indices(node):
    if node[0] == "e":
        return list(range(node[1].start, node[1].start + node[1].n))
    return [i for c in node[1] for i in _indices(c)]


# ----------------------------------------------------------------- paper notation
# Papers write circuits as  Ro+Q1/R1+W1 :  '+' series, '/' parallel ('/' binds
# tighter than '+'), brackets group, Q is a CPE. Internally the same circuit is
# R0... e.g.  R1+Q1/R2+W1  ->  R1-p(CPE1,R2)-W1 ;  Ro+Q1/(R1+W1)  ->  Ro-p(CPE1,R1-W1)
_PAPER_TOK = re.compile(r"\s*([A-Za-z][A-Za-z0-9_]*|[+/()])")


def is_paper(text: str) -> bool:
    t = text.replace(" ", "")
    return ("+" in t or "/" in t or re.search(r"(^|[^A-Za-z])Q", t) is not None) \
        and "p(" not in t


def from_paper(text: str) -> str:
    """Convert paper notation (R1+Q1/R2+W1) to the internal string."""
    toks, pos, t = [], 0, text.strip()
    while pos < len(t):
        m = _PAPER_TOK.match(t, pos)
        if not m or not m.group(1):
            raise CircuitError(f"Unrecognised character '{t[pos:].strip()[:1]}' in '{text}'")
        toks.append(m.group(1))
        pos = m.end()
    i = [0]

    def peek():
        return toks[i[0]] if i[0] < len(toks) else None

    def take():
        if i[0] >= len(toks):
            raise CircuitError("Circuit ended unexpectedly")
        i[0] += 1
        return toks[i[0] - 1]

    def series():
        items = [par()]
        while peek() == "+":
            take()
            items.append(par())
        return items[0] if len(items) == 1 else "-".join(items)

    def par():
        items = [atom()]
        while peek() == "/":
            take()
            items.append(atom())
        return items[0] if len(items) == 1 else "p(" + ",".join(items) + ")"

    def atom():
        tok = take()
        if tok == "(":
            node = series()
            if take() != ")":
                raise CircuitError("Missing ')'")
            return node
        if tok in "+/)":
            raise CircuitError(f"Unexpected '{tok}'")
        if re.fullmatch(r"Q[A-Za-z0-9_]*", tok):          # Q = constant phase element
            tok = "CPE" + tok[1:]
        return tok

    out = series()
    if peek() is not None:
        raise CircuitError(f"Unexpected '{peek()}'")
    return out


def to_paper(string: str) -> str:
    """Internal string -> paper notation (CPE written as Q)."""
    def walk(node, inside_par=False):
        kind, val = node
        if kind == "e":
            lab = val.label
            return ("Q" + lab[3:]) if val.kind == "CPE" else lab
        if kind == "s":
            txt = "+".join(walk(n) for n in val)
            return f"({txt})" if inside_par else txt
        return "/".join(walk(n, True) for n in val) if not inside_par else \
            "(" + "/".join(walk(n, True) for n in val) + ")"
    return walk(_Parser(string).parse())


_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_PARAM_SYMBOL = {"Q": "Q", "n": "n", "R": "R", "tau": "τ", "sigma": "σ", "a": "α",
                 "b": "β", "Rct": "R_ct"}


def pretty_label(label: str, math=False) -> str:
    """R0 -> Rₒ (series/ohmic resistance), R1 -> R₁, CPE2 -> Q₂, Wo1 -> Wo₁."""
    m = _ELEM_RE.match(label)
    if not m:
        return label
    kind, sub = m.group(1), label[len(m.group(1)):]
    if kind == "CPE":
        kind = "Q"
    if math:
        return f"${kind}_{{\\mathrm{{{sub}}}}}$" if sub else f"${kind}$"
    return kind + sub          # plain, as in EC-Lab: R1, Q2


def pretty_param(name: str, math=False) -> str:
    """Parameter name as in EC-Lab: CPE1_Q -> Q1, CPE1_n -> a1, Wo1_tau -> τ(Wo1)."""
    if "_" not in name or _ELEM_RE.match(name.split("_")[0]) is None:
        return pretty_label(name, math)
    lab, pn = name.split("_", 1)
    m = _ELEM_RE.match(lab)
    kind, sub = m.group(1), lab[len(m.group(1)):]
    if kind == "CPE" and pn in ("Q", "n"):
        pn = "a" if pn == "n" else pn          # EC-Lab writes the CPE exponent as a
        if math:
            return f"${pn}_{{\\mathrm{{{sub}}}}}$" if sub else f"${pn}$"
        return pn + sub          # Q1, a1
    sym = _PARAM_SYMBOL.get(pn, pn)
    return f"{sym}({pretty_label(lab, math)})" if not math else \
        f"{sym}({pretty_label(lab, True)})"


def plain_column(col: str) -> str:
    """Results-table column in EC-Lab style: CPE1_Q -> Q1, CPE1_n_err% -> n1_err%,
    R2_Ceff -> R2_Ceff. Other columns are left alone."""
    for suf in ("_err%", "_Ceff", "_fpeak"):
        if col.endswith(suf):
            return plain_column(col[:-len(suf)]) + suf
    head = col.split("_")[0]
    m = _ELEM_RE.match(head)
    if not m or len(head) == len(m.group(1)) or col.count("_") > 1:
        return col                      # R_bulk, sigma_bulk_Scm, T_C …
    if "_" not in col:
        return col                      # R1, W1
    lab, pn = col.split("_")
    if m.group(1) == "CPE" and pn in ("Q", "n"):
        return ec_name(col)             # Q1, a1 (EC-Lab)
    return f"{pn}_{lab}"                # tau_Wo1


def renumber(string: str) -> str:
    """EC-Lab numbering: each element type counted from 1 in the order it
    appears.  Ro+Q1/R1+Q2/R2  ->  R1+Q1/R2+Q2/R3  (internal: R1-p(CPE1,R2)-...)."""
    if is_paper(string):
        string = from_paper(string)
    counts: dict[str, int] = {}

    def walk(node):
        kind, val = node
        if kind == "e":
            counts[val.kind] = counts.get(val.kind, 0) + 1
            return f"{val.kind}{counts[val.kind]}"
        parts = [walk(n) for n in val]
        return "-".join(parts) if kind == "s" else "p(" + ",".join(parts) + ")"
    return walk(_Parser(string).parse())


def ec_name(name: str) -> str:
    """Plain EC-Lab name for saved files: R1, Q1, a1, C2, W1; other element
    parameters as Wo1_R, Wo1_tau. No subscripts, safe for CSV/Excel/Origin."""
    if "_" not in name:
        return name
    lab, pn = name.split("_", 1)
    m = _ELEM_RE.match(lab)
    if m and m.group(1) == "CPE" and pn in ("Q", "n"):
        return ("Q" if pn == "Q" else "a") + lab[3:]
    return name


class Circuit:
    """Parsed equivalent circuit. Accepts the internal form R0-p(R1,CPE1) or
    paper notation R0+Q1/R1."""

    def __init__(self, string: str):
        if is_paper(string):
            string = from_paper(string)
        parser = _Parser(string)
        self.tree = parser.parse()
        self.string = string.replace(" ", "")
        self.elements = parser.elements
        names, units, kinds = [], [], []
        for el in self.elements:
            pnames, punits, pkinds, _ = ELEMENTS[el.kind]
            for pn, pu, pk in zip(pnames, punits, pkinds):
                names.append(el.label if el.n == 1 else f"{el.label}_{pn}")
                units.append(pu)
                kinds.append(pk)
        self.param_names = names
        self.param_units = units
        self.param_kinds = kinds

    def __repr__(self):
        return f"Circuit('{self.string}')"

    @property
    def paper(self) -> str:
        """The circuit in paper notation, e.g. R0+Q1/R1+W1."""
        return to_paper(self.string)

    @property
    def n_params(self):
        return len(self.param_names)

    def impedance(self, params, f):
        params = np.asarray(params, dtype=float)
        if params.size != self.n_params:
            raise ValueError(f"{self} needs {self.n_params} parameters, got {params.size}")
        w = 2 * np.pi * np.asarray(f, dtype=float)
        return np.asarray(_evaluate(self.tree, params, w), dtype=complex)

    def element(self, label) -> Element:
        el = next((e for e in self.elements if e.label == label), None)
        if el is None:
            raise KeyError(f"No element '{label}' in {self}")
        return el

    def element_impedance(self, label, params, f):
        """Impedance of one element, e.g. to subtract an electrode CPE before DRT."""
        el = self.element(label)
        params = np.asarray(params, dtype=float)
        w = 2 * np.pi * np.asarray(f, dtype=float)
        return ELEMENTS[el.kind][3](params[el.start: el.start + el.n], w)

    def resistors(self):
        """Labels of elements that carry a resistance, in circuit order."""
        return [e.label for e in self.elements if e.kind == "R" or e.kind in _TAU_ELEMENTS]

    def resistance_of(self, label, params) -> float:
        el = self.element(label)
        return float(np.asarray(params)[el.start])

    # ------------------------------------------------------------ relaxations

    def _block_info(self, node, p):
        """(R, tau, C_eff) for an RC-type block, or None."""
        if node[0] == "e" and node[1].kind in _TAU_ELEMENTS:
            el = node[1]
            R, tau = p[el.start], p[el.start + 1]
            return R, tau, tau / R, el.label, el.label
        if node[0] == "p" and len(node[1]) == 2 and all(c[0] == "e" for c in node[1]):
            els = [c[1] for c in node[1]]
            kinds = sorted(e.kind for e in els)
            if kinds in (["C", "R"], ["CPE", "R"]):
                r_el = next(e for e in els if e.kind == "R")
                c_el = next(e for e in els if e.kind != "R")
                R = p[r_el.start]
                if c_el.kind == "C":
                    C = p[c_el.start]
                    tau = R * C
                else:
                    Q, n = p[c_el.start], p[c_el.start + 1]
                    tau = (R * Q) ** (1.0 / n)
                    C = (Q * R ** (1.0 - n)) ** (1.0 / n)  # Brug
                return R, tau, C, r_el.label, c_el.label
        return None

    def rc_pairs(self, params):
        """Derived values for every relaxation block.

        Covers p(R,C), p(R,CPE) (Brug effective capacitance) and the tau-based
        elements (K, Zarc, HN, G, Ws, Wo, TLM; C_eff = tau/R).
        Returns {label: {'R', 'C_eff', 'tau', 'f_peak', 'with'}} keyed by the
        resistor (or element) label.
        """
        p = np.asarray(params, dtype=float)
        out = {}

        def walk(node):
            info = self._block_info(node, p)
            if info is not None:
                R, tau, C, rlab, clab = info
                out[rlab] = {"R": R, "C_eff": C, "tau": tau,
                             "f_peak": 1.0 / (2 * np.pi * tau), "with": clab}
                return
            if node[0] != "e":
                for child in node[1]:
                    walk(child)

        walk(self.tree)
        return out

    def swappable_blocks(self):
        """Groups of series-connected blocks with identical structure whose order
        does not change the impedance. Each group: list of parameter-index lists
        plus the nodes, so results can be ordered by time constant."""
        groups = []

        def walk(node):
            if node[0] == "e":
                return
            if node[0] == "s":
                by_sig = {}
                for c in node[1]:
                    if c[0] == "p" or (c[0] == "e" and c[1].kind in _TAU_ELEMENTS):
                        by_sig.setdefault(_signature(c), []).append(c)
                for blocks in by_sig.values():
                    if len(blocks) > 1:
                        groups.append(blocks)
            for c in node[1]:
                walk(c)

        walk(self.tree)
        return groups

    def canonical_order(self, params):
        """Permutation (use as params[perm]) that orders interchangeable blocks
        by increasing time constant, so block 1 is always the fastest arc."""
        p = np.asarray(params, dtype=float)
        perm = np.arange(p.size)
        for blocks in self.swappable_blocks():
            taus = []
            for b in blocks:
                info = self._block_info(b, p)
                taus.append(None if info is None else info[1])
            if any(t is None for t in taus):
                continue
            order = np.argsort(taus)
            idx = [_indices(b) for b in blocks]
            for slot, o in zip(idx, order):
                perm[slot] = idx[o]
        return perm


PRESETS = {
    "Pellet, blocking electrodes (bulk + GB + electrode)": "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3",
    "Pellet, bulk arc out of range (R_b + GB + electrode)": "R0-p(R1,CPE1)-CPE2",
    "Pellet with Zarc elements (tau-based)": "R0-Zarc1-Zarc2-CPE3",
    "Symmetric Na|SE|Na (R_SE + interface)": "L0-R0-p(R1,CPE1)",
    "Symmetric Na|SE|Na (R_SE + 2 interface arcs)": "L0-R0-p(R1,CPE1)-p(R2,CPE2)",
    "Na|SE|Na with diffusion (Wo)": "L0-R0-p(R1,CPE1)-Wo1",
    "Composite electrode, transmission line": "R0-p(R1,CPE1)-TLM1",
    "Randles with Warburg": "R0-p(R1-W1,CPE1)",
    "Dielectric relaxation (HN)": "R0-HN1-CPE1",
}

# candidate models for automatic model selection, solid-electrolyte flavoured
CANDIDATES = [
    "R0-CPE1",
    "R0-p(R1,CPE1)-CPE2",
    "R0-p(R1,CPE1)-p(R2,CPE2)-CPE3",
    "R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)-CPE4",
    "R0-p(R1,CPE1)",
    "R0-p(R1,CPE1)-p(R2,CPE2)",
    "R0-p(R1,CPE1)-p(R2,CPE2)-p(R3,CPE3)",
    "R0-p(R1,CPE1)-Wo1",
]
