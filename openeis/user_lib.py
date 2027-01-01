"""The user's own circuit library ("My circuits") and custom elements.

Stored as one JSON file in the local application-data folder
(Windows: %LOCALAPPDATA%\\OpenEIS\\my_library.json), never in OneDrive.
The file can be exported and imported to share circuits with colleagues.

A circuit entry:
    {"name", "category", "circuit", "description",
     "start": {param: value}, "fixed": [param, ...]}

A custom element entry (Z written as a formula of w and its parameters):
    {"kind", "params", "units", "kinds", "formula", "help", "tau_element"}
Formulas go through an AST whitelist, so a library file cannot run code.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np

VERSION = 1
KINDS = ("R", "C", "L", "Q", "n", "tau", "b")      # bound kinds known to the fitter


def default_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    p = root / "OpenEIS" / "my_library.json"
    if "onedrive" in str(p).lower():                 # never keep it in OneDrive
        p = Path.home() / ".openeis" / "my_library.json"
    return p


PATH = default_path()


# ------------------------------------------------------------------ file
def load(path: Path | None = None) -> dict:
    p = Path(path or PATH)
    if not p.exists():
        return {"version": VERSION, "circuits": [], "elements": []}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": VERSION, "circuits": [], "elements": []}
    d.setdefault("circuits", [])
    d.setdefault("elements", [])
    return d


def save(lib: dict, path: Path | None = None) -> Path:
    p = Path(path or PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(lib, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


# ------------------------------------------------------------------ circuits
def check_circuit(text: str):
    from .circuits import Circuit

    return Circuit(text)          # raises CircuitError with a readable message


def add_circuit(name, circuit, category="My circuits", description="", start=None,
                fixed=None, path=None) -> dict:
    name = (name or "").strip()
    if not name:
        raise ValueError("Give the circuit a name.")
    c = check_circuit(circuit)
    start = {k: float(v) for k, v in (start or {}).items()
             if k in c.param_names and v is not None and np.isfinite(v)}
    entry = {"name": name, "category": (category or "My circuits").strip(),
             "circuit": c.string, "description": description.strip(),
             "start": start, "fixed": [k for k in (fixed or []) if k in c.param_names]}
    lib = load(path)
    lib["circuits"] = [e for e in lib["circuits"] if e["name"] != name] + [entry]
    save(lib, path)
    return entry


def remove_circuit(name, path=None):
    lib = load(path)
    lib["circuits"] = [e for e in lib["circuits"] if e["name"] != name]
    save(lib, path)


def circuits(path=None) -> list[dict]:
    return load(path)["circuits"]


# ------------------------------------------------------------------ elements
_FUNCS = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log, "tanh": np.tanh,
          "sinh": np.sinh, "cosh": np.cosh, "coth": lambda x: 1 / np.tanh(x),
          "abs": np.abs, "pi": np.pi}
_OK = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
       ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)


def compile_formula(formula: str, params):
    """Turn 'R/(1+(j*w*tau)**n)' into f(p, w). Only arithmetic, w, j, the
    parameters and sqrt/exp/log/tanh/sinh/cosh/coth/abs/pi are allowed."""
    src = formula.strip().replace("^", "**")
    if src.lower().startswith("z") and "=" in src:
        src = src.split("=", 1)[1]
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Formula syntax: {exc.msg}") from None
    allowed = set(params) | {"w", "j"} | set(_FUNCS)
    for node in ast.walk(tree):
        if not isinstance(node, _OK):
            raise ValueError(f"Not allowed in a formula: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in allowed:
            raise ValueError(f"Unknown name '{node.id}'. Use w, j, the parameters "
                             f"({', '.join(params)}) and {', '.join(sorted(_FUNCS))}.")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name)
                                               and node.func.id in _FUNCS):
            raise ValueError("Only sqrt, exp, log, tanh, sinh, cosh, coth and abs can be called")
    code = compile(tree, "<formula>", "eval")
    names = list(params)

    def f(p, w):
        env = dict(_FUNCS, w=np.asarray(w, float), j=1j)
        env.update({n: p[i] for i, n in enumerate(names)})
        return np.asarray(eval(code, {"__builtins__": {}}, env), complex) * np.ones_like(w)
    return f


def test_element(entry, f=np.logspace(-2, 6, 60)):
    """Evaluate with typical values; returns Z. Raises if non-finite."""
    typ = {"R": 1e3, "C": 1e-9, "L": 1e-6, "Q": 1e-9, "n": 0.8, "tau": 1e-4, "b": 0.7}
    func = compile_formula(entry["formula"], entry["params"])
    p = np.array([typ[k] for k in entry["kinds"]], float)
    with np.errstate(all="ignore"):
        Z = func(p, 2 * np.pi * np.asarray(f))
    if Z.shape != np.shape(f) or not np.all(np.isfinite(Z)):
        raise ValueError("The formula gives non-finite values for typical parameters.")
    return Z


def validate_element(kind, params, units, kinds, formula, path=None):
    import re

    from .circuits import BUILTIN_ELEMENTS

    if not re.fullmatch(r"[A-Z][A-Za-z]*", kind or ""):
        raise ValueError("Element type: letters only, starting with a capital (e.g. Jm).")
    if len(params) == 0 or not (len(params) == len(units) == len(kinds)):
        raise ValueError("Every parameter needs a name, a unit and a kind.")
    for p_ in params:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", p_) or p_ in ("w", "j") or p_ in _FUNCS:
            raise ValueError(f"Bad parameter name '{p_}'.")
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise ValueError(f"Kind must be one of {', '.join(KINDS)}.")
    entry = {"kind": kind, "params": list(params), "units": list(units),
             "kinds": list(kinds), "formula": formula}
    test_element(entry)
    if kind in BUILTIN_ELEMENTS:
        raise ValueError(f"'{kind}' is a built-in element; choose another name.")
    return entry


def add_element(kind, params, units, kinds, formula, help_text="", tau_element=False,
                path=None) -> dict:
    entry = validate_element(kind, params, units, kinds, formula, path)
    entry.update(help=help_text or formula, tau_element=bool(tau_element))
    lib = load(path)
    lib["elements"] = [e for e in lib["elements"] if e["kind"] != kind] + [entry]
    save(lib, path)
    register(entry)
    return entry


def remove_element(kind, path=None):
    lib = load(path)
    lib["elements"] = [e for e in lib["elements"] if e["kind"] != kind]
    save(lib, path)


def register(entry):
    from .circuits import register_element

    register_element(entry["kind"], tuple(entry["params"]), tuple(entry["units"]),
                     tuple(entry["kinds"]),
                     compile_formula(entry["formula"], entry["params"]),
                     entry.get("help") or entry["formula"],
                     tau_element=bool(entry.get("tau_element")))


def register_all(path=None) -> list[str]:
    """Register every saved custom element; returns problems (never raises)."""
    errs = []
    for e in load(path)["elements"]:
        try:
            register(e)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{e.get('kind')}: {exc}")
    return errs


# ------------------------------------------------------------------ sharing
def export_to(dest, path=None) -> Path:
    lib = load(path)
    dest = Path(dest)
    dest.write_text(json.dumps(lib, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def import_from(src, path=None) -> tuple[int, int, list[str]]:
    """Merge circuits and elements from a shared file. Same names are replaced.
    Elements are checked first; circuits are checked after the new elements exist."""
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    n_el, n_c, errs = 0, 0, []
    for e in d.get("elements", []):
        try:
            add_element(e["kind"], e["params"], e["units"], e["kinds"], e["formula"],
                        e.get("help", ""), e.get("tau_element", False), path)
            n_el += 1
        except Exception as exc:  # noqa: BLE001
            errs.append(f"element {e.get('kind')}: {exc}")
    for c in d.get("circuits", []):
        try:
            add_circuit(c["name"], c["circuit"], c.get("category", "My circuits"),
                        c.get("description", ""), c.get("start"), c.get("fixed"), path)
            n_c += 1
        except Exception as exc:  # noqa: BLE001
            errs.append(f"circuit {c.get('name')}: {exc}")
    return n_c, n_el, errs
