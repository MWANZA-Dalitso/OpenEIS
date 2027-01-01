"""Plugins: extra file readers and circuit elements.

Every *.py file in the plugin folder (default <home>/OpenEIS/plugins) is run
when OpenEIS starts. A plugin uses two functions:

    from openeis.plugins import register_reader
    from openeis.circuits import register_element

    def read_myformat(path, name=None):          # returns a list of Spectrum
        ...
    register_reader(".xyz", read_myformat, "My instrument")

    def z_fractal(p, w):                         # p = parameter vector
        return p[0] / (1 + (1j * w * p[1]) ** 0.5)
    register_element("Fr", ("R", "tau"), ("Ohm", "s"), ("R", "tau"), z_fractal,
                     "fractal relaxation (R, tau)", tau_element=True)

Readers registered for an extension are tried before the built-in ones.
"""
from __future__ import annotations

import importlib.util
import traceback
from pathlib import Path

READERS: dict[str, tuple] = {}          # ".ext" -> (function, description, plugin file)
LOADED: list[dict] = []                 # {"file", "ok", "error", "readers", "elements"}
_CURRENT = {"file": None}

EXAMPLE = '''"""Example OpenEIS plugin (rename to .py to activate).

Adds a reader for two-column-pair text files 'f  Zre  Zim' with extension .eis3
and a fractal relaxation element 'Fr' (R, tau).
"""
import numpy as np

from openeis.circuits import register_element
from openeis.plugins import register_reader
from openeis.readers import Spectrum


def read_eis3(path, name=None):
    a = np.loadtxt(path, comments="#")
    return [Spectrum(name or path.name if hasattr(path, "name") else str(path),
                     a[:, 0], a[:, 1] + 1j * a[:, 2])]


register_reader(".eis3", read_eis3, "three-column f, Z', Z'' text")


def z_fractal(p, w):
    return p[0] / (1 + np.sqrt(1j * w * p[1]))


register_element("Fr", ("R", "tau"), ("Ohm", "s"), ("R", "tau"), z_fractal,
                 "fractal relaxation R/(1+sqrt(jw tau))", tau_element=True)
'''


def plugin_dir() -> Path:
    return Path.home() / "OpenEIS" / "plugins"


def register_reader(ext: str, func, description: str = ""):
    ext = ext.lower() if ext.startswith(".") else "." + ext.lower()
    READERS[ext] = (func, description or ext, _CURRENT["file"])
    if LOADED and LOADED[-1]["file"] == _CURRENT["file"]:
        LOADED[-1]["readers"].append(ext)


def load_plugins(folder=None) -> list[dict]:
    """Run every plugin file in `folder`. Errors are recorded, never raised."""
    from . import circuits

    folder = Path(folder) if folder else plugin_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        ex = folder / "example_plugin.py.txt"
        if not ex.exists():
            ex.write_text(EXAMPLE, encoding="utf-8")
    except OSError:
        pass
    for path in sorted(folder.glob("*.py")):
        if any(d["file"] == str(path) for d in LOADED):
            continue
        before = set(circuits.ELEMENTS)
        rec = {"file": str(path), "ok": True, "error": "", "readers": [], "elements": []}
        LOADED.append(rec)
        _CURRENT["file"] = str(path)
        try:
            spec = importlib.util.spec_from_file_location(f"openeis_plugin_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = traceback.format_exc(limit=3)
        finally:
            _CURRENT["file"] = None
        rec["elements"] = sorted(set(circuits.ELEMENTS) - before)
    return LOADED


def reader_for(path):
    return READERS.get(Path(path).suffix.lower())
