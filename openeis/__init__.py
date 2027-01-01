"""OpenEIS: open impedance-spectroscopy analysis for solid electrolytes.

    from openeis import read_file, Circuit, fit, lin_kk, compute_drt
"""
from .analysis import bootstrap, global_fit, information_criteria, rank_models
from .circuits import CANDIDATES, ELEMENTS, PRESETS, Circuit, CircuitError
from .drt import compute_drt, lambda_sweep, select_lambda
from .fitting import FitResult, autofit, fit
from .kk import kk_filter, lin_kk, zhit
from .project import Project
from .readers import Spectrum, read_file, read_folder, temperature_from_name
from .series import arrhenius, conductivity, fit_series, results_table, vft

__version__ = "0.4.2"
__all__ = [
    "Circuit", "CircuitError", "PRESETS", "CANDIDATES", "ELEMENTS", "Spectrum", "read_file",
    "read_folder", "temperature_from_name", "fit", "autofit", "FitResult", "lin_kk", "zhit",
    "kk_filter", "compute_drt", "lambda_sweep", "select_lambda", "fit_series", "conductivity",
    "arrhenius", "vft", "results_table", "bootstrap", "rank_models", "global_fit",
    "information_criteria", "Project",
]
