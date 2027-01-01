"""OpenEIS desktop application.

Run with   python -m openeis.desktop   or the installed `openeis-desktop` command,
or the OpenEIS.exe built by PyInstaller (see build/).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")

from PySide6.QtCore import QSettings, Qt, QThreadPool, QTimer  # noqa: E402
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence  # noqa: E402
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDockWidget,  # noqa: E402
                               QToolButton,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import __version__  # noqa: E402
from ..circuits import ELEMENT_HELP  # noqa: E402
from ..project import Project, load, save  # noqa: E402
from ..readers import SUPPORTED, read_file, temperature_from_name  # noqa: E402
from .common import Worker, fmt, parse_float, pm, readonly_item, sci  # noqa: E402
from .explorer import ExplorerPanel  # noqa: E402
from .panels_cell import DCPanel, InterfacePanel  # noqa: E402
from .panels_more import MottSchottkyPanel, ResultPreviewPanel  # noqa: E402
from .ribbon import Ribbon  # noqa: E402
from .panels import (DataPanel, DRTPanel, FitPanel, SeriesPanel, SimulatorPanel,  # noqa: E402
                     ValidityPanel)

APP = "OpenEIS"


def file_filter():
    from .. import plugins

    exts = list(SUPPORTED) + [e for e in plugins.READERS if e not in SUPPORTED]
    return "Impedance data (" + " ".join(f"*{e}" for e in exts) + ");;All files (*)"


def latex_html(text):
    """Log line typeset the way LaTeX would print it: 1.359e+05 becomes
    1.359 x 10^5, units upright, symbols such as mu, Omega, sigma, Delta in
    italic maths style where they stand alone. Only the display changes."""
    import html, re
    t = html.escape(str(text))

    def sci(m):
        mant, exp = m.group(1), int(m.group(2))
        if exp == 0:
            return mant
        return f"{mant}&#8239;&times;&#8239;10<sup>{exp}</sup>" if mant not in ("1", "1.0") \
            else f"10<sup>{exp}</sup>"
    t = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)[eE]([+-]?\d+)\b", sci, t)
    t = re.sub(r"\^(-?\d+)", r"<sup>\1</sup>", t)
    t = re.sub(r"(?<![A-Za-z])(μ|σ|τ|α|β|χ|Δ|ε|ρ)(?![A-Za-z])", r"<i>\1</i>", t)
    t = t.replace("  ", "&nbsp;&nbsp;")
    return t


class MainWindow(QMainWindow):
    def __init__(self):
        app = QApplication.instance()
        if app is not None and not getattr(app, "_ui_font_loaded", False):
            from . import theme
            app._ui_font_loaded = theme.load_ui_font(app) or True
        super().__init__()
        self.project = Project()
        self.path: Path | None = None
        self.dirty = False
        self.pool = QThreadPool.globalInstance()
        self._workers = []
        self._stale = set()
        self.bootstraps = {}
        self.settings = QSettings(APP, APP)
        self.setWindowTitle(APP)
        self.resize(1500, 920)
        icon = Path(__file__).with_name("icon.png")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))

        self._build_spectra_dock()
        self._build_log_dock()
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.explorer = ExplorerPanel(self)
        self.data = DataPanel(self)
        self.valid = ValidityPanel(self)
        self.fitp = FitPanel(self)
        self.drt = DRTPanel(self)
        self.series = SeriesPanel(self)
        self.preview = ResultPreviewPanel(self)
        self.iface = InterfacePanel(self)
        self.dc = DCPanel(self)
        self.ms = MottSchottkyPanel(self)
        self.sim = SimulatorPanel(self)
        from .icons import icon

        for w, t, ic in [(self.explorer, "Explorer", "nyquist"),
                         (self.data, "Masking", "mask"),
                         (self.valid, "KK && Z-HIT", "kk"), (self.fitp, "Circuit fit", "autofit"),
                         (self.drt, "DRT", "drt"), (self.series, "Series && Arrhenius", "arrhenius"),
                         (self.preview, "Results", "preview"),
                         (self.iface, "ASR", "asr"), (self.dc, "DC polarization", "dc"),
                         (self.ms, "Mott–Schottky", "ms"), (self.sim, "Simulator", "simulator")]:
            self.tabs.addTab(w, icon(ic), t)
        self.panels = [self.tabs.widget(i) for i in range(self.tabs.count())]
        self.tabs.currentChanged.connect(lambda _: self.refresh_current_tab())
        self.setCentralWidget(self.tabs)
        self._build_menu()
        self._build_ribbon()
        self.shell = None
        if self.ui_style() == "modern":
            from .modern import ModernShell

            self.ribbon_bar.hide()
            self.shell = ModernShell(self)
            self.mode_btn.hide()
            self.menuBar().setCornerWidget(None, Qt.TopRightCorner)
            self.setCentralWidget(self.shell)
        self.watcher = None
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Ready")
        self.resizeDocks([self.log_dock], [110], Qt.Vertical)
        self.resizeDocks([self.spectra_dock], [470], Qt.Horizontal)
        self.setAcceptDrops(True)
        self._stale = set()
        self._restore_graph_style()
        self.set_theme()
        try:
            QApplication.instance().styleHints().colorSchemeChanged.connect(
                self._system_theme_changed)
        except AttributeError:
            pass

    # ------------------------------------------------------------ layout
    def _build_spectra_dock(self):
        dock = QDockWidget("Spectra Explorer", self)
        dock.setObjectName("spectra")
        w = QWidget()
        v = QVBoxLayout(w)
        self.list = QTableWidget(0, 7)
        self.list.setHorizontalHeaderLabels(["Spectrum", "T / °C", "Model", "Fitted",
                                             "Points", "f range / Hz", "χ²"])
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.list_menu)
        self.list.verticalHeader().setVisible(False)
        hh = self.list.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Interactive)
        hh.setSectionResizeMode(2, QHeaderView.Interactive)
        self.list.setColumnWidth(0, 165)
        self.list.setColumnWidth(2, 110)
        self.list.setWordWrap(False)
        self.list.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self.selection_changed)
        self.list.itemChanged.connect(self.item_edited)
        self.list.setToolTip("Ctrl/Shift-click to select several spectra for overlays and "
                             "series fits. Double-click a temperature to edit it. Right-click "
                             "for more.")
        v.addWidget(self.list)
        row = QHBoxLayout()
        b1 = QPushButton("Import…")
        b1.clicked.connect(self.import_files)
        b2 = QPushButton("Remove")
        b2.clicked.connect(self.remove_selected)
        b3 = QPushButton("Select all")
        b3.clicked.connect(self.list.selectAll)
        for b in (b1, b2, b3):
            row.addWidget(b)
        v.addLayout(row)
        form = QFormLayout()
        self.thick = QDoubleSpinBox()
        self.thick.setRange(0.001, 100)
        self.thick.setDecimals(3)
        self.thick.setSuffix(" mm")
        self.diam = QDoubleSpinBox()
        self.diam.setRange(0.01, 200)
        self.diam.setDecimals(2)
        self.diam.setSuffix(" mm")
        self.thick.setValue(self.project.settings["thickness_mm"])
        self.diam.setValue(self.project.settings["diameter_mm"])
        self.geo_lab = QLabel()
        self.geo_lab.setProperty("role", "hint")
        form.addRow("Thickness", self.thick)
        form.addRow("Diameter", self.diam)
        form.addRow(self.geo_lab)
        v.addLayout(form)
        self.thick.valueChanged.connect(self.geometry_changed)
        self.diam.valueChanged.connect(self.geometry_changed)
        w.setMinimumWidth(360)
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.geometry_changed(update=False)
        self.spectra_dock = dock

    def _build_log_dock(self):
        dock = QDockWidget("Log", self)
        dock.setObjectName("log")
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(2000)
        f = self.logbox.font()
        f.setFamilies(["Latin Modern Roman", "CMU Serif", "Cambria", "Times New Roman", "serif"])
        f.setPointSizeF(max(f.pointSizeF(), 10.5))
        self.logbox.setFont(f)
        dock.setWidget(self.logbox)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.log_dock = dock

    def _build_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        self._act(fm, "New project", self.new_project, QKeySequence.New)
        self._act(fm, "Open project…", self.open_project, QKeySequence.Open)
        self._act(fm, "Save project", self.save_project, QKeySequence.Save)
        self._act(fm, "Save project as…", lambda: self.save_project(as_new=True),
                  QKeySequence.SaveAs)
        fm.addSeparator()
        self._act(fm, "Import files…", self.import_files, "Ctrl+I")
        self._act(fm, "Import folder…", self.import_folder)
        self._act(fm, "Load demo data", self.load_demo)
        fm.addSeparator()
        self._act(fm, "Export fits and data (Excel)…", self.export_all)
        fm.addSeparator()
        self._act(fm, "Quit", self.close, QKeySequence.Quit)
        em = mb.addMenu("&Spectra")
        self._act(em, "Read temperatures from names…", self.temps_from_pattern)
        self._act(em, "Rename current…", self.rename_current)
        vm = mb.addMenu("&View")
        vm.addAction(self.spectra_dock.toggleViewAction())
        vm.addAction(self.log_dock.toggleViewAction())
        vm.addSeparator()
        wm = vm.addMenu("Window style")
        g2 = QActionGroup(self)
        for key, label in (("modern", "Modern sidebar"), ("classic", "Classic ribbon")):
            a = QAction(label, self, checkable=True)
            a.setChecked(self.ui_style() == key)
            a.triggered.connect(lambda _=False, k=key: self.set_ui_style(k))
            g2.addAction(a)
            wm.addAction(a)
        tm = vm.addMenu("Theme")
        group = QActionGroup(self)
        group.setExclusive(True)
        self.theme_actions = {}
        for mode, label in (("system", "Follow system"), ("light", "Light"), ("dark", "Dark")):
            a = QAction(label, self, checkable=True)
            a.triggered.connect(lambda _=False, m=mode: self.set_theme(m))
            group.addAction(a)
            tm.addAction(a)
            self.theme_actions[mode] = a
        tm.addSeparator()
        self.light_plots_act = QAction("White plot panels in dark mode", self, checkable=True)
        self.light_plots_act.setToolTip("Keep white plot backgrounds (as in publications) while "
                                        "the window is dark.")
        self.light_plots_act.toggled.connect(lambda on: self.set_theme(light_plots=on))
        tm.addAction(self.light_plots_act)
        # one-click switch in the top-right corner of the menu bar
        self.mode_btn = QToolButton(self)
        self.mode_btn.setCheckable(True)
        self.mode_btn.setAutoRaise(True)
        self.mode_btn.setToolTip("Switch between dark and light mode (Ctrl+Shift+D)")
        self.mode_btn.setStyleSheet("QToolButton { padding: 2px 10px; font-weight: 600; }")
        self.mode_btn.clicked.connect(self.toggle_dark)
        mb.setCornerWidget(self.mode_btn, Qt.TopRightCorner)
        toggle = QAction("Toggle dark mode", self)
        toggle.setShortcut("Ctrl+Shift+D")
        toggle.triggered.connect(self.toggle_dark)
        tm.addAction(toggle)
        self.addAction(toggle)
        hm = mb.addMenu("&Help")
        self._act(hm, "Circuit syntax and elements", self.show_elements)
        self._act(hm, "Supported file formats", self.show_formats)
        self._act(hm, "About OpenEIS", self.about)

    def _restore_graph_style(self):
        import json

        from .. import plotting as P

        txt = self.settings.value("graph_style", "")
        if txt:
            try:
                P.apply_graph_style(json.loads(txt))
            except (ValueError, TypeError):
                pass

    # ------------------------------------------------------------ ribbon
    def _build_ribbon(self):
        from PySide6.QtWidgets import QToolBar

        rb = Ribbon(self)
        self.ribbon = rb
        tb = QToolBar("Ribbon", self)
        tb.setObjectName("RibbonBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.addWidget(rb)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.ribbon_bar = tb
        A = rb.add
        go = self.go

        g = rb.group("Main", "Project")
        A(g, "new", "New", "new", self.new_project, "Start an empty project")
        A(g, "open", "Open", "open", self.open_project, "Open an OpenEIS project (.oeis)")
        A(g, "save", "Save", "save", self.save_project, "Save the project (spectra, masks, fits)")
        g = rb.group("Main", "Data files")
        A(g, "add", "Add", "add", self.import_files, "Import data files (all supported formats)")
        A(g, "addfolder", "Add\nfolder", "folder_import", self.import_folder,
          "Import every data file in a folder (ModuLab projects too)")
        A(g, "wizard", "Import\nwizard", "wizard", self.import_wizard,
          "Read any column-based text file: choose header lines, separator and columns")
        A(g, "demo", "Example\ndata", "demo", self.load_demo, "Synthetic NZSP temperature series")
        A(g, "remove", "Remove", "remove", self.remove_selected, "Remove the selected spectra")
        g = rb.group("Main", "Results")
        A(g, "excel", "Export\nExcel", "excel", self.export_all, "Fit results and data, one sheet "
          "per spectrum")
        A(g, "html", "HTML\nreport", "html", self.html_report, "Summary of every fit as one HTML "
          "page (figures embedded)")
        A(g, "results", "Results\nfolder", "results_folder", lambda: self.fitp.open_dir(),
          "Open the OpenEIS_results folder of the current data")
        g = rb.group("Main", "View")
        A(g, "theme", "Dark /\nlight", "theme", self.toggle_dark, "Switch dark and light mode")
        A(g, "style", "Graph\nstyle", "style", self.graph_style, "Fonts, sizes and colours of "
          "the plots; save and load templates")

        g = rb.group("Data and Quality", "Spectra")
        A(g, "selall", "Select\nall", "select_all", self.list.selectAll, "Select every spectrum")
        A(g, "meta", "Metadata", "metadata", self.edit_metadata, "Temperature and your own "
          "variables (composition, sintering T, bias, time …) for the selected spectra")
        A(g, "temps", "T from\nnames", "temperature", self.temps_from_pattern,
          "Read temperatures from the file names")
        A(g, "sort", "Sort\nspectra", "sort", self.sort_spectra, "Sort by name, temperature or "
          "a variable")
        A(g, "assign", "Assign\nmodel", "assign", lambda: self.fitp.assign_selected(),
          "Give the selected spectra the circuit shown in the Circuit fit tab")
        g = rb.group("Data and Quality", "Data quality")
        A(g, "kk", "Kramers-\nKronig", "kk", lambda: go(self.valid), "Lin-KK test")
        A(g, "zhit", "Z-HIT", "zhit", lambda: go(self.valid), "Z-HIT reconstruction")
        A(g, "drt", "DRT", "drt", lambda: go(self.drt), "Distribution of relaxation times")
        A(g, "kkexp", "Export\nLin-KK", "pdf", lambda: (go(self.valid), self.valid.export()),
          "PDF and CSV of the Lin-KK result for the selected spectrum, saved to "
          "OpenEIS_results next to the data")
        A(g, "screen", "Model\nscreening", "screen", self.screen_models,
          "Fit candidate circuits to the current spectrum and rank them")
        g = rb.group("Data and Quality", "Change spectra")
        A(g, "raw", "Edit raw\ndata", "edit_raw", self.edit_raw, "Edit or delete measured points")
        A(g, "mask", "Mask\npoints", "mask", lambda: go(self.data), "Mask points by clicking, "
          "box or frequency range")
        A(g, "rangesw", "Range\nswitches", "range", lambda: (go(self.data), self.data.range_clean()),
          "Mask range-switch artefacts (Solartron files)")
        A(g, "kkclean", "KK\noutliers", "clean", lambda: (go(self.data), self.data.kk_clean()),
          "Mask isolated bad points found by Lin-KK")
        A(g, "comp", "Compen-\nsation", "compensate", lambda: go(self.data), "Remove stray "
          "capacitance and lead resistance/inductance")

        g = rb.group("Fitting", "Fit")
        A(g, "autofit", "Auto-fit", "autofit", lambda: (go(self.fitp), self.fitp.run_fit(True)),
          "Global search, no starting values needed")
        A(g, "refine", "Refine", "refine", lambda: (go(self.fitp), self.fitp.run_fit(False)),
          "Refine from the values in the table")
        A(g, "test", "Test fit", "testfit", self.test_fit, "Draw the model from the table values "
          "without fitting")
        A(g, "batch", "Fit\nselected", "batch", lambda: (go(self.fitp), self.fitp.run_apply()),
          "Refine every selected spectrum from the table values")
        A(g, "fitwiz", "Fit\nwizard", "wizard_fit", self.fit_wizard, "Clean, choose the model, "
          "fit and evaluate a whole series in one go")
        g = rb.group("Fitting", "Starting values")
        A(g, "circle", "Circle\ntool", "circle", lambda: (go(self.fitp),
                                                          self.fitp.b_circle.setChecked(True)),
          "Click three points on an arc")
        A(g, "line", "Line\ntool", "line", lambda: (go(self.fitp), self.fitp.b_line.setChecked(True)),
          "Click two points on the spur")
        A(g, "library", "Model\nlibrary", "library", lambda: (go(self.fitp), self.fitp.open_library()),
          "Circuits sorted by physical situation")
        g = rb.group("Fitting", "Uncertainty")
        A(g, "boot", "Bootstrap", "bootstrap", lambda: (go(self.fitp), self.fitp.run_bootstrap()),
          "Residual bootstrap errors")
        A(g, "mc", "Monte\nCarlo", "montecarlo", lambda: (go(self.fitp), self.fitp.run_montecarlo()),
          "Monte-Carlo errors from the noise level")
        A(g, "infl", "Parameter\ninfluence", "influence", lambda: self.fitp.show_influence(),
          "How much each parameter shapes the spectrum")
        g = rb.group("Fitting", "Multi-spectrum")
        A(g, "seq", "Series\nfit", "series", lambda: (go(self.series), self.series.fit_sequential()),
          "Fit the selected spectra one after the other")
        A(g, "glob", "Global\nfit", "global", lambda: go(self.series),
          "Shared parameters across spectra (Series tab)")
        A(g, "watch", "Watch\nfolder", "watch", self.watch_folder, "Import, fit and report new "
          "files automatically as the instrument writes them")

        g = rb.group("Fit Results", "Evaluate")
        A(g, "prev", "Result\npreview", "preview", lambda: go(self.preview),
          "Any fit result against temperature or your variables, with fits")
        A(g, "arr", "Arrhenius", "arrhenius", lambda: go(self.series), "Conductivities and "
          "activation energies")
        A(g, "asr", "Interface\nASR", "asr", lambda: go(self.iface), "Area-specific resistance of "
          "symmetric cells")
        A(g, "dcp", "DC polari-\nzation", "dc", lambda: go(self.dc), "σₑ, transference numbers")
        A(g, "ms", "Mott–\nSchottky", "ms", lambda: go(self.ms), "Carrier density and flat-band "
          "potential from a bias series")
        g = rb.group("Fit Results", "Reports")
        A(g, "pdf", "PDF\nreport", "pdf", lambda: self.fitp.report_now(), "Detailed report of the "
          "current fit")
        A(g, "spdf", "Series\nreport", "pdf", lambda: self.series.series_pdf(), "Report of a fitted "
          "series")
        A(g, "html2", "HTML\nreport", "html", self.html_report, "All fits on one page")
        A(g, "excel2", "Excel", "excel", self.export_all, "Fit results and data")

        g = rb.group("Plotting", "Views")
        A(g, "nyq", "Nyquist", "nyquist", lambda: self.explorer_view("Nyquist"), "Data Explorer, "
          "Nyquist plot")
        A(g, "bode", "Bode", "bode", lambda: self.explorer_view("|Z| vs f"), "Data Explorer, "
          "|Z| against f")
        A(g, "ovl", "Overlay", "overlay", lambda: self.explorer_view(overlay=True),
          "Overlay of the selected spectra")
        A(g, "3d", "3D\noverlay", "3d", lambda: self.explorer_view(three=True),
          "Waterfall of the selected spectra against temperature or a variable")
        g = rb.group("Plotting", "Export")
        A(g, "img", "Graph\nimage", "image", self.export_graph, "Save the plot of the current tab "
          "(PNG, SVG, PDF, TIFF)")
        A(g, "cimg", "Circuit\nimage", "circuit", lambda: self.fitp.save_circuit_image(),
          "Save the equivalent circuit as an image")
        A(g, "style2", "Graph\nstyle", "style", self.graph_style, "Graph templates")

        g = rb.group("Extras", "Tools")
        A(g, "sim", "Simulator", "simulator", lambda: go(self.sim), "Simulate and overlay circuits, "
          "add noise, send to the project")
        A(g, "plug", "Plugins", "plugin", self.plugins_dialog, "Readers and circuit elements "
          "written in Python")
        g = rb.group("Extras", "Help")
        A(g, "elements", "Circuit\nsyntax", "circuit", self.show_elements, "Elements and syntax")
        A(g, "formats", "File\nformats", "import", self.show_formats, "Supported formats")
        A(g, "about", "About", "help", self.about, "About OpenEIS")
        rb.setCurrentIndex(0)

    def go(self, panel):
        self.tabs.setCurrentWidget(panel)

    def explorer_view(self, rep=None, overlay=None, three=None):
        e = self.explorer
        self.go(e)
        if rep:
            e.main.choice.setCurrentText(rep)
            e.three.setChecked(False)
        if overlay:
            e.mode.setCurrentIndex(1)
            e.three.setChecked(False)
        if three:
            e.mode.setCurrentIndex(1)
            e.three.setChecked(True)

    def test_fit(self):
        self.go(self.fitp)
        self.fitp.preview.setChecked(True)
        self.fitp.refresh()
        self.statusBar().showMessage("Green dashed curve = model from the table values", 6000)

    def screen_models(self):
        self.go(self.fitp)
        self.fitp.run_rank()

    def list_menu(self, pos):
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        for text, slot in (("Metadata…", self.edit_metadata), ("Edit raw data…", self.edit_raw),
                           ("Assign the current circuit", lambda: self.fitp.assign_selected()),
                           ("Rename…", self.rename_current), ("Sort…", self.sort_spectra),
                           ("Remove", self.remove_selected)):
            m.addAction(text, slot)
        m.exec(self.list.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------ extra tools
    def import_wizard(self):
        from ..output import data_folder
        from .dialogs import ImportWizard

        path, _ = QFileDialog.getOpenFileName(self, "Import wizard: choose a text file",
                                              self.settings.value("last_dir", ""),
                                              "Text (*.txt *.csv *.dat *.tsv *.asc);;All files (*)")
        if not path:
            return
        dlg = ImportWizard(self, path)
        if dlg.exec() and dlg.result_spectra:
            for sp in dlg.result_spectra:
                sp.meta["source_file"] = str(Path(path).resolve())
                sp.meta["source_dir"] = str(data_folder(path))
            self.add_spectra(dlg.result_spectra)
            self.settings.setValue("last_dir", str(Path(path).parent))

    def edit_metadata(self):
        from .dialogs import MetadataDialog

        specs = self.selected() or self.project.spectra
        if not specs:
            return
        dlg = MetadataDialog(self, specs, self.project.variables())
        if dlg.exec():
            self.log(f"Metadata updated for {len(specs)} spectra")
            self.data_changed()

    def edit_raw(self):
        from .dialogs import RawDataDialog

        s = self.current()
        if s is None:
            return
        dlg = RawDataDialog(self, s)
        if dlg.exec() and dlg.out is not None:
            if dlg.copy_btn.isChecked():
                self.add_spectra([dlg.out])
            else:
                i = self.project.spectra.index(s)
                dlg.out.name = s.name
                self.project.spectra[i] = dlg.out
                self.project.fits.pop(s.name, None)
                self.log(f"{s.name}: raw data replaced (its fit was removed)")
                self.data_changed()

    def sort_spectra(self):
        keys = ["Name", "Temperature"] + self.project.variables()
        k, ok = QInputDialog.getItem(self, "Sort spectra", "Sort by", keys, 1, False)
        if not ok:
            return

        def key(s):
            if k == "Name":
                return (0, s.name.lower())
            if k == "Temperature":
                return (s.T_C is None, s.T_C if s.T_C is not None else 0)
            v = s.meta.get("vars", {}).get(k)
            return (v is None, v if isinstance(v, (int, float)) else str(v))

        self.project.spectra.sort(key=key)
        self.data_changed()

    def fit_wizard(self):
        from .. import wizard
        from .dialogs import FitWizardDialog

        sel = [s for s in self.selected() if s.n_active >= 8]
        if not sel:
            QMessageBox.information(self, "Fit wizard", "Select the spectra to evaluate.")
            return
        dlg = FitWizardDialog(self, len(sel), self.project.settings.get("circuit", ""))
        if not dlg.exec():
            return
        kind = dlg.kind.currentData()
        circ = self.project.settings.get("circuit") if dlg.model.currentIndex() == 1 else None
        kk = dlg.kk.isChecked()
        pr = self.project

        def job(progress):
            return wizard.run(sel, kind, circ, pr.thickness_cm, pr.area_cm2, kk=kk,
                              progress=progress)

        def done(out):
            for line in out["log"]:
                self.log(line)
            self.project.assign_model([s.name for s in sel], out["circuit"])
            self.fitp.set_circuit_text(out["circuit"])
            self.record_fits(out["fits"], "fit wizard")
            msg = [f"Circuit: {out['circuit']}"]
            for lab, a in out.get("arrhenius", {}).items():
                msg.append(f"{lab}: Ea = {pm(a['Ea_eV'], a['Ea_err_eV'])} eV, "
                           f"σ(25 °C) = {sci(a['sigma_ref'], 4)} S/cm")
            if "asr" in out:
                d = out["asr"]
                msg.append("ASR: " + ", ".join(f"{v:.4g}" for v in d["ASR_Ohmcm2"]) + " Ω cm²")
            for m_ in msg:
                self.log("Fit wizard: " + m_)
            self.go(self.iface if kind == "symmetric" else self.series)
            QMessageBox.information(self, "Fit wizard", "\n".join(msg))

        self.run_task(job, done, "Fit wizard")

    def auto_fit_new(self, spectra):
        """Fit newly arrived spectra (watch folder) with the current circuit."""
        from ..fitting import fit

        c = self.fitp.circuit
        if c is None:
            return
        last = next((r for s in reversed(self.project.spectra)
                     if (r := self.project.fits.get(s.name)) is not None
                     and r.circuit.string == c.string), None)
        work = [s.active() for s in spectra if s.n_active >= 8]
        opts = self.fitp.fit_options()

        def job(progress):
            out = {}
            for i, a in enumerate(work):
                r = fit(c, a.f, a.Z, p0=None if last is None else last.params, **opts)
                if last is not None and r.chi2 > 5 * last.chi2:
                    g = fit(c, a.f, a.Z, **opts)
                    r = g if g.chi2 < r.chi2 else r
                out[a.name] = r
                progress(i + 1, len(work))
            return out

        self.run_task(job, lambda out: self.record_fits(out, "auto-fit"), "Fitting new data")

    def watch_folder(self):
        from .dialogs import WatchDialog

        if self.watcher is None:
            self.watcher = WatchDialog(self, self)
        self.watcher.show()
        self.watcher.raise_()

    def plugins_dialog(self):
        from .dialogs import PluginsDialog

        PluginsDialog(self).exec()

    def graph_style(self):
        import json

        from .. import plotting as P
        from .dialogs import StyleDialog

        dlg = StyleDialog(self)
        if dlg.exec():
            st = dlg.style()
            P.apply_graph_style(st)
            self.settings.setValue("graph_style", json.dumps(st))
            from .common import PlotCanvas

            PlotCanvas.retheme_all()
            self.refresh_all()

    def html_report(self):
        from ..htmlreport import project_report
        from ..output import stamp

        pr = self.project
        if not pr.fits:
            QMessageBox.information(self, "HTML report", "Fit some spectra first.")
            return
        folder = self.output_dir([s for s in pr.spectra if s.name in pr.fits])
        folder.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "HTML report",
                                              str(folder / f"OpenEIS_summary_{stamp()}.html"),
                                              "HTML (*.html)")
        if not path:
            return

        def done(p):
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            self.report_done([p])
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

        self.run_task(lambda: project_report(path, pr), done, "Writing HTML report")

    def export_graph(self):
        from .common import PlotCanvas

        w = self.tabs.currentWidget()
        canvases = [c for c in w.findChildren(PlotCanvas) if c.isVisible()]
        if not canvases:
            return
        c = max(canvases, key=lambda c: c.width() * c.height())
        s = self.current()
        folder = self.output_dir([s] if s else [])
        folder.mkdir(parents=True, exist_ok=True)
        from ..output import stamp

        name = self.tabs.tabText(self.tabs.currentIndex()).replace("&&", "and").replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save graph", str(folder / f"{name}_{stamp()}.png"),
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;TIFF (*.tif)")
        if path:
            c.fig.savefig(path, dpi=600 if path.lower().endswith((".tif", ".tiff")) else 300)
            self.log(f"Saved {path}")

    # ------------------------------------------------------------ theme
    def set_theme(self, mode=None, light_plots=None):
        from . import theme

        mode = mode or self.settings.value("theme", "system")
        if light_plots is None:
            light_plots = self.settings.value("light_plots", True, type=bool)
        self.settings.setValue("theme", mode)
        self.settings.setValue("light_plots", bool(light_plots))
        scheme = theme.apply(QApplication.instance(), mode, bool(light_plots), self.ui_style())
        if hasattr(self, "theme_actions"):
            self.theme_actions[mode].setChecked(True)
            self.light_plots_act.blockSignals(True)
            self.light_plots_act.setChecked(bool(light_plots))
            self.light_plots_act.blockSignals(False)
        self.scheme = scheme
        if hasattr(self, "mode_btn"):
            self.mode_btn.blockSignals(True)
            self.mode_btn.setChecked(scheme == "dark")
            self.mode_btn.setText("☀  Light mode" if scheme == "dark" else "☾  Dark mode")
            self.mode_btn.blockSignals(False)
        if getattr(self, "shell", None) is not None:
            self.shell.mode.update_mode(scheme)
        self.refresh_all()
        self.fitp.refresh()
        self.statusBar().showMessage(f"Theme: {mode} ({scheme})", 3000)

    def toggle_dark(self):
        self.set_theme("light" if getattr(self, "scheme", "light") == "dark" else "dark")

    def _system_theme_changed(self, *_):
        if self.settings.value("theme", "system") == "system":
            self.set_theme("system")

    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(shortcut)
        menu.addAction(a)
        return a

    # ------------------------------------------------------------ state
    def current(self):
        rows = self.list.selectionModel().selectedRows() if self.list.selectionModel() else []
        r = self.list.currentRow()
        if r < 0 and rows:
            r = rows[0].row()
        if r < 0 or r >= len(self.project.spectra):
            return None
        return self.project.spectra[r]

    def selected(self):
        rows = sorted(i.row() for i in self.list.selectionModel().selectedRows())
        out = [self.project.spectra[r] for r in rows if r < len(self.project.spectra)]
        if not out and self.current() is not None:
            out = [self.current()]
        return out

    def log(self, text):
        self.logbox.appendHtml(latex_html(text))
        self.statusBar().showMessage(text, 6000)

    def mark_dirty(self):
        self.dirty = True
        name = self.path.name if self.path else "untitled"
        self.setWindowTitle(f"{APP} – {name} *")

    # ------------------------------------------------------------ refresh logic
    def refresh_list(self):
        self.list.blockSignals(True)
        sel = {s.name for s in self.selected()} if self.list.rowCount() else set()
        cur = self.current().name if self.current() else None
        self.list.setRowCount(len(self.project.spectra))
        for i, s in enumerate(self.project.spectra):
            self.list.setItem(i, 0, readonly_item(s.name))
            t = QTableWidgetItem("" if s.T_C is None else f"{s.T_C:g}")
            t.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.list.setItem(i, 1, t)
            r = self.project.fits.get(s.name)
            model = self.project.model_of(s.name) or ""
            try:
                from ..circuits import Circuit as _C
                model = _C(model).paper if model else ""
            except Exception:  # noqa: BLE001
                pass
            it = readonly_item(model)
            it.setToolTip(model)
            self.list.setItem(i, 2, it)
            fitted = r is not None and (not model or r.circuit.string == model)
            fi = readonly_item("Yes" if fitted else ("old" if r is not None else "No"))
            fi.setForeground(Qt.darkGreen if fitted else (Qt.darkYellow if r is not None
                                                          else Qt.gray))
            self.list.setItem(i, 3, fi)
            self.list.setItem(i, 4, readonly_item(f"{s.n_active}/{s.f.size}", True))
            a = s.f[s.mask] if s.mask.any() else s.f
            self.list.setItem(i, 5, readonly_item(f"{a.min():.3g} – {a.max():.3g}", True))
            self.list.setItem(i, 6, readonly_item(fmt(r.chi2, 3) if r else "", True))
        self.list.blockSignals(False)
        sm = self.list.selectionModel()
        self.list.blockSignals(True)
        for i, s in enumerate(self.project.spectra):
            if s.name in sel:
                self.list.selectRow(i) if not sm.selectedRows() else sm.select(
                    self.list.model().index(i, 0),
                    sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
            if s.name == cur:
                self.list.setCurrentCell(i, 0, sm.SelectionFlag.NoUpdate)
        self.list.blockSignals(False)
        if self.project.spectra and not self.list.selectionModel().selectedRows():
            self.list.selectRow(0)

    def refresh_current_tab(self):
        w = self.tabs.currentWidget()
        if w in self._stale or True:
            w.refresh()
            self._stale.discard(w)

    def refresh_all(self):
        self._stale = set(self.panels)
        self.refresh_current_tab()

    def selection_changed(self):
        self.refresh_all()
        if getattr(self, "shell", None):
            self.shell.sync()

    def data_changed(self):
        """Call after masks, fits or temperatures change."""
        self.mark_dirty()
        self.refresh_list()
        self.refresh_all()
        if getattr(self, "shell", None):
            self.shell.sync()

    def ui_style(self):
        return self.settings.value("ui_style", "modern")

    def set_ui_style(self, name):
        self.settings.setValue("ui_style", name)
        QMessageBox.information(self, "Window style", "The new window style is used the next "
                                "time OpenEIS starts.")

    def item_edited(self, item):
        if item.column() != 1:
            return
        s = self.project.spectra[item.row()]
        s.T_C = parse_float(item.text())
        self.mark_dirty()
        self.refresh_all()

    def geometry_changed(self, *_, update=True):
        self.project.settings["thickness_mm"] = self.thick.value()
        self.project.settings["diameter_mm"] = self.diam.value()
        a = self.project.area_cm2
        self.geo_lab.setText(f"A = {a:.4f} cm²,  L/A = {self.project.thickness_cm / a:.4f} cm⁻¹")
        if update:
            self.mark_dirty()
            self.refresh_all()

    # ------------------------------------------------------------ fits and reports
    def export_folder(self, spectra):
        """Results folder for an export, never inside OneDrive.

        Normally <data folder>/OpenEIS_results (or the fixed folder from the
        settings). If that lies in OneDrive the user is asked for a local folder;
        returns None when they cancel.
        """
        from ..output import RESULTS, onedrive_root, results_folder

        fixed = self.settings.value("report_dir", "") \
            if self.settings.value("report_location", "data") == "fixed" else None
        target, _ = results_folder(list(spectra), self.path, fixed or None, allow_onedrive=True)
        if not onedrive_root(target):
            return target
        key = str(target)
        if not hasattr(self, "_local_dest"):
            self._local_dest = {}
        if key in self._local_dest:
            return self._local_dest[key]
        QMessageBox.information(
            self, "Results folder",
            f"The data are inside OneDrive:\n{target.parent}\n\nOpenEIS does not write to "
            "OneDrive. Choose a local folder for the results.")
        while True:
            d = QFileDialog.getExistingDirectory(self, "Local folder for the results",
                                                 str(Path.home()))
            if not d:
                self.log("Export cancelled: no local folder chosen")
                return None
            if onedrive_root(d):
                QMessageBox.warning(self, "Results folder",
                                    f"{d} is also inside OneDrive. Choose a local folder.")
                continue
            dest = Path(d) / RESULTS
            self._local_dest[key] = dest
            self.log(f"Results for {target.parent.name} go to {dest} (data are in OneDrive)")
            return dest

    def output_dir(self, spectra=(), quiet=False) -> Path:
        """Results folder for these spectra: <data folder>/OpenEIS_results unless the
        user fixed a folder. OneDrive folders are avoided unless allowed."""
        from ..output import results_folder

        fixed = self.settings.value("report_dir", "") \
            if self.settings.value("report_location", "data") == "fixed" else None
        folder, note = results_folder(
            list(spectra), self.path, fixed or None,
            self.settings.value("allow_onedrive", False, type=bool))
        if note and not quiet:
            self.log(note)
        return folder

    def report_dir(self):
        """Folder shown in the settings box (the current spectrum's results folder)."""
        s = self.current()
        return str(self.output_dir([s] if s else [], quiet=True))

    @staticmethod
    def report_name(name, action=""):
        from ..output import safe_stem, stamp

        act = "".join(ch if ch.isalnum() else "-" for ch in (action or "fit")).strip("-")
        return f"{safe_stem(name)}_{stamp()}_{act}.pdf"

    def record_fits(self, results: dict, action: str):
        """Store fits, extend the refinement history, write reports if enabled."""
        for name, r in results.items():
            r.method = r.method if action in ("auto-fit", "refine") else action
            self.project.record(name, r, action)
            self.bootstraps.pop(name, None)
        self.data_changed()
        if self.settings.value("report_auto", True, type=bool):
            self.make_reports(results)

    def make_reports(self, results: dict, explicit_paths: dict | None = None):
        from ..output import write_fit_outputs
        from ..report import fit_report

        pr = self.project
        jobs = []
        want_csv = self.settings.value("report_csv", True, type=bool)
        for name, r in results.items():
            s = pr.spectrum(name)
            if s is None:
                continue
            path = Path(explicit_paths[name]) if explicit_paths and name in explicit_paths \
                else self.output_dir([s]) / self.report_name(name, r.method)
            boot = self.bootstraps.get(name)
            boot = boot[1] if boot and boot[0] is r else None
            notes = self.fitp.notes.toPlainText() if s is self.current() else ""
            jobs.append((path, s.copy(), r, list(pr.history.get(name, [])), boot, notes))
        geo = (pr.thickness_cm, pr.area_cm2)

        def job(progress):
            out = []
            for i, (path, s, r, hist, boot, notes) in enumerate(jobs):
                path.parent.mkdir(parents=True, exist_ok=True)
                out.append(fit_report(path, s, r, *geo, history=hist, bootstrap=boot,
                                      notes=notes))
                from ..latex import write_fit_tex      # same values, ready for a paper
                write_fit_tex(path.with_suffix(".tex"), s.name, r, *geo, T_C=s.T_C)
                if want_csv:
                    write_fit_outputs(path.parent, path.stem, s, r, *geo)
                progress(i + 1, len(jobs))
            return out

        if jobs:
            self.run_task(job, self.report_done, "Writing PDF report")

    def report_done(self, paths):
        from .. import plotting as P

        # a report draws in the light theme in a worker thread; make sure the
        # window's plots are back in the window's theme
        want = "light" if (self.settings.value("light_plots", True, type=bool)
                           or getattr(self, "scheme", "light") == "light") else "dark"
        if P.THEME != want:
            P.set_theme(want)
        self.refresh_all()
        for p in paths:
            self.log(f"Report saved: {p}")
        if paths:
            self.statusBar().showMessage(f"Saved in {Path(paths[-1]).parent}", 10000)
        if hasattr(self.fitp, "update_dir_label"):
            self.fitp.update_dir_label()

    # ------------------------------------------------------------ tasks
    def run_task(self, fn, on_done, label="Working", *args, **kwargs):
        worker = Worker(fn, *args, **kwargs)
        self._workers.append(worker)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.statusBar().showMessage(label + "…")
        QApplication.setOverrideCursor(Qt.BusyCursor)

        def finish():
            QApplication.restoreOverrideCursor()
            self.progress.hide()
            if worker in self._workers:
                self._workers.remove(worker)

        def ok(result):
            finish()
            try:
                on_done(result)
            except Exception as exc:  # noqa: BLE001
                self.log(f"Error: {exc}")

        def err(tb):
            finish()
            self.log(tb.strip().splitlines()[-1])
            QMessageBox.warning(self, label, tb.strip().splitlines()[-1])

        def prog(i, n):
            self.progress.setRange(0, n)
            self.progress.setValue(i)

        worker.signals.finished.connect(ok)
        worker.signals.error.connect(err)
        worker.signals.progress.connect(prog)
        self.pool.start(worker)

    # ------------------------------------------------------------ files
    def add_spectra(self, spectra):
        if not spectra:
            return
        self.project.add(spectra)
        self.log(f"Added {len(spectra)} spectrum/spectra")
        self.data_changed()
        self.list.selectRow(len(self.project.spectra) - len(spectra))

    def load_paths(self, paths):
        new, errors = [], []
        for p in paths:
            try:
                new += read_file(p)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{Path(p).name}: {exc}")
        for e in errors:
            self.log("Could not read " + e)
        if errors and not new:
            QMessageBox.warning(self, "Import", "\n".join(errors))
        for s in new:
            self.log(f"{s.name}: {s.f.size} points, {s.meta.get('columns', '')}")
            neg = s.Z.real < 0
            if neg.sum() > max(2, 0.05 * s.f.size):
                self.log(f"   Z′ is negative at {int(neg.sum())} points ({s.f[neg].min():.3g}–"
                         f"{s.f[neg].max():.3g} Hz): not physical for a passive sample; check "
                         "the open/short calibration, cabling and that the cell was connected")
            if s.meta.get("range_changes_Hz"):
                self.log(f"   range switch at " + ", ".join(
                    f"{x:.4g} Hz" for x in s.meta["range_changes_Hz"])
                    + " — check those points (Data ▸ Deactivate range-switch artefacts)")
            if s.meta.get("area_cm2") == 0.0001 and s.meta.get("thickness_mm") == 0.001:
                self.log("   ModuLab cell geometry was left at its defaults; enter the pellet "
                         "thickness and diameter in OpenEIS")
        self._geometry_from_files(new)
        self.add_spectra(new)
        if paths:
            self.settings.setValue("last_dir", str(Path(paths[0]).parent))

    def _geometry_from_files(self, spectra):
        """Use the pellet geometry stored in the files (MT-Lab Cell_Spacing/Cell_Area)
        when all new spectra agree and the project still has the default geometry."""
        geos = {(s.meta.get("thickness_mm"), s.meta.get("area_cm2")) for s in spectra
                if s.meta.get("thickness_mm") and s.meta.get("area_cm2")
                and not (s.meta.get("area_cm2") == 0.0001 and s.meta.get("thickness_mm") == 0.001)}
        if len(geos) != 1:
            return
        t, a = geos.pop()
        default = (self.project.settings["thickness_mm"], self.project.settings["diameter_mm"]) == (1.0, 10.0)
        d = 2 * (a * 100 / 3.141592653589793) ** 0.5
        if default or not self.project.spectra:
            self.thick.setValue(t)
            self.diam.setValue(d)
            self.log(f"Pellet geometry from the file: thickness {t:g} mm, area {a:.4g} cm² "
                     f"(diameter {d:.2f} mm)")
        else:
            self.log(f"The files give thickness {t:g} mm and area {a:.4g} cm²; the project "
                     "geometry was left unchanged")

    def import_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Import impedance data",
                                                self.settings.value("last_dir", ""), file_filter())
        self.load_paths(paths)

    def import_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Import folder", self.settings.value("last_dir", ""))
        if not d:
            return
        d = Path(d)
        if (d / "proj.info").exists():          # ModuLab project
            self.load_paths([d / "proj.info"])
        elif (d / "exper.info").exists():       # ModuLab experiment
            self.load_paths([d / "exper.info"])
        else:
            paths = [p for p in sorted(d.iterdir())
                     if p.suffix.lower() in SUPPORTED and p.suffix.lower() not in (".info", ".data")]
            # ModuLab experiments inside this folder
            paths += [sub / "exper.info" for sub in sorted(d.iterdir())
                      if sub.is_dir() and (sub / "exper.info").exists()]
            self.load_paths(paths)

    def load_demo(self):
        from ..demo import demo_series

        self.add_spectra(demo_series())

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls()]
        projects = [p for p in paths if p.lower().endswith(".oeis")]
        if projects:
            self.open_project(projects[0])
        else:
            self.load_paths([p for p in paths if Path(p).is_file()])

    def remove_selected(self):
        for s in self.selected():
            self.project.remove(s.name)
        self.data_changed()

    def rename_current(self):
        s = self.current()
        if s is None:
            return
        new, ok = QInputDialog.getText(self, "Rename", "New name", text=s.name)
        if ok and new and new != s.name:
            old = s.name
            s.name = self.project.unique_name(new)
            self.project.rename(old, s.name)
            self.data_changed()

    def temps_from_pattern(self):
        pat, ok = QInputDialog.getText(
            self, "Temperatures from names",
            "Regular expression with a group named T (optional group 'unit' = C or K).\n"
            "Leave empty for the built-in detection (NZSP_25C, run_m20C, cell_298K).\n"
            "Example for 'S1_T-40_EIS.mpt':   _T(?P<T>-?\\d+)_", text="")
        if not ok:
            return
        n = 0
        for s in self.selected():
            t = temperature_from_name(s.name, pat or None)
            if t is not None:
                s.T_C = t
                n += 1
        self.log(f"Temperatures set for {n} spectra")
        self.data_changed()

    # ------------------------------------------------------------ projects
    def maybe_save(self):
        if not self.dirty or not self.project.spectra:
            return True
        r = QMessageBox.question(self, APP, "Save changes to the current project?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        return r == QMessageBox.Discard

    def new_project(self):
        if not self.maybe_save():
            return
        self.project = Project()
        self.path = None
        self.dirty = False
        self.setWindowTitle(APP)
        self.list.setRowCount(0)
        self.refresh_all()

    def open_project(self, path=None):
        if not self.maybe_save():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open project",
                                                  self.settings.value("last_dir", ""),
                                                  "OpenEIS project (*.oeis)")
        if not path:
            return
        try:
            self.project = load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Open project", str(exc))
            return
        self.path = Path(path)
        self.thick.blockSignals(True)
        self.diam.blockSignals(True)
        self.thick.setValue(self.project.settings["thickness_mm"])
        self.diam.setValue(self.project.settings["diameter_mm"])
        self.thick.blockSignals(False)
        self.diam.blockSignals(False)
        self.geometry_changed(update=False)
        self.fitp.set_circuit_text(self.project.settings.get("circuit", self.fitp.circ.text()))
        self.dirty = False
        self.setWindowTitle(f"{APP} – {self.path.name}")
        self.list.setRowCount(0)
        self.refresh_list()
        self.refresh_all()
        self.log(f"Opened {path}")

    def save_project(self, as_new=False):
        if self.path is None or as_new:
            start = (str(self.output_dir(self.project.spectra, quiet=True) / "project.oeis")
                     if self.project.spectra else self.settings.value("last_dir", "") or "project.oeis")
            path, _ = QFileDialog.getSaveFileName(self, "Save project", start,
                                                  "OpenEIS project (*.oeis)")
            if not path:
                return False
            if not path.lower().endswith(".oeis"):
                path += ".oeis"
            self.path = Path(path)
        save(self.project, self.path)
        self.dirty = False
        self.setWindowTitle(f"{APP} – {self.path.name}")
        self.log(f"Saved {self.path}")
        return True

    def export_all(self):
        import numpy as np
        import pandas as pd

        from ..series import results_table

        pr = self.project
        if not pr.spectra:
            return
        folder = self.output_dir(pr.spectra)
        path, _ = QFileDialog.getSaveFileName(self, "Export", str(folder / "openeis_export.xlsx"),
                                              "Excel (*.xlsx)")
        if not path:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fitted = [s for s in pr.spectra if s.name in pr.fits]
        with pd.ExcelWriter(path) as xw:
            if fitted:
                rows = []
                for s in fitted:
                    r = pr.fits[s.name]
                    df = results_table([s], [r], pr.thickness_cm, pr.area_cm2)
                    df.insert(1, "circuit", r.circuit.paper)
                    from ..circuits import plain_column
                    df = df.rename(columns=plain_column)
                    rows.append(df)
                pd.concat(rows, ignore_index=True).to_excel(xw, sheet_name="fit results", index=False)
            for k, s in enumerate(pr.spectra):
                r = pr.fits.get(s.name)
                d = {"f_Hz": s.f, "Zre_Ohm": s.Z.real, "Zim_Ohm": s.Z.imag,
                     "active": s.mask.astype(int)}
                if r is not None:
                    zf = r.circuit.impedance(r.params, s.f)
                    d["Zre_fit"], d["Zim_fit"] = zf.real, zf.imag
                sheet = f"{k + 1:02d} " + "".join(ch for ch in s.name if ch not in "[]:*?/\\")[:25]
                pd.DataFrame(d).to_excel(xw, sheet_name=sheet, index=False)
        self.log(f"Exported {path}")

    # ------------------------------------------------------------ help
    def show_elements(self):
        lines = ["<b>Circuit syntax</b>: series with '-', parallel with p(A,B,...).",
                 "Each element needs a label: R0, CPE1, Zarc2.<br>",
                 "Example: <code>R0-p(R1,CPE1)-p(R2,CPE2)-CPE3</code><br>", "<table>"]
        for k, v in ELEMENT_HELP.items():
            lines.append(f"<tr><td><b>{k}</b>&nbsp;&nbsp;</td><td>{v}</td></tr>")
        lines.append("</table>")
        QMessageBox.information(self, "Circuit elements", "\n".join(lines))

    def show_formats(self):
        QMessageBox.information(self, "File formats", (
            "<b>Read directly</b><ul>"
            "<li>Solartron <b>SMaRT</b> native data files (Exp*.dat, or any file starting with "
            "SMaRT_Data). A SMaRT <b>.exp</b> set-up file opens its data file if it is in the "
            "same folder.</li>"
            "<li>Solartron <b>ModuLab XM</b>: a whole project folder (proj.info), one "
            "experiment folder (exper.info), the binary *_0.data file or its CSV export</li>"
            "<li>Solartron ZPlot / ZView <b>.z</b></li>"
            "<li>Bio-Logic <b>MTZ-35</b> (MT-Lab <b>.fra</b>): every temperature step becomes a "
            "spectrum, with its measured temperature and the cell thickness and area</li>"
            "<li>Biologic EC-Lab <b>.mpt</b>, <b>.mpr</b></li>"
            "<li>Gamry <b>.DTA</b></li>"
            "<li>Excel <b>.xlsx/.xls</b> (one spectrum per sheet)</li>"
            "<li>Any text/CSV table: Autolab NOVA, Zahner, Ivium, PalmSense, Novocontrol "
            "exports and others</li></ul>"
            "<b>Column detection</b>: frequency with Z′ and Z″ (or −Z″), or |Z| with phase "
            "(degrees or radians). Unicode headers (Z′, Z″, Ω, θ), kΩ/MΩ and kHz/MHz units, "
            "decimal commas and several sweeps per file are handled. The Log shows which "
            "columns were used for every file.<br><br>"
            "<b>DC polarization tab</b>: EC-Lab .mpt (CA/CP), Gamry CHRONOA .DTA, and CSV/TXT or "
            "Excel tables with time and current columns (units s/min/h and A/mA/µA/nA read "
            "from the headers)."))

    def about(self):
        QMessageBox.about(self, "About OpenEIS",
                          f"<b>OpenEIS {__version__}</b><br>Impedance analysis for solid "
                          "electrolytes: circuit fitting with auto-fit, bootstrap errors, "
                          "model ranking and global fits; Lin-KK and Z-HIT; DRT with automatic "
                          "λ; Arrhenius and VFT; interfacial ASR of symmetric cells; DC polarization "
                          "(σₑ, t_ion, Bruce–Vincent t₊).<br><br>Built on NumPy, SciPy, Matplotlib and Qt.")

    def closeEvent(self, e):
        if self.maybe_save():
            e.accept()
        else:
            e.ignore()


def selftest(path=None) -> int:
    """Run the analysis chain without a window; writes openeis_selftest.txt."""
    import tempfile
    import traceback

    import numpy as np
    import pandas as pd

    from ..analysis import rank_models
    from ..demo import CIRCUIT, demo_series
    from ..drt import compute_drt
    from ..fitting import fit
    from ..kk import lin_kk
    from ..project import load as pload, save as psave
    from ..series import arrhenius, fit_series, results_table

    out = Path(path or Path.home() / "openeis_selftest.txt")
    lines = [f"OpenEIS {__version__} self-test"]
    try:
        sp = demo_series()
        r = fit(CIRCUIT, sp[1].f, sp[1].Z)
        lines.append(f"fit chi2 {r.chi2:.3e}, R1 {r.values['R1']:.1f} (true 1857)")
        assert abs(r.values["R1"] / 1857 - 1) < 0.03, "auto-fit result off"
        lines.append(f"Lin-KK {lin_kk(sp[1].f, sp[1].Z, add_capacitance=True).mean_residual_pct:.3f} %")
        from ..report import validity_report
        from ..validity import run_validity, write_validity_csv
        vs = sp[1].copy()
        vs.mask[:2] = False
        vr = run_validity(vs)
        ref = lin_kk(vs.active().f, vs.active().Z)
        assert np.allclose(vr.kk.Z_fit, ref.Z_fit, rtol=1e-10), "Lin-KK workflow mismatch"
        assert np.array_equal(vr.Z.imag, vs.active().Z.imag), "sign of Z'' changed"
        _vt = Path(tempfile.mkdtemp())
        validity_report(_vt / "kk.pdf", vr)
        write_validity_csv(_vt / "kk.csv", vr)
        assert f"# spectrum,{vs.name}" in (_vt / "kk.csv").read_text(encoding="utf-8")
        lines.append(f"Lin-KK export OK ({vr.n_active}/{vr.n_total} points, "
                     f"{vr.kk.mean_residual_pct:.3f} %)")
        d = compute_drt(sp[1].f, r.subtracted(["CPE3"]), lam=1e-2, weight_Z=sp[1].Z)
        lines.append(f"DRT peaks {len(d.peaks)}")
        fits = fit_series(sp, CIRCUIT)
        df = results_table(sp, fits, 0.1, 0.785, {"gb": ["R2"]})
        ea = arrhenius(df.T_C, df.sigma_gb_Scm)["Ea_eV"]
        lines.append(f"GB Ea {ea:.3f} eV (true 0.380)")
        assert abs(ea - 0.38) < 0.01, "series fit result off"
        rank_models(sp[1].f, sp[1].Z, ["R0-p(R1,CPE1)-CPE2", CIRCUIT])
        from ..circuits import Circuit as _C
        from ..library import MODELS
        for m in MODELS:
            _C(m.circuit).impedance(np.ones(_C(m.circuit).n_params) * 0.5, sp[1].f)
        lines.append(f"{len(MODELS)} library models evaluate")
        from ..report import fit_report as _fr
        _fr(Path(tempfile.mkdtemp()) / "r.pdf", sp[1], r, 0.1, 0.785)
        lines.append("PDF report OK")
        from ..interface import asr_table
        from ..dcpol import Chrono, analyse
        from ..report import asr_report, dc_report
        tmp = Path(tempfile.mkdtemp())
        adf = asr_table(sp[:2], fits[:2], 0.785)
        asr_report(tmp / "a.pdf", adf, sp[:2], fits[:2], 0.785)
        t = np.linspace(0, 7200, 500)
        ch = Chrono("dc", t, 1e-9 + 1e-6 * np.exp(-t / 100), np.full(t.size, 0.5))
        dres = analyse(ch, "blocking", thickness_cm=0.1, area_cm2=0.785, sigma_total=1e-4)
        assert abs(dres.I_ss / 1e-9 - 1) < 0.01, "DC polarization result off"
        dc_report(tmp / "d.pdf", ch, dres, 0.1, 0.785)
        lines.append(f"ASR and DC polarization OK (sigma_e {dres.sigma_e:.3e} S/cm)")
        from ..analysis import influence, monte_carlo
        from ..htmlreport import project_report
        from ..mott_schottky import mott_schottky
        mc = monte_carlo(r, n=5)
        assert len(mc["samples"]) >= 4, "Monte Carlo failed"
        influence(r)
        V = np.linspace(-0.5, 0.5, 5)
        msr = mott_schottky(V, 1 / np.sqrt(2 / (1.602e-19 * 10 * 8.854e-14 * 1e18) * (V + 0.7)),
                            1.0, 10)
        assert abs(msr["N_cm3"] / 1e18 - 1) < 0.01, "Mott-Schottky off"
        pr0 = Project()
        pr0.add(sp[:2])
        pr0.fits[sp[1].name] = r
        project_report(tmp / "s.html", pr0)
        lines.append("Monte Carlo, influence, Mott-Schottky and HTML report OK")
        df.to_excel(tmp / "t.xlsx", index=False)
        pd.read_excel(tmp / "t.xlsx")
        pr = Project()
        pr.add(sp)
        psave(pr, tmp / "t.oeis")
        pload(tmp / "t.oeis")
        lines.append("Excel and project files OK")
        lines.append("PASS")
        code = 0
    except Exception:  # noqa: BLE001
        lines.append(traceback.format_exc())
        lines.append("FAIL")
        code = 1
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return code


def run(argv=None):
    argv = sys.argv if argv is None else argv
    if "--selftest" in argv:
        i = argv.index("--selftest")
        return selftest(argv[i + 1] if len(argv) > i + 1 else None)
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(APP)
    app.setOrganizationName(APP)
    app.setStyle("Fusion")
    from .. import plugins

    plugins.load_plugins()
    from .. import user_lib

    elem_errs = user_lib.register_all()          # the user's own elements (My circuits)
    win = MainWindow()
    for e in elem_errs:
        win.log(f"Custom element not loaded: {e}")
    win.show()
    for a in argv[1:]:
        if a.lower().endswith(".oeis"):
            QTimer.singleShot(0, lambda a=a: win.open_project(a))
        elif Path(a).is_file():
            QTimer.singleShot(0, lambda a=a: win.load_paths([a]))
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
