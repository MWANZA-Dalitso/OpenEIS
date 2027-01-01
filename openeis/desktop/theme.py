"""Light / dark / follow-system themes for the desktop app."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from .. import plotting as P

MODES = ("system", "light", "dark")

# window chrome, matched to the plot surfaces of the two plot themes
DARK = {
    "window": "#202020", "base": "#1a1a19", "alt": "#262624", "button": "#2b2b29",
    "text": "#f0efec", "muted": "#c3c2b7", "disabled": "#7c7b75", "highlight": "#2a78d6",
    "highlight_text": "#ffffff", "link": "#6da7ec", "tooltip": "#2b2b29", "border": "#3a3a37",
    "error": "#e66767", "code": "#6da7ec",
}
LIGHT = {
    "muted": "#52514e", "error": "#d03b3b", "code": "#2a78d6", "border": "#d9d8d3",
}


def system_is_dark(app: QApplication | None = None) -> bool:
    app = app or QApplication.instance()
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:              # Qt < 6.5: judge by the default palette
        return app.palette().color(QPalette.Window).value() < 128


def resolve(mode: str, app=None) -> str:
    """'system' -> 'light' or 'dark' according to the OS setting."""
    if mode == "system":
        return "dark" if system_is_dark(app) else "light"
    return mode


def _dark_palette() -> QPalette:
    c = {k: QColor(v) for k, v in DARK.items()}
    pal = QPalette()
    pal.setColor(QPalette.Window, c["window"])
    pal.setColor(QPalette.WindowText, c["text"])
    pal.setColor(QPalette.Base, c["base"])
    pal.setColor(QPalette.AlternateBase, c["alt"])
    pal.setColor(QPalette.ToolTipBase, c["tooltip"])
    pal.setColor(QPalette.ToolTipText, c["text"])
    pal.setColor(QPalette.Text, c["text"])
    pal.setColor(QPalette.Button, c["button"])
    pal.setColor(QPalette.ButtonText, c["text"])
    pal.setColor(QPalette.BrightText, QColor(DARK["error"]))
    pal.setColor(QPalette.Highlight, c["highlight"])
    pal.setColor(QPalette.HighlightedText, c["highlight_text"])
    pal.setColor(QPalette.Link, c["link"])
    pal.setColor(QPalette.PlaceholderText, c["disabled"])
    pal.setColor(QPalette.Mid, c["border"])
    pal.setColor(QPalette.Dark, QColor("#141413"))
    pal.setColor(QPalette.Light, QColor("#3a3a37"))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        pal.setColor(QPalette.Disabled, role, c["disabled"])
    pal.setColor(QPalette.Disabled, QPalette.Base, c["window"])
    pal.setColor(QPalette.Disabled, QPalette.Button, c["window"])
    return pal


def _light_palette() -> QPalette:
    """Fixed light palette: Fusion's standard palette follows a dark Windows setting,
    which put white text on the light ribbon."""
    c = {"window": "#efefed", "base": "#ffffff", "alt": "#f6f6f4", "button": "#f3f3f1",
         "text": "#1b1b1a", "disabled": "#9b9a95", "highlight": "#2a78d6", "link": "#1f5fb0"}
    pal = QPalette()
    for role, key in ((QPalette.Window, "window"), (QPalette.WindowText, "text"),
                      (QPalette.Base, "base"), (QPalette.AlternateBase, "alt"),
                      (QPalette.ToolTipBase, "base"), (QPalette.ToolTipText, "text"),
                      (QPalette.Text, "text"), (QPalette.Button, "button"),
                      (QPalette.ButtonText, "text"), (QPalette.Highlight, "highlight"),
                      (QPalette.Link, "link"), (QPalette.PlaceholderText, "disabled")):
        pal.setColor(role, QColor(c[key]))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        pal.setColor(QPalette.Disabled, role, QColor(c["disabled"]))
    return pal


def _stylesheet(scheme: str) -> str:
    t = DARK if scheme == "dark" else {**LIGHT}
    sheet = f"""
        QLabel[role="hint"] {{ color: {t['muted']}; }}
        QLabel[role="error"] {{ color: {t['error']}; }}
        QLabel[role="code"] {{ color: {t['code']}; font-family: Consolas, "DejaVu Sans Mono", monospace; }}
    """
    rb = {"light": dict(bg="#f4f7fb", page="#f9fbfd", line="#d5dde8", hover="#dbe8f8",
                        press="#c3d8f2", title="#5d6b7d", tab="#1f3b63", tabsel="#ffffff",
                        bar="#e8eef6", text="#1b1b1a"),
          "dark": dict(bg="#232322", page="#262624", line="#3a3a37", hover="#33435a",
                       press="#2a4a74", title="#a9a89f", tab="#d9e6f7", tabsel="#2b2b29",
                       bar="#1d1d1c", text="#f0efec")}[scheme]
    sheet += f"""
        QToolBar#RibbonBar {{ background: {rb['bar']}; border: 0; padding: 0; spacing: 0; }}
        QTabWidget#Ribbon::pane {{ background: {rb['page']}; border: 0;
                                  border-top: 1px solid {rb['line']};
                                  border-bottom: 1px solid {rb['line']}; }}
        QTabWidget#Ribbon > QTabBar::tab {{ padding: 4px 14px; margin-right: 2px;
                                  color: {rb['tab']}; background: transparent; border: 0; }}
        QTabWidget#Ribbon > QTabBar::tab:selected {{ background: {rb['page']};
                                  border: 1px solid {rb['line']}; border-bottom: 0;
                                  font-weight: 600; }}
        QTabWidget#Ribbon > QTabBar::tab:hover:!selected {{ background: {rb['hover']}; }}
        QWidget#RibbonPage {{ background: {rb['page']}; }}
        QFrame#RibbonGroup {{ border-right: 1px solid {rb['line']}; background: transparent; }}
        QLabel#RibbonGroupTitle {{ color: {rb['title']}; font-size: 11px; padding-bottom: 1px; }}
        QToolButton#RibbonButton {{ color: {rb['text']}; border: 1px solid transparent;
                                   border-radius: 3px;
                                   padding: 2px 3px; font-size: 11px; }}
        QToolButton#RibbonButton:hover {{ background: {rb['hover']}; border-color: {rb['line']}; }}
        QToolButton#RibbonButton:pressed, QToolButton#RibbonButton:checked {{
                                   background: {rb['press']}; }}
        QTabWidget#MainTabs > QTabBar::tab {{ padding: 5px 10px; }}
        QToolBar QToolButton {{ color: {rb['text']}; }}
        QDockWidget::title {{ color: {rb['text']}; background: {rb['bar']}; padding: 4px 6px; font-weight: 600; }}
    """
    if scheme == "dark":
        sheet += f"""
        QToolTip {{ color: {t['text']}; background: {t['tooltip']}; border: 1px solid {t['border']}; }}
        QGroupBox {{ border: 1px solid {t['border']}; border-radius: 4px; margin-top: 10px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 3px; }}
        QHeaderView::section {{ background: {t['button']}; color: {t['text']};
                                border: 0; border-right: 1px solid {t['border']};
                                border-bottom: 1px solid {t['border']}; padding: 3px; }}
        QTableView {{ gridline-color: {t['border']}; }}
        QTabBar::tab:selected {{ color: {t['link']}; }}
        """
    return sheet


MODERN = {
    "light": dict(bg="#f3f2ef", side="#f3f2ef", page="#ffffff", line="#e4e2dd",
                  text="#1d1d1f", muted="#6e6e73", sel="#ffffff", field="#e9e7e3",
                  card="#ffffff", col="#f6f5f2", dark="#141414", dark_t="#ffffff",
                  hover="#e9e7e3", accent="#2f6fdb",
                  none=("#ececec", "#555555"), ok=("#dff3e6", "#1b7a4a"),
                  bad=("#fde3e3", "#b03030"), fit=("#ece6ff", "#5b3fc4")),
    "dark": dict(bg="#18181a", side="#18181a", page="#222225", line="#333336",
                 text="#f2f2f4", muted="#9a9aa0", sel="#2c2c30", field="#2a2a2d",
                 card="#2a2a2d", col="#1f1f22", dark="#f2f2f4", dark_t="#141414",
                 hover="#2c2c30", accent="#5b9bff",
                 none=("#333336", "#c7c7cc"), ok=("#1f4a36", "#8be0b4"),
                 bad=("#4d2323", "#ffb3b3"), fit=("#33295c", "#c9b8ff")),
}


def _modern_sheet(scheme: str) -> str:
    c = MODERN[scheme]
    pills = "".join(
        f"QLabel#Pill[kind=\"{k}\"] {{ background: {c[n][0]}; color: {c[n][1]}; }}"
        for k, n in (("none", "none"), ("pass", "ok"), ("fail", "bad"), ("fit", "fit")))
    return f"""
    QMainWindow, QWidget#ModernShell {{ background: {c['bg']}; }}
    QFrame#Sidebar {{ background: {c['side']}; border-right: 1px solid {c['line']}; }}
    QFrame#Sidebar QLabel, QFrame#Right QLabel {{ background: transparent; color: {c['text']}; }}
    QLabel#AppTitle {{ font-size: 15px; font-weight: 700; }}
    QLabel#Muted {{ color: {c['muted']}; font-size: 12px; }}
    QFrame#Sidebar QLabel#Muted, QFrame#Right QLabel#Muted {{ color: {c['muted']}; }}
    QLineEdit#Search {{ background: {c['field']}; border: 0; border-radius: 9px;
                        padding: 7px 10px; color: {c['text']}; }}
    QListWidget#Nav {{ background: transparent; border: 0; outline: 0; color: {c['text']};
                       font-size: 13px; }}
    QListWidget#Nav::item {{ padding: 4px 8px; border-radius: 8px; margin: 1px 0; }}
    QListWidget#Nav::item:disabled {{ color: {c['muted']}; padding-top: 8px; }}
    QListWidget#Nav::item:selected {{ background: {c['sel']}; color: {c['text']};
                                      border: 1px solid {c['line']}; }}
    QListWidget#Nav::item:hover:!selected:enabled {{ background: {c['hover']}; }}
    QLabel#SideHeader {{ color: {c['muted']}; font-size: 12px; padding: 6px 2px 2px 2px; }}
    QFrame#Sidebar QLabel#SideHeader {{ color: {c['muted']}; }}
    QWidget#SideSpectra {{ background: transparent; }}
    QWidget#SideSpectra QTableWidget {{ background: {c['page']}; border: 1px solid {c['line']};
                                        border-radius: 10px; color: {c['text']};
                                        gridline-color: transparent;
                                        selection-background-color: {c['accent']}; }}
    QWidget#SideSpectra QHeaderView::section {{ background: {c['page']}; color: {c['muted']};
                                                border: 0; padding: 4px; }}
    QToolButton#SideButton {{ border: 0; padding: 5px 8px; border-radius: 8px;
                              color: {c['text']}; background: transparent; }}
    QToolButton#SideButton:hover {{ background: {c['hover']}; }}
    QFrame#Right {{ background: {c['bg']}; }}
    QFrame#TopBar {{ background: {c['bg']}; border-bottom: 1px solid {c['line']}; }}
    QLabel#Crumb {{ color: {c['muted']}; font-size: 13px; }}
    QFrame#Right QLabel#Crumb {{ color: {c['muted']}; }}
    QPushButton#Light {{ background: {c['page']}; border: 1px solid {c['line']};
                         border-radius: 9px; padding: 6px 12px; color: {c['text']}; }}
    QPushButton#Light:hover {{ background: {c['hover']}; }}
    QPushButton#Light:checked {{ background: {c['hover']}; border: 1px solid {c['accent']}; }}
    QPushButton#Dark {{ background: {c['dark']}; color: {c['dark_t']}; border: 0;
                        border-radius: 9px; padding: 7px 14px; font-weight: 600; }}
    QFrame#Page {{ background: {c['page']}; border: 1px solid {c['line']}; border-radius: 16px; }}
    QFrame#Page QLabel {{ background: transparent; color: {c['text']}; }}
    QLabel#Hello {{ font-size: 22px; font-weight: 600; }}
    QLabel#Section {{ font-size: 15px; font-weight: 600; }}
    QTabWidget#MainTabs::pane {{ border: 0; background: transparent; }}
    QFrame#Card {{ background: {c['card']}; border: 1px solid {c['line']}; border-radius: 12px; }}
    QFrame#Card QLabel {{ background: transparent; color: {c['text']}; }}
    QToolButton#ModeBtn {{ border: none; border-radius: 16px; background: transparent; }}
    QToolButton#ModeBtn:hover {{ background: rgba(127,127,127,0.15); }}
    QLabel#CardValue {{ font-size: 17px; font-weight: 600; }}
    QLabel#CardTitle {{ color: {c['muted']}; font-size: 12px; }}
    QFrame#Card QLabel#CardTitle {{ color: {c['muted']}; }}
    QPushButton#CardLink {{ border: 0; background: transparent; color: {c['text']};
                            font-size: 12px; padding: 2px; }}
    QPushButton#CardLink:hover {{ text-decoration: underline; }}
    QFrame#Column {{ background: {c['col']}; border: 1px solid {c['line']}; border-radius: 12px; }}
    QListWidget#ColumnList {{ background: transparent; border: 0; outline: 0; color: {c['text']}; }}
    QListWidget#ColumnList::item {{ background: {c['card']}; border: 1px solid {c['line']};
                                    border-radius: 10px; padding: 8px; margin: 3px 0; }}
    QListWidget#ColumnList::item:selected {{ border: 1px solid {c['accent']}; color: {c['text']}; }}
    /* ---- every view inside the page: same card language as the KK view ---- */
    QFrame#Page QScrollArea {{ background: transparent; border: 0; }}
    QFrame#Page QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QFrame#Page QGroupBox {{ background: {c['card']}; border: 1px solid {c['line']};
                             border-radius: 12px; margin-top: 20px; padding: 6px 4px 4px 4px; }}
    QFrame#Page QGroupBox::title {{ subcontrol-origin: margin; left: 4px; top: 2px;
                                    padding: 0 2px; color: {c['text']}; font-weight: 600; }}
    QFrame#Page QPushButton {{ background: {c['page']}; border: 1px solid {c['line']};
                               border-radius: 8px; padding: 4px 8px; color: {c['text']}; }}
    QFrame#Page QPushButton:hover {{ background: {c['hover']}; }}
    QFrame#Page QPushButton:disabled {{ color: {c['muted']}; }}
    QFrame#Page QPushButton#Dark {{ background: {c['dark']}; color: {c['dark_t']}; border: 0;
                                    font-weight: 600; }}
    QFrame#Page QLineEdit, QFrame#Page QComboBox, QFrame#Page QSpinBox,
    QFrame#Page QDoubleSpinBox {{ background: {c['page']}; border: 1px solid {c['line']};
                                  border-radius: 7px; padding: 2px 5px; color: {c['text']}; }}
    QFrame#Page QLineEdit:focus, QFrame#Page QComboBox:focus, QFrame#Page QSpinBox:focus,
    QFrame#Page QDoubleSpinBox:focus {{ border: 1px solid {c['accent']}; }}
    QFrame#Page QComboBox::drop-down {{ border: 0; width: 20px; }}
    QFrame#Page QTableWidget, QFrame#Page QListWidget, QFrame#Page QTextEdit,
    QFrame#Page QPlainTextEdit {{ background: {c['page']}; border: 1px solid {c['line']};
                                  border-radius: 10px; color: {c['text']};
                                  gridline-color: {c['line']}; }}
    QFrame#Page QHeaderView::section {{ background: {c['card']}; color: {c['muted']};
                                        border: 0; border-bottom: 1px solid {c['line']};
                                        padding: 4px 6px; }}
    QFrame#Page QSplitter::handle {{ background: transparent; width: 10px; }}
    QLabel#Pill {{ border-radius: 11px; padding: 3px 10px; font-size: 12px; }}
    {pills}
    QLabel#Badge {{ background: {c['field']}; color: {c['muted']}; border-radius: 9px;
                    padding: 1px 7px; font-size: 11px; }}
    QFrame#Page QLabel#Badge {{ color: {c['muted']}; }}
    QPushButton#Dark:hover {{ background: #333333; }}
    """


UI_FONT = "Plus Jakarta Sans"


def load_ui_font(app: QApplication) -> str:
    """Register the bundled Plus Jakarta Sans (SIL OFL, see fonts/OFL.txt) and
    make it the application font. Plots and the log keep the LaTeX style."""
    from pathlib import Path

    from PySide6.QtGui import QFont, QFontDatabase
    fams = set()
    for f in sorted((Path(__file__).parent / "fonts").glob("*.ttf")):
        i = QFontDatabase.addApplicationFont(str(f))
        if i >= 0:
            fams.update(QFontDatabase.applicationFontFamilies(i))
    if fams:
        fam = UI_FONT if UI_FONT in fams else sorted(fams)[0]
        font = QFont(fam)
        font.setPointSizeF(max(app.font().pointSizeF(), 9.5))
        app.setFont(font)
        return fam
    return ""


def apply(app: QApplication, mode: str, light_plots: bool = False, style: str = "classic") -> str:
    """Apply the UI theme and the matching plot theme. Returns 'light' or 'dark'."""
    if not getattr(app, "_ui_font_loaded", False):
        app._ui_font_loaded = load_ui_font(app) or True
    scheme = resolve(mode, app)
    app.setStyle("Fusion")
    if scheme == "dark":
        app.setPalette(_dark_palette())
    else:
        app.setPalette(_light_palette())
    app.setStyleSheet(_stylesheet(scheme) + (_modern_sheet(scheme) if style == "modern" else ""))
    P.set_theme("light" if (light_plots or scheme == "light") else "dark")
    from .common import PlotCanvas

    PlotCanvas.retheme_all()
    return scheme
