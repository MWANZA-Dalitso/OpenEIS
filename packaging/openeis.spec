# PyInstaller spec for the OpenEIS desktop app.
# Build from the repository root:   pyinstaller packaging/openeis.spec --noconfirm
# Result: dist/OpenEIS/OpenEIS.exe (Windows) or dist/OpenEIS/OpenEIS (Linux/macOS)
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).parent
ICON = ROOT / "openeis" / "desktop" / "icon.ico"

a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "openeis" / "desktop" / "icon.png"), "openeis/desktop"),
           (str(ROOT / "openeis" / "desktop" / "fonts"), "openeis/desktop/fonts")]
          + collect_data_files("scipy.stats"),     # Sobol direction numbers for auto-fit
    hiddenimports=[
        "openeis.desktop.main",
        "scipy.optimize", "scipy.signal", "scipy.interpolate", "scipy.stats",
        "scipy.special._cdflib",
        "matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_pdf",
        "openpyxl", "mpl_toolkits.mplot3d", "openeis.plugins", "openeis.wizard",
        "openeis.htmlreport", "openeis.mott_schottky", "openeis.shapes",
    ],
    excludes=["tkinter", "streamlit", "IPython", "pytest", "PyQt5", "PyQt6", "openeis.app", "pyarrow",
              # Qt modules the app does not use (keeps the download small)
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
              "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.QtQuick",
              "PySide6.QtQuickWidgets", "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
              "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization",
              "PySide6.QtGraphs", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtBluetooth",
              "PySide6.QtPositioning", "PySide6.QtLocation", "PySide6.QtSensors",
              "PySide6.QtSerialPort", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner",
              "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech", "PySide6.QtRemoteObjects"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OpenEIS",
    console=False,
    icon=str(ICON) if sys.platform == "win32" else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="OpenEIS")
