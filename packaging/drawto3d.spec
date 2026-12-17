# PyInstaller one-folder build:  .\.venv\Scripts\pyinstaller packaging\drawto3d.spec --noconfirm
# Output: dist\DrawTo3D\DrawTo3D.exe
from pathlib import Path

ROOT = Path(SPECPATH).parent

# Qt modules DrawTo3D does not use (keeps the build much smaller).
QT_EXCLUDES = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.QtQml",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DExtras", "PySide6.Qt3DInput", "PySide6.Qt3DLogic", "PySide6.Qt3DAnimation",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtSql", "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning",
    "PySide6.QtLocation", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtRemoteObjects", "PySide6.QtScxml",
    "PySide6.QtTextToSpeech", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtTest", "PySide6.QtSpatialAudio",
]

a = Analysis(
    [str(ROOT / "drawto3d_launcher.py")],
    pathex=[str(ROOT)],
    datas=[
        (str(ROOT / "tests" / "data" / "sample_bush.pdf"), "samples"),
        (str(ROOT / "tests" / "data" / "sample_bush.dxf"), "samples"),
    ],
    hiddenimports=["keyring.backends.Windows"],
    excludes=QT_EXCLUDES + ["tkinter", "pytest", "black", "ruff", "IPython", "matplotlib"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DrawTo3D",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DrawTo3D", upx=False)
