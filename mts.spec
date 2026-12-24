# Build the standalone app:   python -m PyInstaller mts.spec --noconfirm
# Windows: dist/Mouse Telemetry Studio/Mouse Telemetry Studio.exe      macOS: dist/Mouse Telemetry Studio.app
import sys
from PyInstaller.utils.hooks import collect_submodules

hidden = collect_submodules("sklearn.ensemble") + collect_submodules("sklearn.tree") + collect_submodules("sklearn.cluster") \
    + collect_submodules("sklearn.decomposition") + collect_submodules("sklearn.neighbors") + collect_submodules("sklearn.utils") \
    + ["sklearn.model_selection", "sklearn.pipeline", "sklearn.preprocessing", "scipy.signal", "scipy.ndimage", "scipy.special.cython_special"]
a = Analysis(["mts.py"], pathex=["."], datas=[("web", "web")], hiddenimports=hidden,
             excludes=["matplotlib", "pandas", "PIL", "IPython", "pytest", "torch", "PyQt5", "PyQt6", "PySide6", "notebook"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Mouse Telemetry Studio", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Mouse Telemetry Studio", upx=False)
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Mouse Telemetry Studio.app", bundle_identifier="org.mousetelemetrystudio.app",
                 info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": "0.9.12"})
