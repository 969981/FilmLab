# PyInstaller spec for FilmLab.   Build with:
#   set FILMLAB_FLAVOR=light   (or full)
#   pyinstaller --noconfirm --distpath dist\<flavor> --workpath build\<flavor> packaging\filmlab.spec
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

FLAVOR = os.environ.get("FILMLAB_FLAVOR", "light")
ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [(os.path.join(ROOT, "filmlab", "assets"), "filmlab/assets"),
         (os.path.join(ROOT, "README.md"), ".")]
binaries = collect_dynamic_libs("rawpy")
hiddenimports = ["rawpy", "tifffile", "scipy.optimize", "scipy.signal"]
datas += collect_data_files("rawpy")

AI_PKGS = ["torch", "diffusers", "transformers", "accelerate", "bitsandbytes", "safetensors",
           "tokenizers", "huggingface_hub", "hf_xet", "regex", "sentencepiece"]
QT_UNUSED = ["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
             "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
             "PySide6.Qt3DExtras", "PySide6.Qt3DInput", "PySide6.Qt3DLogic", "PySide6.Qt3DAnimation",
             "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.QtQml",
             "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtCharts",
             "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
             "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning", "PySide6.QtLocation",
             "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtSql", "PySide6.QtTest",
             "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech",
             "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtStateMachine", "PySide6.QtHttpServer"]
excludes = QT_UNUSED + ["tkinter", "matplotlib", "IPython", "pytest", "torchvision", "torchaudio",
                        "tensorboard", "triton", "pypdf"]
module_mode = {}

if FLAVOR == "full":
    for pkg in ["diffusers", "transformers", "accelerate", "bitsandbytes", "safetensors", "tokenizers",
                "huggingface_hub"]:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hiddenimports += h
    hiddenimports += ["torch", "sentencepiece", "regex"]
    # these libraries read their own source code at runtime (lazy imports / inspect)
    module_mode = {"transformers": "pyz+py", "diffusers": "pyz+py", "torch": "pyz+py"}
    # diffusers/transformers verify installed versions of their dependencies via package metadata
    from PyInstaller.utils.hooks import copy_metadata
    for pkg in ["diffusers", "transformers", "accelerate", "bitsandbytes", "torch", "huggingface_hub"]:
        datas += copy_metadata(pkg, recursive=True)
    hiddenimports += ["requests", "filelock", "tqdm", "packaging", "yaml"]
else:
    excludes += AI_PKGS

a = Analysis([os.path.join(ROOT, "run_filmlab.py")], pathex=[ROOT], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=excludes, noarchive=False,
             module_collection_mode=module_mode)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="FilmLab", console=False,
          icon=os.path.join(ROOT, "filmlab", "assets", "filmlab.ico"), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="FilmLab", upx=False)
