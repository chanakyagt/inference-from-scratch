import ctypes
import ctypes.util
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"


def host_compiler():
    if not WINDOWS:
        return shutil.which("g++")
    pattern = "Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"
    roots = [Path(os.environ.get(name, "")) for name in ("ProgramFiles", "ProgramFiles(x86)")]
    return shutil.which("cl") or next((str(p) for root in roots for p in sorted(root.glob(pattern), reverse=True)), None)


def cuda_available():
    driver = ctypes.util.find_library("nvcuda" if WINDOWS else "cuda")
    return bool(shutil.which("nvcc") and host_compiler() and driver and ctypes.CDLL(driver).cuInit(0) == 0)


def load_kernels(name, arch="sm_89"):
    source = ROOT / "kernels" / f"{name}.cu"
    library = ROOT / "build" / f"{name}_{arch}{'.dll' if WINDOWS else '.so'}"
    if not library.exists() or library.stat().st_mtime < source.stat().st_mtime:
        library.parent.mkdir(exist_ok=True)
        flags = [] if WINDOWS else ["-Xcompiler", "-fPIC"]
        subprocess.run(["nvcc", "-O3", "--shared", f"-arch={arch}", "-ccbin", host_compiler(), *flags,
                        "-o", str(library), str(source)], check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(library))
