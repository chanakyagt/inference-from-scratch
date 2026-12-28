import ctypes
import ctypes.util
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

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
    newest = max(path.stat().st_mtime for path in (source, *source.parent.glob("*.h")))
    if not library.exists() or library.stat().st_mtime < newest:
        library.parent.mkdir(exist_ok=True)
        flags = [] if WINDOWS else ["-Xcompiler", "-fPIC"]
        subprocess.run(["nvcc", "-O3", "--shared", f"-arch={arch}", "-ccbin", host_compiler(), *flags,
                        "-o", str(library), str(source)], check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(library))


def vector_add(a, b):
    a, b = (np.ascontiguousarray(x, dtype=np.float32) for x in (a, b))
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("vector_add needs two non-empty vectors of equal length")
    out = np.empty_like(a)
    pointers = [x.ctypes.data_as(ctypes.c_void_p) for x in (a, b, out)]
    error = load_kernels("vector_add").vector_add(*pointers, ctypes.c_int(a.size))
    if error:
        raise RuntimeError(f"cuda error {error}")
    return out


def softmax(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or x.size == 0:
        raise ValueError("softmax needs a non-empty [rows, cols] matrix")
    out = np.empty_like(x)
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (x, out)]
    error = load_kernels("row_ops").softmax(*pointers, *map(ctypes.c_int, x.shape))
    if error:
        raise RuntimeError(f"cuda error {error}")
    return out


def rms_norm(x, weight, eps=1e-6):
    x, weight = (np.ascontiguousarray(a, dtype=np.float32) for a in (x, weight))
    if x.ndim != 2 or x.size == 0 or weight.shape != x.shape[1:]:
        raise ValueError("rms_norm needs a non-empty [rows, cols] matrix and a [cols] weight")
    out = np.empty_like(x)
    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (x, weight, out)]
    error = load_kernels("row_ops").rms_norm(*pointers, *map(ctypes.c_int, x.shape), ctypes.c_float(eps))
    if error:
        raise RuntimeError(f"cuda error {error}")
    return out


def matmul(a, b, tiled=True):
    a, b = (np.ascontiguousarray(x, dtype=np.float32) for x in (a, b))
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or 0 in (a.size, b.size):
        raise ValueError("matmul needs non-empty [m, k] and [k, n] matrices")
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.float32)
    pointers = [x.ctypes.data_as(ctypes.c_void_p) for x in (a, b, out)]
    error = load_kernels("matmul").matmul(*pointers, *map(ctypes.c_int, (*a.shape, b.shape[1], tiled)))
    if error:
        raise RuntimeError(f"cuda error {error}")
    return out
