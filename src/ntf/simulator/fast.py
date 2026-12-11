"""fast.cpp, compiled on first use with the system C++ compiler and loaded with ctypes (no extra packages).

`lib` is None when it cannot be built; simulator.py then uses its numpy code, which gives the same results.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("fast.cpp")
LIBRARY = SOURCE.with_name(f"fast-{hashlib.sha1(SOURCE.read_bytes()).hexdigest()[:12]}.so")  # gitignored (*.so)


def _load():
    if not LIBRARY.exists():
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=SOURCE.parent)
        os.close(fd)
        try:
            subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC", str(SOURCE),
                            "-o", tmp], check=True, capture_output=True, text=True)
            os.replace(tmp, LIBRARY)  # in one move, so parallel workers never load a half-written file
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    lib = ctypes.CDLL(str(LIBRARY))
    i32, i64, f64 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.int32, np.int64, np.float64))
    lib.route.restype = ctypes.c_void_p
    lib.route.argtypes = [ctypes.c_int32, ctypes.c_int32, i32, i32, f64, np.ctypeslib.ndpointer(np.bool_)]
    lib.routing_sizes.argtypes = [ctypes.c_void_p, i64]
    lib.routing_copy.argtypes = [ctypes.c_void_p, i64, f64, i64, i32, i32, i32, f64]
    lib.routing_free.argtypes = [ctypes.c_void_p]
    lib.overload.restype = ctypes.c_int32
    lib.overload.argtypes = [ctypes.c_int32, ctypes.c_int64, i64, i32, i64, f64, f64, f64, f64, ctypes.c_double,
                             ctypes.c_int32, f64, f64]
    return lib


try:
    lib = _load()
except (OSError, subprocess.CalledProcessError) as e:
    warnings.warn(f"C++ backend unavailable, using the slower numpy code: {getattr(e, 'stderr', None) or e}")
    lib = None


def route(n, links, weights, awake):
    """Equal-cost shortest paths over the awake links (bool per link). Paths: pair, share, and their links
    links[start[q]:start[q + 1]]; R (links x pairs) in CSC form: column, row, value."""
    src, dst = (np.ascontiguousarray(links[:, i], dtype=np.int32) for i in (0, 1))
    r = lib.route(n, len(links), src, dst, np.ascontiguousarray(weights, dtype=np.float64), awake)
    try:
        sizes = np.zeros(3, dtype=np.int64)
        lib.routing_sizes(r, sizes)
        paths, hops, nnz = sizes.tolist()
        out = {"pair": np.empty(paths, dtype=np.int64), "share": np.empty(paths),
               "start": np.empty(paths + 1, dtype=np.int64), "links": np.empty(hops, dtype=np.int32),
               "column": np.empty(n * n + 1, dtype=np.int32), "row": np.empty(nnz, dtype=np.int32),
               "value": np.empty(nnz)}
        lib.routing_copy(r, *out.values())
    finally:
        lib.routing_free(r)
    return out


def overload(od, capacity, full, route, tolerance, max_rounds):
    """(load per link, traffic lost per pair) of a step with a link over capacity; see overload() in fast.cpp."""
    load, lost = np.empty(len(capacity)), np.zeros(len(od))
    if lib.overload(len(capacity), len(route["pair"]), route["start"], route["links"], route["pair"], route["share"],
                    od, capacity, np.ascontiguousarray(full), tolerance, max_rounds, load, lost) < 0:
        raise RuntimeError(f"Pass ratios did not settle within {max_rounds} rounds")
    return load, lost
