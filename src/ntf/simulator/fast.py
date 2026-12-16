"""fast.cpp, compiled on first use with the system C++ compiler and loaded with ctypes (no extra packages).

`lib` is None when it cannot be built; simulator.py then uses its numpy code, which gives the same results.
THREADS: CPU cores used, by default all this process may use (on SLURM, the job's --cpus-per-task). Set
fast.THREADS = 1 when running several simulators side by side in separate processes.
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
THREADS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
DAG = ("order", "reach", "first", "hops", "dst")


def _load():
    if not LIBRARY.exists():
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=SOURCE.parent)
        os.close(fd)
        try:  # no -march=native: the same build must run on every cluster node; no -ffast-math: same results
            subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread",
                            str(SOURCE), "-o", tmp], check=True, capture_output=True, text=True)
            os.replace(tmp, LIBRARY)  # in one move, so parallel workers never load a half-written file
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    lib = ctypes.CDLL(str(LIBRARY))
    i32, f64 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.int32, np.float64))
    b = np.ctypeslib.ndpointer(np.bool_, flags="C_CONTIGUOUS")
    i, d, p = ctypes.c_int32, ctypes.c_double, ctypes.c_void_p  # p: raw address, for arrays made here (unchecked)
    lib.route.restype = lib.loads.restype = None
    lib.route.argtypes = [i, i, i32, i32, f64, b, i, i32, i32, i32, i32, b]
    lib.loads.argtypes = [i, i, i, i, p, p, p, p, p, p, p]
    lib.overload.restype = i
    lib.overload.argtypes = [i, i, i, p, p, p, p, p, f64, f64, f64, d, i, f64, f64]
    return lib


try:
    lib = _load()
except (OSError, subprocess.CalledProcessError) as e:
    warnings.warn(f"C++ backend unavailable, using the slower numpy code: {getattr(e, 'stderr', None) or e}")
    lib = None


def route(n, links, weights, awake):
    """Equal-cost shortest paths towards every router d over the awake links (bool per link):
    order[d, :reach[d]] = routers that reach d, nearest first (d itself first); the next hops of order[d, i] are
    links hops[d, first[d, i]:first[d, i + 1]]; dst = each link's end router; reached[d, u]: u reaches d."""
    e = len(links)
    src, dst = (np.ascontiguousarray(links[:, i], dtype=np.int32) for i in (0, 1))
    out = {"order": np.empty((n, n), np.int32), "reach": np.empty(n, np.int32),
           "first": np.empty((n, n + 1), np.int32), "hops": np.empty((n, e), np.int32)}
    reached = np.empty((n, n), dtype=bool)
    lib.route(n, e, src, dst, np.ascontiguousarray(weights, dtype=np.float64), awake, _threads(15 * n * (n + e)),
              *out.values(), reached)
    out["dst"] = dst
    # addresses of the arrays above, valid while this dict holds them: ctypes' checks cost more than a small step
    return out | {"reached": reached, "dag": [out[k].ctypes.data for k in DAG]}


def loads(route, od):
    """Load per link of every step of od (steps x n*n) if every link passes everything: (steps, links)."""
    n, e = route["hops"].shape
    od, load = np.ascontiguousarray(od, dtype=np.float64), np.empty((len(od), e))
    lib.loads(n, e, len(od), _threads(len(od) * n * (n + e)), *route["dag"], od.ctypes.data, load.ctypes.data)
    return load


def _threads(ns):
    """Threads for a job of about `ns` nanoseconds (measured: routing ~15 ns, pushing ~1 ns per destination per
    router or link): starting a thread costs ~10 us, so each gets at least ~50 us. Results never depend on it."""
    return max(1, min(THREADS, ns // 50_000))


UNSETTLED = 0  # steps whose pass ratios did not settle even with damping (see overload() in fast.cpp)


def overload(od, capacity, full, route, tolerance, max_rounds):
    """(load per link, traffic lost per pair) of a step with a link over capacity; see overload() in fast.cpp.

    Deviation: a step whose pass ratios do not settle, even with the damped rounds after max_rounds plain ones, no
    longer raises; it keeps the last ratios, with a warning, and counts in UNSETTLED."""
    global UNSETTLED
    load, lost = np.empty(len(capacity)), np.zeros(len(od))
    n, e = len(route["reach"]), len(capacity)
    rounds = lib.overload(n, e, _threads(n * (n + e)), *route["dag"], np.ascontiguousarray(od),
                          capacity, np.ascontiguousarray(full), tolerance, max_rounds, load, lost)
    if rounds < 0:
        UNSETTLED += 1
        warnings.warn(f"Pass ratios did not settle within {-rounds} rounds (plain and damped); using the last ones")
    return load, lost
