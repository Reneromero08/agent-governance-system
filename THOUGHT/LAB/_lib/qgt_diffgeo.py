"""Shared Q48/Q51 bindings. Run python -m _lib.qgt_diffgeo --build in LAB."""

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from .env_paths import qgt_diffgeo_library


class _ComplexDouble(ct.Structure):
    _fields_ = [("real", ct.c_double), ("imag", ct.c_double)]


_Vector = ct.POINTER(_ComplexDouble)
_BUILD = "From THOUGHT/LAB run python -m _lib.qgt_diffgeo --build"


@lru_cache(maxsize=1)
def _load(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing QGT bridge at {path}. {_BUILD}")
    lib = ct.CDLL(str(path))
    size = getattr(lib, "bridge_complex_size", None)
    if size is not None:
        size.argtypes = []
        size.restype = ct.c_size_t
    if size is None or size() != ct.sizeof(_ComplexDouble):
        raise RuntimeError(f"Incompatible ComplexDouble ABI at {path}. {_BUILD} at a fresh path.")
    lib.bridge_engine_create.argtypes = []
    lib.bridge_engine_create.restype = ct.c_void_p
    lib.diffgeo_engine_destroy.argtypes = [ct.c_void_p]
    lib.diffgeo_engine_destroy.restype = None
    for fn in (lib.bridge_compute_fubini_study, lib.bridge_compute_berry_curvature):
        fn.argtypes = [
            ct.c_void_p, _Vector, ct.c_size_t, _Vector, ct.c_size_t, ct.POINTER(ct.c_double)
        ]
        fn.restype = ct.c_bool
    lib.bridge_compute_berry_phase.argtypes = [
        ct.c_void_p, ct.POINTER(_Vector), ct.c_size_t, ct.c_size_t
    ]
    lib.bridge_compute_berry_phase.restype = _ComplexDouble
    return lib


def check_library() -> None:
    """Verify the selected binary before starting an expensive model run."""
    _load(qgt_diffgeo_library())


@contextmanager
def _engine():
    lib = _load(qgt_diffgeo_library())
    engine = lib.bridge_engine_create()
    if not engine:
        raise MemoryError("QGT engine allocation failed")
    try:
        yield lib, engine
    finally:
        lib.diffgeo_engine_destroy(engine)


def _matrix(function, state, derivatives):
    state = np.require(state, dtype=np.complex128, requirements=["C", "A"])
    # Python receives (dimension, parameters). C indexes parameter * dim + i.
    rows = np.require(np.asarray(derivatives).T, dtype=np.complex128, requirements=["C", "A"])
    if state.ndim != 1 or rows.ndim != 2 or rows.shape[1] != state.size or not rows.size:
        raise ValueError("Expected nonempty state (dim,) and derivatives (dim, parameters)")
    count = len(rows)
    result = np.empty((count, count), dtype=np.float64)
    with _engine() as (lib, engine):
        ok = getattr(lib, function)(
            engine, state.ctypes.data_as(_Vector), state.size, rows.ctypes.data_as(_Vector),
            count, result.ctypes.data_as(ct.POINTER(ct.c_double)),
        )
    if not ok:
        raise RuntimeError(f"{function} failed")
    return result


def fs_metric(state, param_derivs):
    return _matrix("bridge_compute_fubini_study", state, param_derivs)


def berry_curvature(state, param_derivs):
    return _matrix("bridge_compute_berry_curvature", state, param_derivs)


def berry_phase(states):
    rows = np.require(states, dtype=np.complex128, requirements=["C", "A"])
    if rows.ndim != 2 or len(rows) < 2 or not rows.shape[1]:
        raise ValueError("Expected at least two states of the same nonzero dimension")
    pointers = (_Vector * len(rows))(*(row.ctypes.data_as(_Vector) for row in rows))
    with _engine() as (lib, engine):
        phase = lib.bridge_compute_berry_phase(engine, pointers, len(rows), rows.shape[1])
    return complex(phase.real, phase.imag)


def build_library() -> Path:
    """Compile only the Linux geometry bridge on explicit request."""
    import subprocess

    output = qgt_diffgeo_library()
    if output.exists():
        raise FileExistsError(f"{output} exists. Set THOUGHT_QGT_DIFFGEO to a fresh path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent / "qgt_lib"
    subprocess.run([
        "cc", "-O2", "-fPIC", "-shared", "-Wl,-z,defs", "-I", root / "include",
        root / "src/diffgeo_bridge.c",
        root / "src/quantum_geometric/distributed/differential_geometry.c",
        "-lm", "-o", output,
    ], check=True)
    _load(output)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    print(build_library())
