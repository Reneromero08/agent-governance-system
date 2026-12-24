"""accel_v5.py - Zero-AVX C11 accelerator loader for HFS5 (with pure-Python fallback).

Compiles `hfs5_accel.c` into governed `LAW/CONTRACTS/_runs/_tmp/holo_v5_build/libhfs5_accel.so`
strictly with `-mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Wall -Wextra -Werror`.
Zero import-time side effects (compilation/loading happens lazily on first call).
"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_C_SRC = _THIS_DIR / "hfs5_accel.c"
_REPO_ROOT = _THIS_DIR.parents[4]
_DEFAULT_BUILD_DIR = _REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "holo_v5_build"

C_FLAGS = [
    "-O3", "-std=c11", "-march=x86-64",
    "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
    "-Wall", "-Wextra", "-Werror",
]

_CACHED_ACCEL: Optional["Hfs5C11Accel"] = None


def build_hfs5_accel(build_dir: Optional[Path] = None) -> Path:
    """Compile libhfs5_accel.so cleanly with zero AVX/BMI instructions."""
    bdir = _DEFAULT_BUILD_DIR if build_dir is None else Path(build_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    so_path = bdir / "libhfs5_accel.so"
    src_mtime = _C_SRC.stat().st_mtime
    if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
        return so_path
    cmd = ["gcc", *C_FLAGS, "-fPIC", "-shared", str(_C_SRC), "-lm", "-o", str(so_path)]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed compiling libhfs5_accel.so:\n{proc.stderr}")
    return so_path


class Hfs5C11Accel:
    """Thin ctypes interface to zero-AVX libhfs5_accel.so."""

    def __init__(self, so_path: Optional[Path] = None) -> None:
        self.so_path = build_hfs5_accel() if so_path is None else Path(so_path)
        lib = ctypes.CDLL(str(self.so_path))
        self.lib = lib

        lib.hfs5_sha256.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
        lib.hfs5_sha256.restype = None

        lib.hfs5_phase_batch_sim_q15.argtypes = [
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.hfs5_phase_batch_sim_q15.restype = ctypes.c_int

        lib.hfs5_bf16_palette_decode.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
        ]
        lib.hfs5_bf16_palette_decode.restype = ctypes.c_int

        lib.hfs5_bf16_palette_dot_f32.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.hfs5_bf16_palette_dot_f32.restype = ctypes.c_int

    def sha256(self, data: bytes) -> bytes:
        out = ctypes.create_string_buffer(32)
        self.lib.hfs5_sha256(data, len(data), out)
        return out.raw

    def phase_batch_sim_q15(self, query_q15: np.ndarray, matrix_q15: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(query_q15, dtype=np.int16)
        m = np.ascontiguousarray(matrix_q15, dtype=np.int16)
        if m.ndim != 2 or q.ndim != 1 or m.shape[1] != q.shape[0]:
            raise ValueError(f"Shape mismatch: query={q.shape}, matrix={m.shape}")
        n_vecs, dim = int(m.shape[0]), int(m.shape[1])
        out = np.empty((n_vecs,), dtype=np.float32)
        rc = self.lib.hfs5_phase_batch_sim_q15(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            n_vecs,
            dim,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"hfs5_phase_batch_sim_q15 failed rc={rc}")
        return out

    def bf16_palette_decode(
        self, sf_bytes: np.ndarray, exp_bits: np.ndarray, palette: np.ndarray, n_weights: int
    ) -> np.ndarray:
        sf = np.ascontiguousarray(sf_bytes, dtype=np.uint8)
        eb = np.ascontiguousarray(exp_bits, dtype=np.uint8)
        pal = np.ascontiguousarray(palette, dtype=np.uint8)
        if pal.size != 14:
            raise ValueError(f"palette must have 14 entries, got {pal.size}")
        out = np.empty((n_weights,), dtype=np.uint16)
        rc = self.lib.hfs5_bf16_palette_decode(
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            eb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            eb.size,
            pal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(n_weights),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"hfs5_bf16_palette_decode failed rc={rc}")
        return out

    def bf16_palette_dot_f32(
        self,
        sf_bytes: np.ndarray,
        exp_bits: np.ndarray,
        palette: np.ndarray,
        x_bf16: np.ndarray,
    ) -> Tuple[float, int]:
        sf = np.ascontiguousarray(sf_bytes, dtype=np.uint8)
        eb = np.ascontiguousarray(exp_bits, dtype=np.uint8)
        pal = np.ascontiguousarray(palette, dtype=np.uint8)
        xb = np.ascontiguousarray(x_bf16, dtype=np.uint16)
        if sf.size != xb.size:
            raise ValueError(f"Weight/activation length mismatch: {sf.size} vs {xb.size}")
        dot_out = ctypes.c_float(0.0)
        fb_out = ctypes.c_uint64(0)
        rc = self.lib.hfs5_bf16_palette_dot_f32(
            sf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            eb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            eb.size,
            pal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            xb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(sf.size),
            ctypes.byref(dot_out),
            ctypes.byref(fb_out),
        )
        if rc != 0:
            raise RuntimeError(f"hfs5_bf16_palette_dot_f32 failed rc={rc}")
        return float(dot_out.value), int(fb_out.value)


def get_hfs5_accel(optional: bool = True) -> Optional[Hfs5C11Accel]:
    """Lazily build/load libhfs5_accel.so (returns None if optional=True and gcc unavailable)."""
    global _CACHED_ACCEL
    if _CACHED_ACCEL is not None:
        return _CACHED_ACCEL
    try:
        _CACHED_ACCEL = Hfs5C11Accel()
        return _CACHED_ACCEL
    except Exception:
        if optional:
            return None
        raise
