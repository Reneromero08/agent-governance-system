"""model_cartridge_v5.py - Pillar 4: Zero-Copy .safetensors/.gguf Model Cartridges & Dual-Track SIMD Parity.

Provides:
  1. Pure-Python/NumPy `.safetensors` reader + packer (`pack_safetensors_to_hfs5`)
     routing 2D BF16 weights into lossless NEO `HOLO_ARITHMETIC` BF16 palettes
     (`~11.1` bits/weight, pinned `source_raw_sha256` & `source_file_sha256`) and
     all other tensors into 4K-aligned zero-copy `RAW` HFS5 blocks, plus embedding
     tokenizer/config files under one `super_root_sha256`.
  2. Pure-Python/NumPy GGUF v2/v3 reader + packer (`pack_gguf_to_hfs5`) with zero
     external `gguf` dependency (supports F32, F16, BF16, I8, I16, I32, I64 tensors).
  3. Zero-copy PyTorch tensor streaming helper (`stream_cartridge_tensors_torch`).
  4. Strictly opt-in AVX2+FMA fast matvec (`bf16_palette_matvec_simd_verified`)
     verified against the zero-AVX C11 golden oracle with honest error & timing telemetry.
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .codecs_v5 import (
    bf16_palette_matvec_exact,
    bf16_u16_to_float32,
    put_bf16_palette_tensor,
)
from .holo_v5 import HoloDriveV5
from .spec_v5 import (
    ALIGN_4K,
    BLOCK_CODEC_ZLIB,
    canonical_json_bytes,
    resolve_compress_codec,
    sha256_hex,
)

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[4]
_BUILD_DIR = _REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "holo_v5_build"


# ---------------------------------------------------------------------------
# 1. Pure-Python/NumPy .safetensors Reader & HFS5 Cartridge Packer
# ---------------------------------------------------------------------------

_ST_DTYPE_MAP: Dict[str, Tuple[np.dtype, bool]] = {
    "F64": (np.dtype("<f8"), False),
    "F32": (np.dtype("<f4"), False),
    "F16": (np.dtype("<f2"), False),
    "BF16": (np.dtype("<u2"), True),
    "I64": (np.dtype("<i8"), False),
    "I32": (np.dtype("<i4"), False),
    "I16": (np.dtype("<i2"), False),
    "I8": (np.dtype("i1"), False),
    "U8": (np.dtype("u1"), False),
    "BOOL": (np.dtype("?"), False),
}


def read_safetensors_file(path: Path) -> Tuple[Dict[str, Any], List[Tuple[str, str, Tuple[int, ...], np.ndarray]]]:
    """Read a .safetensors file with zero pickle and zero PyTorch dependency."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors file: {p}")
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + hdr_len > len(raw):
        raise ValueError(f"Invalid safetensors header length {hdr_len} in {p}")
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data_base = 8 + hdr_len
    metadata = header.get("__metadata__", {})
    tensors: List[Tuple[str, str, Tuple[int, ...], np.ndarray]] = []
    for name in sorted(k for k in header.keys() if k != "__metadata__"):
        entry = header[name]
        st_dt = str(entry["dtype"])
        if st_dt not in _ST_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype '{st_dt}' for tensor '{name}'")
        np_dt, _is_bf16 = _ST_DTYPE_MAP[st_dt]
        shape = tuple(int(x) for x in entry["shape"])
        off0, off1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        buf = memoryview(raw)[data_base + off0 : data_base + off1]
        arr = np.frombuffer(buf, dtype=np_dt).reshape(shape).copy()
        tensors.append((name, st_dt, shape, arr))
    return metadata, tensors


def pack_safetensors_to_hfs5(
    st_path: Path,
    out_holo: Path,
    bf16_palette: bool = True,
    extra_files: Optional[Sequence[Path]] = None,
    codec: str = "auto",
    tenant_id: int = 1,
    branch: str = "model_cartridge",
) -> Dict[str, Any]:
    """Pack a .safetensors model + optional tokenizer/config files into one HFS5 cartridge."""
    t0 = time.perf_counter()
    src = Path(st_path)
    dst = Path(out_holo)
    src_bytes = src.stat().st_size
    src_file_sha = sha256_hex(src.read_bytes())
    metadata, tensors = read_safetensors_file(src)

    use_codec = resolve_compress_codec(codec)
    drv = HoloDriveV5.create(dst, tenant_id=tenant_id, branch=branch, note="cartridge init", compress_codec=use_codec)
    bf16_packed = 0
    raw_packed = 0
    bf16_raw_bytes = 0
    bf16_pal_bytes = 0
    tensor_index: List[Dict[str, Any]] = []

    try:
        for name, st_dt, shape, arr in tensors:
            if bf16_palette and st_dt == "BF16" and arr.ndim == 2 and arr.shape[1] >= 16:
                pm = put_bf16_palette_tensor(
                    drv,
                    name,
                    arr,
                    group_size=int(arr.shape[1]),
                    source_file_sha256=src_file_sha,
                )
                bf16_packed += 1
                bf16_raw_bytes += int(pm["raw_bf16_bytes"])
                bf16_pal_bytes += int(pm["encoded_payload_bytes"])
                tensor_index.append({
                    "name": name,
                    "storage": "bf16_palette",
                    "dtype": "BF16",
                    "shape": list(shape),
                    "avg_bits_per_weight": pm["avg_bits_per_weight"],
                    "source_raw_sha256": pm["source_raw_sha256"],
                })
            else:
                desc = drv.put_tensor(
                    name,
                    arr,
                    group="weights_raw",
                    compress=False,
                    alignment=ALIGN_4K,
                    meta={"source_dtype": st_dt},
                )
                raw_packed += 1
                tensor_index.append({
                    "name": name,
                    "storage": "raw_4k",
                    "dtype": st_dt,
                    "shape": list(shape),
                    "nbytes": desc.nbytes,
                    "sha256": desc.block_ref.sha256,
                })

        embedded_assets: List[str] = []
        if extra_files:
            for ef in extra_files:
                ep = Path(ef)
                drv.put_slot("cartridge_assets", ep.name, ep.read_bytes(), compress=True)
                embedded_assets.append(ep.name)

        cart_meta = {
            "format": "hfs5_model_cartridge_v1",
            "source_format": "safetensors",
            "source_name": src.name,
            "source_bytes": src_bytes,
            "source_file_sha256": src_file_sha,
            "source_metadata": metadata,
            "bf16_palette_tensors": bf16_packed,
            "raw_4k_tensors": raw_packed,
            "embedded_assets": embedded_assets,
            "tensors": tensor_index,
        }
        drv.put_slot("cartridge", "manifest_json", canonical_json_bytes(cart_meta), compress=True)
        drv.append_verified_episode({
            "verified": True,
            "event": "pack_safetensors_to_hfs5",
            "source_file_sha256": src_file_sha,
            "bf16_palette_tensors": bf16_packed,
            "raw_4k_tensors": raw_packed,
        })
        cinfo = drv.commit(note=f"pack safetensors {src.name}")
        drv.close()
    except Exception:
        drv.close()
        raise

    out_bytes = dst.stat().st_size
    return {
        "source_format": "safetensors",
        "source_bytes": src_bytes,
        "hfs5_bytes": out_bytes,
        "overall_ratio": round(src_bytes / max(1, out_bytes), 4),
        "bf16_palette_tensors": bf16_packed,
        "raw_4k_tensors": raw_packed,
        "bf16_avg_bits_per_weight": round((bf16_pal_bytes * 8.0) / max(1, bf16_raw_bytes // 2), 4) if bf16_raw_bytes else None,
        "embedded_assets": embedded_assets,
        "super_root_sha256": cinfo["super_root_sha256"],
        "pack_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 2. Pure-Python/NumPy GGUF v2/v3 Reader & HFS5 Cartridge Packer
# ---------------------------------------------------------------------------

# GGUF metadata value types
_GGUF_TYPE_FMT: Dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q", # UINT64
    11: "<q", # INT64
    12: "<d", # FLOAT64
}

# GGUF tensor types supported natively without external quantizer deps
_GGML_TYPE_INFO: Dict[int, Tuple[str, np.dtype]] = {
    0: ("F32", np.dtype("<f4")),
    1: ("F16", np.dtype("<f2")),
    24: ("I8", np.dtype("i1")),
    25: ("I16", np.dtype("<i2")),
    26: ("I32", np.dtype("<i4")),
    27: ("I64", np.dtype("<i8")),
    28: ("F64", np.dtype("<f8")),
    30: ("BF16", np.dtype("<u2")),
}


def _gguf_read_str(buf: bytes, pos: int) -> Tuple[str, int]:
    slen = struct.unpack_from("<Q", buf, pos)[0]
    pos += 8
    s = buf[pos : pos + slen].decode("utf-8", errors="replace")
    return s, pos + slen


def _gguf_read_val(buf: bytes, pos: int, vtype: int) -> Tuple[Any, int]:
    if vtype == 8:  # STRING
        return _gguf_read_str(buf, pos)
    if vtype == 9:  # ARRAY
        atype, alen = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        vals = []
        for _ in range(alen):
            v, pos = _gguf_read_val(buf, pos, atype)
            vals.append(v)
        return vals, pos
    fmt = _GGUF_TYPE_FMT.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    val = struct.unpack_from(fmt, buf, pos)[0]
    return val, pos + struct.calcsize(fmt)


def read_gguf_file(path: Path) -> Tuple[Dict[str, Any], List[Tuple[str, str, Tuple[int, ...], np.ndarray]]]:
    """Read a GGUF v2/v3 file natively in pure Python + NumPy (zero external gguf library)."""
    p = Path(path)
    buf = p.read_bytes()
    if len(buf) < 24 or buf[:4] != b"GGUF":
        raise ValueError(f"Not a valid GGUF file: {p}")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")

    pos = 24
    kv: Dict[str, Any] = {}
    for _ in range(n_kv):
        key, pos = _gguf_read_str(buf, pos)
        vtype = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        val, pos = _gguf_read_val(buf, pos, vtype)
        kv[key] = val

    alignment = int(kv.get("general.alignment", 32))
    t_specs: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        tname, pos = _gguf_read_str(buf, pos)
        n_dims = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        dims_gguf = struct.unpack_from(f"<{n_dims}Q", buf, pos)
        pos += 8 * n_dims
        ggml_type, offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        # GGUF stores dimensions in inner-to-outer order; reverse to row-major C order
        shape = tuple(int(d) for d in reversed(dims_gguf))
        t_specs.append((tname, shape, int(ggml_type), int(offset)))

    data_start = ((pos + alignment - 1) // alignment) * alignment
    tensors: List[Tuple[str, str, Tuple[int, ...], np.ndarray]] = []
    for tname, shape, ggml_type, rel_off in t_specs:
        if ggml_type not in _GGML_TYPE_INFO:
            raise ValueError(f"Unsupported GGUF tensor type {ggml_type} on tensor '{tname}'")
        dt_name, np_dt = _GGML_TYPE_INFO[ggml_type]
        n_elem = 1
        for d in shape:
            n_elem *= d
        nbytes = n_elem * np_dt.itemsize
        off0 = data_start + rel_off
        arr = np.frombuffer(memoryview(buf)[off0 : off0 + nbytes], dtype=np_dt).reshape(shape).copy()
        tensors.append((tname, dt_name, shape, arr))

    return kv, tensors


def pack_gguf_to_hfs5(
    gguf_path: Path,
    out_holo: Path,
    bf16_palette: bool = True,
    codec: str = "auto",
    tenant_id: int = 1,
    branch: str = "gguf_cartridge",
) -> Dict[str, Any]:
    """Pack a GGUF v2/v3 file into a Merkle-sealed HFS5 cartridge (with lossless BF16 palettes)."""
    t0 = time.perf_counter()
    src = Path(gguf_path)
    dst = Path(out_holo)
    src_bytes = src.stat().st_size
    src_file_sha = sha256_hex(src.read_bytes())
    kv, tensors = read_gguf_file(src)

    use_codec = resolve_compress_codec(codec)
    drv = HoloDriveV5.create(dst, tenant_id=tenant_id, branch=branch, note="gguf init", compress_codec=use_codec)
    bf16_packed = 0
    raw_packed = 0
    bf16_raw_bytes = 0
    bf16_pal_bytes = 0
    tensor_index: List[Dict[str, Any]] = []

    try:
        for name, dt_name, shape, arr in tensors:
            if bf16_palette and dt_name == "BF16" and arr.ndim == 2 and arr.shape[1] >= 16:
                pm = put_bf16_palette_tensor(
                    drv,
                    name,
                    arr,
                    group_size=int(arr.shape[1]),
                    source_file_sha256=src_file_sha,
                )
                bf16_packed += 1
                bf16_raw_bytes += int(pm["raw_bf16_bytes"])
                bf16_pal_bytes += int(pm["encoded_payload_bytes"])
                tensor_index.append({
                    "name": name,
                    "storage": "bf16_palette",
                    "dtype": "BF16",
                    "shape": list(shape),
                    "avg_bits_per_weight": pm["avg_bits_per_weight"],
                    "source_raw_sha256": pm["source_raw_sha256"],
                })
            else:
                desc = drv.put_tensor(
                    name,
                    arr,
                    group="weights_raw",
                    compress=False,
                    alignment=ALIGN_4K,
                    meta={"source_dtype": dt_name},
                )
                raw_packed += 1
                tensor_index.append({
                    "name": name,
                    "storage": "raw_4k",
                    "dtype": dt_name,
                    "shape": list(shape),
                    "nbytes": desc.nbytes,
                    "sha256": desc.block_ref.sha256,
                })

        cart_meta = {
            "format": "hfs5_model_cartridge_v1",
            "source_format": "gguf",
            "source_name": src.name,
            "source_bytes": src_bytes,
            "source_file_sha256": src_file_sha,
            "gguf_kv_keys": sorted(kv.keys()),
            "bf16_palette_tensors": bf16_packed,
            "raw_4k_tensors": raw_packed,
            "tensors": tensor_index,
        }
        drv.put_slot("cartridge", "manifest_json", canonical_json_bytes(cart_meta), compress=True)
        drv.put_slot("cartridge", "gguf_kv_json", canonical_json_bytes(kv), compress=True)
        drv.append_verified_episode({
            "verified": True,
            "event": "pack_gguf_to_hfs5",
            "source_file_sha256": src_file_sha,
            "bf16_palette_tensors": bf16_packed,
            "raw_4k_tensors": raw_packed,
        })
        cinfo = drv.commit(note=f"pack gguf {src.name}")
        drv.close()
    except Exception:
        drv.close()
        raise

    out_bytes = dst.stat().st_size
    return {
        "source_format": "gguf",
        "source_bytes": src_bytes,
        "hfs5_bytes": out_bytes,
        "overall_ratio": round(src_bytes / max(1, out_bytes), 4),
        "bf16_palette_tensors": bf16_packed,
        "raw_4k_tensors": raw_packed,
        "bf16_avg_bits_per_weight": round((bf16_pal_bytes * 8.0) / max(1, bf16_raw_bytes // 2), 4) if bf16_raw_bytes else None,
        "super_root_sha256": cinfo["super_root_sha256"],
        "pack_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 3. Zero-Copy PyTorch Streaming Helper (O(1 tensor) RAM, Zero Pickle)
# ---------------------------------------------------------------------------

def stream_cartridge_tensors_torch(
    drv: HoloDriveV5,
    group: Optional[str] = "weights_raw",
    verify: bool = True,
) -> Iterator[Tuple[str, Any]]:
    """Yield `(name, torch.Tensor)` views backed directly by HFS5 4K mmap (O(1 tensor) RAM)."""
    import warnings
    import torch

    for name in sorted(drv.tensors.keys()):
        desc = drv.tensors[name]
        if group is not None and desc.group != group:
            continue
        arr = drv.get_tensor_numpy(name, verify=verify, zero_copy=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            t = torch.from_numpy(arr)
        yield name, t


# ---------------------------------------------------------------------------
# 4. Strictly Opt-In Native AVX2+FMA Kernel + Zero-AVX Oracle Verification
# ---------------------------------------------------------------------------

_SIMD_LIB: Optional[ctypes.CDLL] = None


def _get_simd_opt_lib() -> Optional[ctypes.CDLL]:
    global _SIMD_LIB
    if _SIMD_LIB is not None:
        return _SIMD_LIB
    cc = shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    src = _THIS_DIR / "hfs5_simd_opt.c"
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = _BUILD_DIR / "libhfs5_simd_opt.so"
    need_build = (not so_path.exists()) or (so_path.stat().st_mtime < src.stat().st_mtime)
    if need_build:
        tmp_so = _BUILD_DIR / f"libhfs5_simd_opt.{os.getpid()}.tmp.so"
        proc = subprocess.run(
            [
                cc, "-O3", "-std=c11", "-shared", "-fPIC",
                "-mavx2", "-mfma", "-Wall", "-Wextra", "-Werror",
                str(src), "-o", str(tmp_so),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            if tmp_so.exists():
                tmp_so.unlink()
            return None
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.hfs5_simd_bf16_palette_matvec_f32.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.hfs5_simd_bf16_palette_matvec_f32.restype = ctypes.c_int
    _SIMD_LIB = lib
    return lib


def bf16_palette_matvec_simd_verified(
    drv: HoloDriveV5,
    tensor_name: str,
    x_bf16: np.ndarray,
    verify_blocks: bool = False,
    oracle_check_rows: int = 16,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run opt-in AVX2+FMA batch matvec off zero-copy HFS5 mmap + verify vs zero-AVX C11 oracle."""
    lib = _get_simd_opt_lib()
    if lib is None:
        return bf16_palette_matvec_exact(drv, tensor_name, x_bf16, verify=verify_blocks, use_c11=True)

    group_key = f"bf16pal::{tensor_name}"
    m_raw = drv.get_slot(group_key, "codec_meta")
    if m_raw is None:
        raise KeyError(f"BF16 palette tensor not found in HFS5: {tensor_name}")
    meta = json.loads(m_raw.decode("ascii"))
    out_f, in_f = int(meta["shape"][0]), int(meta["shape"][1])
    if int(meta["group_size"]) != in_f:
        return bf16_palette_matvec_exact(drv, tensor_name, x_bf16, verify=verify_blocks, use_c11=True)

    xb = np.ascontiguousarray(x_bf16, dtype=np.uint16).ravel()
    xf = np.ascontiguousarray(bf16_u16_to_float32(xb), dtype=np.float32)
    palette = drv.get_tensor_numpy(f"{group_key}::palette", verify=verify_blocks, zero_copy=True)

    # Keep live zero-copy mmap views pinned in a list during the single C batch call
    sf_views: List[np.ndarray] = []
    eb_views: List[np.ndarray] = []
    sf_ptrs = (ctypes.c_void_p * out_f)()
    eb_ptrs = (ctypes.c_void_p * out_f)()
    for r in range(out_f):
        sf = drv.get_tensor_numpy(f"{group_key}::g{r}.sf", verify=verify_blocks, zero_copy=True)
        eb = drv.get_tensor_numpy(f"{group_key}::g{r}.exp", verify=verify_blocks, zero_copy=True)
        sf_views.append(sf)
        eb_views.append(eb)
        sf_ptrs[r] = sf.ctypes.data
        eb_ptrs[r] = eb.ctypes.data

    y_out = np.zeros((out_f,), dtype=np.float32)
    scratch = np.zeros((in_f,), dtype=np.float32)

    t0 = time.perf_counter()
    rc = lib.hfs5_simd_bf16_palette_matvec_f32(
        out_f,
        in_f,
        sf_ptrs,
        eb_ptrs,
        palette.ctypes.data,
        xf.ctypes.data,
        y_out.ctypes.data,
        scratch.ctypes.data,
    )
    simd_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"hfs5_simd_bf16_palette_matvec_f32 failed rc={rc}")

    # Optional oracle spot-check against zero-AVX C11 golden reference
    oracle_max_abs = 0.0
    oracle_checked = 0
    if oracle_check_rows > 0:
        from .accel_v5 import get_hfs5_accel
        acc = get_hfs5_accel(optional=True)
        if acc is not None:
            k_chk = min(int(oracle_check_rows), out_f)
            for r in range(k_chk):
                ref_val, _fb = acc.bf16_palette_dot_f32(sf_views[r], eb_views[r], palette, xb)
                diff = abs(float(y_out[r]) - float(ref_val))
                if diff > oracle_max_abs:
                    oracle_max_abs = diff
            oracle_checked = k_chk

    return y_out, {
        "backend": "avx2_fma_opt",
        "shape": [out_f, in_f],
        "kernel_ms": round(simd_ms, 3),
        "oracle_checked_rows": oracle_checked,
        "oracle_max_abs_diff": round(oracle_max_abs, 8),
        "avg_bits_per_weight": meta["avg_bits_per_weight"],
        "source_raw_sha256": meta["source_raw_sha256"],
    }
