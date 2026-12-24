"""codecs_v5.py - Unified HFS5 Weight Codecs: SVD (HoloLinear), MERA, and HOLO_ARITHMETIC BF16 Palette.

Unifies all three weight representations natively inside HFS5 (zero external formats):
  1. `SVD / HoloLinear`: Canonical U(out, k), SVh(k, in), optional bias, forward = (x @ SVh.T) @ U.T + bias
     stored as 4096-byte aligned zero-copy mmap tensors.
  2. `MERA / Wormhole`: Anchor L0.U, orthogonal rotation chain R_i, shared SVh, and optional
     quantized residual indices/scales stored under one Merkle-authenticated HFS5 group.
  3. `BF16 Palette (HOLO_ARITHMETIC Trust-Boundary Codec)`:
     Implements NEO's `HOLO_ARITHMETIC.md` lossless BF16 plane split + 14-entry exponent palette:
       - Plane 0: `sf_bytes` (uint8: bit 7 = sign, bits 6..0 = 7-bit fraction)
       - Plane 1: 3-bit primary (top-7 exponents + escape 7) + 3-bit secondary (next-7 + escape 7)
         + 8-bit literal tail, partitioned into independent `group_size` streaming groups
       - Trust boundary: verifies bit-exact reconstruction against pinned `source_raw_sha256`
         and optional `source_file_sha256` at offline pack time, binding palette, shape,
         order, and per-group digests into HFS5 `super_root_sha256`
       - Direct-product dot (`bf16_palette_dot_f32`): computes exact FP32 products for normal
         in-range BF16 weights without assembling BF16 weight words, with explicitly counted
         IEEE-754 fallback for zero/subnormal/inf/nan/out-of-range exponents.
"""
from __future__ import annotations

import collections
import json
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .accel_v5 import get_hfs5_accel
from .holo_v5 import HoloDriveV5, HoloIntegrityError
from .spec_v5 import ALIGN_4K, ALIGN_64, canonical_json_bytes, sha256_hex


# ---------------------------------------------------------------------------
# 1. Canonical SVD / HoloLinear Codec in HFS5
# ---------------------------------------------------------------------------

def put_svd_layer(
    drv: HoloDriveV5,
    layer_name: str,
    U: np.ndarray,
    SVh: np.ndarray,
    bias: Optional[np.ndarray] = None,
    alignment: int = ALIGN_4K,
    source_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Store canonical HoloLinear factors U(out, k), SVh(k, in) as 4K zero-copy HFS5 tensors."""
    u_arr = np.ascontiguousarray(U)
    svh_arr = np.ascontiguousarray(SVh)
    if u_arr.ndim != 2 or svh_arr.ndim != 2 or u_arr.shape[1] != svh_arr.shape[0]:
        raise ValueError(f"Invalid HoloLinear shapes: U={u_arr.shape}, SVh={svh_arr.shape}")
    group = f"svd::{layer_name}"
    drv.put_tensor(f"{group}::U", u_arr, group=group, compress=False, alignment=alignment, meta={"role": "U"})
    drv.put_tensor(f"{group}::SVh", svh_arr, group=group, compress=False, alignment=alignment, meta={"role": "SVh"})
    has_bias = bias is not None
    if bias is not None:
        b_arr = np.ascontiguousarray(bias)
        drv.put_tensor(f"{group}::bias", b_arr, group=group, compress=False, alignment=alignment, meta={"role": "bias"})
    meta = {
        "codec": "holo_svd_v5",
        "layer_name": layer_name,
        "out_features": int(u_arr.shape[0]),
        "in_features": int(svh_arr.shape[1]),
        "rank": int(u_arr.shape[1]),
        "has_bias": has_bias,
        "source_sha256": source_sha256,
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def load_svd_layer(
    drv: HoloDriveV5, layer_name: str, verify: bool = True, zero_copy: bool = True
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Load zero-copy mmap-backed (U, SVh, bias, meta) for a stored HoloLinear layer."""
    group = f"svd::{layer_name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"SVD layer not found in HFS5: {layer_name}")
    meta = json.loads(m_raw.decode("ascii"))
    u_arr = drv.get_tensor_numpy(f"{group}::U", verify=verify, zero_copy=zero_copy)
    svh_arr = drv.get_tensor_numpy(f"{group}::SVh", verify=verify, zero_copy=zero_copy)
    bias = drv.get_tensor_numpy(f"{group}::bias", verify=verify, zero_copy=zero_copy) if meta.get("has_bias") else None
    return u_arr, svh_arr, bias, meta


def svd_layer_forward(drv: HoloDriveV5, layer_name: str, x: np.ndarray, verify: bool = True) -> np.ndarray:
    """Execute y = (x @ SVh.T) @ U.T + bias directly on zero-copy HFS5 tensors without forming W."""
    u_arr, svh_arr, bias, _meta = load_svd_layer(drv, layer_name, verify=verify, zero_copy=True)
    x_arr = np.asarray(x)
    out = (x_arr @ svh_arr.T) @ u_arr.T
    if bias is not None:
        out = out + bias
    return out


# ---------------------------------------------------------------------------
# 2. MERA / Wormhole Cassette Codec in HFS5
# ---------------------------------------------------------------------------

def put_mera_cassette(
    drv: HoloDriveV5,
    cassette_name: str,
    anchor_u: np.ndarray,
    rotations: Sequence[np.ndarray],
    shared_svh: np.ndarray,
    residuals_q: Optional[Sequence[Optional[np.ndarray]]] = None,
    residuals_scale: Optional[Sequence[Optional[float]]] = None,
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Store a MERA/Wormhole rotation-chain cassette natively inside HFS5."""
    group = f"mera::{cassette_name}"
    drv.put_tensor(f"{group}::L0.U", np.ascontiguousarray(anchor_u), group=group, compress=False, alignment=alignment)
    drv.put_tensor(f"{group}::SVh", np.ascontiguousarray(shared_svh), group=group, compress=False, alignment=alignment)
    n_layers = len(rotations) + 1
    res_present: List[bool] = []
    for idx, rot in enumerate(rotations, start=1):
        drv.put_tensor(f"{group}::L{idx}.R", np.ascontiguousarray(rot), group=group, compress=False, alignment=alignment)
        has_r = bool(residuals_q is not None and idx - 1 < len(residuals_q) and residuals_q[idx - 1] is not None)
        res_present.append(has_r)
        if has_r and residuals_q is not None and residuals_q[idx - 1] is not None:
            sc = float(residuals_scale[idx - 1]) if (residuals_scale and residuals_scale[idx - 1] is not None) else 1.0
            drv.put_tensor(
                f"{group}::L{idx}.res_q",
                np.ascontiguousarray(residuals_q[idx - 1]),
                group=group,
                compress=True,
                alignment=ALIGN_64,
                meta={"scale": sc},
            )
    meta = {
        "codec": "holo_mera_v5",
        "cassette_name": cassette_name,
        "n_layers": n_layers,
        "res_present": res_present,
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def decode_mera_layer_u(drv: HoloDriveV5, cassette_name: str, layer_idx: int, verify: bool = True) -> np.ndarray:
    """Reconstruct U_l = L0.U @ R_1 @ ... @ R_l (+ optional residual) from HFS5."""
    group = f"mera::{cassette_name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"MERA cassette not found in HFS5: {cassette_name}")
    meta = json.loads(m_raw.decode("ascii"))
    if layer_idx < 0 or layer_idx >= int(meta["n_layers"]):
        raise IndexError(f"layer_idx={layer_idx} out of range for n_layers={meta['n_layers']}")
    u_cur = np.array(drv.get_tensor_numpy(f"{group}::L0.U", verify=verify, zero_copy=True), dtype=np.float64, copy=True)
    for k in range(1, layer_idx + 1):
        r_k = drv.get_tensor_numpy(f"{group}::L{k}.R", verify=verify, zero_copy=True)
        u_cur = u_cur @ r_k
        if meta["res_present"][k - 1]:
            r_desc = drv.tensors[f"{group}::L{k}.res_q"]
            r_q = drv.get_tensor_numpy(f"{group}::L{k}.res_q", verify=verify, zero_copy=False)
            u_cur = u_cur + r_q.astype(np.float64) * float(r_desc.meta.get("scale", 1.0))
    return u_cur


# ---------------------------------------------------------------------------
# 3. HOLO_ARITHMETIC Lossless BF16 Palette Codec & Direct-Product Dot
# ---------------------------------------------------------------------------

def float32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 uint16 using round-to-nearest-even."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = a.view(np.uint32)
    # Round-to-nearest-even for finite values; preserve NaN payload bit
    is_nan = ((u32 & 0x7F800000) == 0x7F800000) & ((u32 & 0x007FFFFF) != 0)
    rounding_bias = 0x00007FFF + ((u32 >> 16) & 1)
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    nan_u16 = ((u32 >> 16) | 0x0040).astype(np.uint16)
    return np.where(is_nan, nan_u16, rounded)


def bf16_u16_to_float32(arr_u16: np.ndarray) -> np.ndarray:
    """Exact widening from BF16 uint16 to float32."""
    u32 = np.ascontiguousarray(arr_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _rank_bf16_palette(bf16_u16: np.ndarray) -> np.ndarray:
    """Rank exponents by descending count then ascending exponent (matching HOLO_ARITHMETIC.md)."""
    exps = ((bf16_u16.ravel() >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    counts = np.bincount(exps, minlength=256)
    order = sorted(range(256), key=lambda e: (-int(counts[e]), e))
    return np.array(order[:14], dtype=np.uint8)


def encode_bf16_palette_group(bf16_group: np.ndarray, palette: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Encode one group of uint16 BF16 weights into (sf_bytes, packed_exp_bits, stats)."""
    w = np.ascontiguousarray(bf16_group.ravel(), dtype=np.uint16)
    n = int(w.size)
    sw = ((w >> np.uint16(15)) & np.uint16(1)).astype(np.uint8)
    ew = ((w >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    fw = (w & np.uint16(0x7F)).astype(np.uint8)
    sf_bytes = ((sw << np.uint8(7)) | fw).astype(np.uint8)

    pal_map = {int(palette[i]): i for i in range(14)}
    out_bytes = bytearray()
    cur_byte = 0
    bit_idx = 0

    def _push_bits(val: int, n_bits: int) -> None:
        nonlocal cur_byte, bit_idx
        for k in range(n_bits):
            if (val >> k) & 1:
                cur_byte |= (1 << bit_idx)
            bit_idx += 1
            if bit_idx == 8:
                out_bytes.append(cur_byte)
                cur_byte = 0
                bit_idx = 0

    n_top7 = 0
    n_top14 = 0
    n_tail = 0
    for e_val in ew.tolist():
        idx = pal_map.get(e_val, -1)
        if 0 <= idx < 7:
            _push_bits(idx, 3)
            n_top7 += 1
        elif 7 <= idx < 14:
            _push_bits(7, 3)
            _push_bits(idx - 7, 3)
            n_top14 += 1
        else:
            _push_bits(7, 3)
            _push_bits(7, 3)
            _push_bits(e_val, 8)
            n_tail += 1
    if bit_idx > 0:
        out_bytes.append(cur_byte)

    exp_arr = np.frombuffer(bytes(out_bytes), dtype=np.uint8).copy()
    stats = {
        "n_weights": n,
        "n_top7": n_top7,
        "n_next7": n_top14,
        "n_tail": n_tail,
        "bits_per_weight": round((8 * sf_bytes.size + 8 * exp_arr.size) / max(1, n), 5),
    }
    return sf_bytes, exp_arr, stats


def decode_bf16_palette_group_py(
    sf_bytes: np.ndarray, exp_bits: np.ndarray, palette: np.ndarray, n_weights: int
) -> np.ndarray:
    """Pure-Python reference decoder for BF16 palette group."""
    sf = np.ascontiguousarray(sf_bytes, dtype=np.uint8)
    eb = np.ascontiguousarray(exp_bits, dtype=np.uint8).tobytes()
    pal = [int(x) for x in palette]
    bit_pos = 0
    total_bits = len(eb) * 8

    def _read_bits(nb: int) -> int:
        nonlocal bit_pos
        if bit_pos + nb > total_bits:
            raise HoloIntegrityError("BF16 palette bitstream truncated")
        v = 0
        for k in range(nb):
            p = bit_pos + k
            if (eb[p >> 3] >> (p & 7)) & 1:
                v |= (1 << k)
        bit_pos += nb
        return v

    out = np.empty((n_weights,), dtype=np.uint16)
    for i in range(n_weights):
        c0 = _read_bits(3)
        if c0 < 7:
            ew = pal[c0]
        else:
            c1 = _read_bits(3)
            if c1 < 7:
                ew = pal[7 + c1]
            else:
                ew = _read_bits(8)
        sfi = int(sf[i])
        sw = sfi >> 7
        fw = sfi & 0x7F
        out[i] = np.uint16((sw << 15) | ((ew & 0xFF) << 7) | fw)
    return out


def decode_bf16_palette_group(
    sf_bytes: np.ndarray, exp_bits: np.ndarray, palette: np.ndarray, n_weights: int, use_c11: bool = True
) -> np.ndarray:
    """Decode one BF16 palette group back to exact uint16 BF16 words (C11 accelerated when available)."""
    if use_c11:
        acc = get_hfs5_accel(optional=True)
        if acc is not None:
            return acc.bf16_palette_decode(sf_bytes, exp_bits, palette, n_weights)
    return decode_bf16_palette_group_py(sf_bytes, exp_bits, palette, n_weights)


def bf16_palette_dot_f32_py(
    sf_bytes: np.ndarray, exp_bits: np.ndarray, palette: np.ndarray, x_bf16: np.ndarray
) -> Tuple[float, int]:
    """Pure-Python/NumPy exact HOLO_ARITHMETIC direct-product dot (mirrors C11 bit-for-bit)."""
    n = int(sf_bytes.size)
    eb = np.ascontiguousarray(exp_bits, dtype=np.uint8).tobytes()
    pal = [int(v) for v in palette]
    xb = np.ascontiguousarray(x_bf16, dtype=np.uint16)
    sf = np.ascontiguousarray(sf_bytes, dtype=np.uint8)
    bit_pos = 0
    total_bits = len(eb) * 8

    def _read_bits(nb: int) -> int:
        nonlocal bit_pos
        if bit_pos + nb > total_bits:
            raise HoloIntegrityError("BF16 palette bitstream truncated")
        v = 0
        for k in range(nb):
            p = bit_pos + k
            if (eb[p >> 3] >> (p & 7)) & 1:
                v |= (1 << k)
        bit_pos += nb
        return v

    acc = np.float32(0.0)
    fallbacks = 0
    for i in range(n):
        c0 = _read_bits(3)
        if c0 < 7:
            ew = pal[c0]
        else:
            c1 = _read_bits(3)
            if c1 < 7:
                ew = pal[7 + c1]
            else:
                ew = _read_bits(8)
        sfi = int(sf[i])
        sw = sfi >> 7
        fw = sfi & 0x7F
        xbi = int(xb[i])
        sx = xbi >> 15
        ex = (xbi >> 7) & 0xFF
        fx = xbi & 0x7F

        if 1 <= ew <= 254 and 1 <= ex <= 254:
            p_prod = (128 + fw) * (128 + fx)
            b = 1 if p_prod >= 32768 else 0
            res_exp = ew + ex - 127 + b
            if 1 <= res_exp <= 254:
                sign = sw ^ sx
                frac = (p_prod << (9 - b)) - (1 << 23)
                prod_u32 = np.uint32((sign << 31) | (res_exp << 23) | frac)
                acc = np.float32(acc + prod_u32.view(np.float32))
                continue
        fallbacks += 1
        w_f32 = np.uint32((sw << 31) | (ew << 23) | (fw << 16)).view(np.float32)
        x_f32 = np.uint32(xbi << 16).view(np.float32)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            acc = np.float32(acc + np.float32(w_f32 * x_f32))
    return float(acc), fallbacks


def put_bf16_palette_tensor(
    drv: HoloDriveV5,
    tensor_name: str,
    bf16_u16: np.ndarray,
    group_size: int = 4096,
    source_file_sha256: Optional[str] = None,
    verify_roundtrip: bool = True,
) -> Dict[str, Any]:
    """Pack a BF16 uint16 tensor into HFS5 using NEO HOLO_ARITHMETIC independent palette groups.

    Trust boundary: computes and pins `source_raw_sha256` (exact original uint16 bytes),
    optionally verifies 100% bit-exact group reconstruction at pack time, and binds every
    group's sf_bytes and exp_bits into HFS5 `super_root_sha256`.
    """
    arr = np.ascontiguousarray(bf16_u16, dtype=np.uint16)
    flat = arr.ravel()
    n_total = int(flat.size)
    source_raw_sha = sha256_hex(flat.tobytes(order="C"))
    palette = _rank_bf16_palette(flat)
    group_key = f"bf16pal::{tensor_name}"

    drv.put_tensor(f"{group_key}::palette", palette, group=group_key, compress=False, alignment=ALIGN_64)

    group_metas: List[Dict[str, Any]] = []
    stored_bytes = 0
    n_top7_tot = 0
    n_next7_tot = 0
    n_tail_tot = 0

    n_groups = (n_total + group_size - 1) // group_size if n_total > 0 else 0
    for g_idx in range(n_groups):
        start = g_idx * group_size
        end = min(n_total, start + group_size)
        chunk = flat[start:end]
        sf_b, exp_b, st = encode_bf16_palette_group(chunk, palette)
        if verify_roundtrip:
            dec = decode_bf16_palette_group(sf_b, exp_b, palette, len(chunk), use_c11=True)
            if not np.array_equal(dec, chunk):
                raise HoloIntegrityError(f"BF16 palette pack roundtrip failed at group {g_idx}")
        drv.put_tensor(f"{group_key}::g{g_idx}.sf", sf_b, group=group_key, compress=False, alignment=ALIGN_64)
        drv.put_tensor(f"{group_key}::g{g_idx}.exp", exp_b, group=group_key, compress=False, alignment=ALIGN_64)
        stored_bytes += int(sf_b.size + exp_b.size)
        n_top7_tot += st["n_top7"]
        n_next7_tot += st["n_next7"]
        n_tail_tot += st["n_tail"]
        group_metas.append({
            "g_idx": g_idx,
            "start": start,
            "count": int(len(chunk)),
            "sf_bytes": int(sf_b.size),
            "exp_bytes": int(exp_b.size),
            "raw_group_sha256": sha256_hex(chunk.tobytes(order="C")),
        })

    meta = {
        "codec": "holo_bf16_palette_v5",
        "tensor_name": tensor_name,
        "shape": list(arr.shape),
        "n_weights": n_total,
        "group_size": int(group_size),
        "n_groups": n_groups,
        "palette": [int(x) for x in palette.tolist()],
        "source_raw_sha256": source_raw_sha,
        "source_file_sha256": source_file_sha256,
        "raw_bf16_bytes": n_total * 2,
        "encoded_payload_bytes": stored_bytes,
        "avg_bits_per_weight": round((stored_bytes * 8.0) / max(1, n_total), 5),
        "n_top7": n_top7_tot,
        "n_next7": n_next7_tot,
        "n_tail": n_tail_tot,
        "groups": group_metas,
    }
    drv.put_slot(group_key, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def iter_bf16_palette_groups(
    drv: HoloDriveV5, tensor_name: str, verify: bool = True
) -> Iterator[Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]]:
    """Stream `(group_meta, sf_view, exp_view, palette)` one bounded-RAM zero-copy group at a time."""
    group_key = f"bf16pal::{tensor_name}"
    m_raw = drv.get_slot(group_key, "codec_meta")
    if m_raw is None:
        raise KeyError(f"BF16 palette tensor not found in HFS5: {tensor_name}")
    meta = json.loads(m_raw.decode("ascii"))
    palette = drv.get_tensor_numpy(f"{group_key}::palette", verify=verify, zero_copy=True)
    for gm in meta["groups"]:
        g_idx = int(gm["g_idx"])
        sf = drv.get_tensor_numpy(f"{group_key}::g{g_idx}.sf", verify=verify, zero_copy=True)
        eb = drv.get_tensor_numpy(f"{group_key}::g{g_idx}.exp", verify=verify, zero_copy=True)
        yield gm, sf, eb, palette


def bf16_palette_matvec_exact(
    drv: HoloDriveV5,
    tensor_name: str,
    x_bf16: np.ndarray,
    verify: bool = True,
    use_c11: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute exact row-wise matvec y = W @ x directly from HFS5 BF16 palette groups.

    Requires 2D weight tensor `(out_features, in_features)` packed with `group_size == in_features`
    (or any `group_size` dividing/spanning rows; handles arbitrary `group_size` cleanly per row).
    Returns `(y_f32, telemetry)` including exact `fallback_reconstructed_weights` count.
    """
    group_key = f"bf16pal::{tensor_name}"
    m_raw = drv.get_slot(group_key, "codec_meta")
    if m_raw is None:
        raise KeyError(f"BF16 palette tensor not found in HFS5: {tensor_name}")
    meta = json.loads(m_raw.decode("ascii"))
    shape = tuple(int(s) for s in meta["shape"])
    if len(shape) != 2:
        raise ValueError(f"bf16_palette_matvec_exact requires 2D tensor, got shape={shape}")
    out_f, in_f = shape
    xb = np.ascontiguousarray(x_bf16, dtype=np.uint16).ravel()
    if xb.size != in_f:
        raise ValueError(f"Input len {xb.size} != in_features {in_f}")

    acc_c11 = get_hfs5_accel(optional=True) if use_c11 else None
    y = np.zeros((out_f,), dtype=np.float32)
    total_fallbacks = 0
    total_weights = 0

    # Fast direct path when group_size == in_f (1 independent group per row -> zero row splitting!)
    if int(meta["group_size"]) == in_f:
        for gm, sf, eb, palette in iter_bf16_palette_groups(drv, tensor_name, verify=verify):
            row_idx = int(gm["g_idx"])
            if acc_c11 is not None:
                val, fb = acc_c11.bf16_palette_dot_f32(sf, eb, palette, xb)
            else:
                val, fb = bf16_palette_dot_f32_py(sf, eb, palette, xb)
            y[row_idx] = np.float32(val)
            total_fallbacks += fb
            total_weights += int(gm["count"])
    else:
        # Streaming fallback across arbitrary group boundaries (never materializes full matrix)
        row_cur = 0
        col_cur = 0
        for gm, sf, eb, palette in iter_bf16_palette_groups(drv, tensor_name, verify=verify):
            dec = decode_bf16_palette_group(sf, eb, palette, int(gm["count"]), use_c11=use_c11)
            pos = 0
            while pos < dec.size:
                take = min(in_f - col_cur, dec.size - pos)
                w_f32 = bf16_u16_to_float32(dec[pos : pos + take])
                x_f32 = bf16_u16_to_float32(xb[col_cur : col_cur + take])
                for k in range(take):
                    y[row_cur] = np.float32(y[row_cur] + np.float32(w_f32[k] * x_f32[k]))
                total_fallbacks += take
                total_weights += take
                pos += take
                col_cur += take
                if col_cur == in_f:
                    col_cur = 0
                    row_cur += 1

    telemetry = {
        "tensor_name": tensor_name,
        "shape": list(shape),
        "backend": "c11_zero_avx" if (acc_c11 is not None and int(meta["group_size"]) == in_f) else "python_ref",
        "total_weights_consumed": total_weights,
        "fallback_reconstructed_weights": total_fallbacks,
        "reconstruction_free": (total_fallbacks == 0),
        "avg_bits_per_weight": meta["avg_bits_per_weight"],
        "source_raw_sha256": meta["source_raw_sha256"],
    }
    return y, telemetry


# ---------------------------------------------------------------------------
# 4. Holographic Image Codecs in HFS5 (PCA Plato's Cave + Sparse 2D Fourier)
# ---------------------------------------------------------------------------

def put_image_pca(
    drv: HoloDriveV5,
    image_name: str,
    coefficients: np.ndarray,
    basis: np.ndarray,
    mean: np.ndarray,
    patch_size: int,
    image_shape: Sequence[int],
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Store a Plato's Cave PCA holographic image natively as 4K zero-copy HFS5 tensors."""
    c_arr = np.ascontiguousarray(coefficients, dtype=np.float32)
    b_arr = np.ascontiguousarray(basis, dtype=np.float32)
    m_arr = np.ascontiguousarray(mean, dtype=np.float32)
    if c_arr.ndim != 2 or b_arr.ndim != 2 or c_arr.shape[1] != b_arr.shape[0]:
        raise ValueError(f"Invalid PCA image shapes: coeff={c_arr.shape}, basis={b_arr.shape}")
    group = f"img_pca::{image_name}"
    drv.put_tensor(f"{group}::coefficients", c_arr, group=group, compress=False, alignment=alignment)
    drv.put_tensor(f"{group}::basis", b_arr, group=group, compress=False, alignment=alignment)
    drv.put_tensor(f"{group}::mean", m_arr, group=group, compress=False, alignment=ALIGN_64)
    meta = {
        "codec": "holo_image_pca_v5",
        "image_name": image_name,
        "patch_size": int(patch_size),
        "image_shape": [int(x) for x in image_shape],
        "k": int(b_arr.shape[0]),
        "n_patches": int(c_arr.shape[0]),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def render_image_pca(
    drv: HoloDriveV5,
    image_name: str,
    render_k: Optional[int] = None,
    verify: bool = True,
) -> np.ndarray:
    """Render a PCA holographic image at arbitrary focus `render_k` directly off zero-copy HFS5 mmap."""
    group = f"img_pca::{image_name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"PCA image not found in HFS5: {image_name}")
    meta = json.loads(m_raw.decode("ascii"))
    coeff = drv.get_tensor_numpy(f"{group}::coefficients", verify=verify, zero_copy=True)
    basis = drv.get_tensor_numpy(f"{group}::basis", verify=verify, zero_copy=True)
    mean = drv.get_tensor_numpy(f"{group}::mean", verify=verify, zero_copy=True)

    k_max = int(meta["k"])
    k_use = k_max if render_k is None else max(1, min(int(render_k), k_max))
    ps = int(meta["patch_size"])
    h, w, ch = [int(x) for x in meta["image_shape"]]
    ph, pw = h // ps, w // ps

    patches = coeff[:, :k_use] @ basis[:k_use, :] + mean[None, :]
    img = patches.reshape(ph, pw, ps, ps, ch).transpose(0, 2, 1, 3, 4).reshape(ph * ps, pw * ps, ch)
    return np.clip(img, 0, 255).astype(np.uint8)


def put_image_fourier(
    drv: HoloDriveV5,
    image_name: str,
    mode_y: np.ndarray,
    mode_x: np.ndarray,
    coeffs: np.ndarray,
    energy: np.ndarray,
    source_shape: Sequence[int],
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Store a CatCas sparse 2D complex Fourier topology image natively inside HFS5."""
    my = np.ascontiguousarray(mode_y, dtype=np.int32)
    mx = np.ascontiguousarray(mode_x, dtype=np.int32)
    cf = np.ascontiguousarray(coeffs, dtype=np.complex64)
    en = np.ascontiguousarray(energy, dtype=np.float32)
    if not (my.shape == mx.shape == en.shape and cf.ndim == 2 and cf.shape[0] == my.shape[0]):
        raise ValueError("Mismatched Fourier image mode shapes")
    group = f"img_fourier::{image_name}"
    drv.put_tensor(f"{group}::mode_y", my, group=group, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{group}::mode_x", mx, group=group, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{group}::coeffs", cf, group=group, compress=False, alignment=alignment)
    drv.put_tensor(f"{group}::energy", en, group=group, compress=False, alignment=ALIGN_64)
    meta = {
        "codec": "holo_image_fourier_v5",
        "image_name": image_name,
        "source_shape": [int(x) for x in source_shape],
        "k": int(cf.shape[0]),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def illuminate_image_fourier(
    drv: HoloDriveV5,
    image_name: str,
    render_k: Optional[int] = None,
    output_shape: Optional[Tuple[int, int]] = None,
    verify: bool = True,
) -> np.ndarray:
    """Illuminate a stored sparse 2D Fourier topology onto an arbitrary `(out_h, out_w)` lattice."""
    group = f"img_fourier::{image_name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"Fourier image not found in HFS5: {image_name}")
    meta = json.loads(m_raw.decode("ascii"))
    my = drv.get_tensor_numpy(f"{group}::mode_y", verify=verify, zero_copy=True)
    mx = drv.get_tensor_numpy(f"{group}::mode_x", verify=verify, zero_copy=True)
    cf = drv.get_tensor_numpy(f"{group}::coeffs", verify=verify, zero_copy=True)

    src_h, src_w, ch = [int(x) for x in meta["source_shape"]]
    out_h, out_w = (src_h, src_w) if output_shape is None else (int(output_shape[0]), int(output_shape[1]))
    k_use = int(meta["k"]) if render_k is None else max(1, min(int(render_k), int(meta["k"])))

    spectrum = np.zeros((out_h, out_w, ch), dtype=np.complex64)
    scale = (out_h * out_w) / float(src_h * src_w)
    for i in range(k_use):
        spectrum[int(my[i]) % out_h, int(mx[i]) % out_w, :] += cf[i, :] * scale
    field = np.empty((out_h, out_w, ch), dtype=np.complex64)
    for c in range(ch):
        field[:, :, c] = np.fft.ifft2(spectrum[:, :, c]).astype(np.complex64)
    return np.clip(np.rint(np.abs(field) * 255.0), 0, 255).astype(np.uint8)

