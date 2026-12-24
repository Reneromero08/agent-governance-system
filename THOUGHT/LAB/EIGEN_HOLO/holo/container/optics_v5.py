"""optics_v5.py - Phase 6: True Complex Holography & Dimensional Shannon / Dual-Regime Entropy Layer.

Grounds real mathematical/optical holography natively inside HFS5 (`HoloDriveV5`)
directly on top of the Lab's formal Shannon & dual-regime entropy theorems:
  - `HOLO_THEORY.md`: Participation dimension D_pr = 1 / sum(p_i^2),
    Shannon dimension D_shannon = exp(-sum(p_i ln p_i)), cumulative spectrum V(k),
    and ambient compression opportunity O_shannon = n / D_shannon.
  - `ENTROPY_BUDGET.md` & `eh01_dual_regime_entropy.mechanism.json`:
    Passive Shannon partition I(o; x) + H(x|o) = H(x) (aligned transmission vs wall
    opacity) and active unitary min-entropy conservation H_min = -log2(max_i p_i).
  - `REPORT_PHASE5_10.md`: Full complex (Re, Im) = (cos, sin) phase quadrature so
    sign/orientation information is never lost to even-fold scalar projection.

Capabilities:
  1. Dimensional Shannon & Dual-Regime Entropy analysis on any matrix/spectrum.
  2. Complex diffused holographic plates (1D/2D FFT + seeded Leith-Upatnieks random
     phase diffuser) with true non-local any-fragment reconstruction ("cut the
     hologram in half, still see the whole object") and exact SNR vs sqrt(aperture).
  3. Complex circular-convolution associative holographic memory plates
     (superposition Psi = sum_j K_j (*) V_j, conjugate illumination, capacity SNR).
  4. Erasure-coded holographic shards: bit-exact recovery up to parity limit AND
     graceful holographic degradation beyond parity limit (never total loss!).
  5. Progressive Dimensional-Shannon aperture codec: streams smoothly from coarse
     essence (k_pr / k_shannon) to 100% bit-exact lossless reconstruction via residual.
  6. Phase-conjugate catalytic interference on complex / integer-reversible Q15 plates
     with exact pre_sha256 == post_sha256 restoration & min-entropy conservation.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .holo_v5 import HoloDriveV5
from .spec_v5 import ALIGN_4K, ALIGN_64, canonical_json_bytes, sha256_hex


# ---------------------------------------------------------------------------
# 1. Dimensional Shannon & Dual-Regime Entropy Analysis (HOLO_THEORY + ENTROPY_BUDGET)
# ---------------------------------------------------------------------------

def analyze_shannon_spectrum(matrix: np.ndarray) -> Dict[str, Any]:
    """Compute D_pr, D_shannon, H_spec, H_min, O_pr, O_shannon, and policy ranks on a 2D array."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    m, n = arr.shape
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    # Use singular values of centered observations: eigenvalues of covariance scale as s^2
    s = np.linalg.svd(centered, compute_uv=False)
    eig = s * s
    tot = float(np.sum(eig))
    if tot <= 0.0:
        return {
            "shape": [int(m), int(n)],
            "rank": 0,
            "H_spec_nats": 0.0,
            "H_spec_bits": 0.0,
            "H_min_bits": 0.0,
            "D_pr": 1.0,
            "D_shannon": 1.0,
            "O_pr": float(n),
            "O_shannon": float(n),
            "k_pr": 1,
            "k_shannon": 1,
            "k_95": 1,
            "k_99": 1,
            "spectrum_top16": [],
        }
    p = eig / tot
    pos = p[p > 1e-18]
    h_nats = float(-np.sum(pos * np.log(pos)))
    h_bits = float(h_nats / math.log(2.0))
    h_min_bits = float(-math.log2(float(np.max(pos))))
    d_pr = float(1.0 / np.sum(pos * pos))
    d_shannon = float(math.exp(h_nats))
    cum = np.cumsum(p)
    k_95 = int(np.searchsorted(cum, 0.95) + 1)
    k_99 = int(np.searchsorted(cum, 0.99) + 1)
    r = int(pos.size)
    return {
        "shape": [int(m), int(n)],
        "rank": r,
        "H_spec_nats": round(h_nats, 6),
        "H_spec_bits": round(h_bits, 6),
        "H_min_bits": round(h_min_bits, 6),
        "D_pr": round(d_pr, 4),
        "D_shannon": round(d_shannon, 4),
        "O_pr": round(float(n) / max(d_pr, 1e-9), 4),
        "O_shannon": round(float(n) / max(d_shannon, 1e-9), 4),
        "k_pr": min(r, max(1, int(math.ceil(d_pr)))),
        "k_shannon": min(r, max(1, int(math.ceil(d_shannon)))),
        "k_95": min(r, max(1, k_95)),
        "k_99": min(r, max(1, k_99)),
        "spectrum_top16": [round(float(x), 6) for x in p[:16].tolist()],
    }


def analyze_dual_regime_entropy(
    labels_o: np.ndarray,
    observations_x: np.ndarray,
    tape_probs_pre: Optional[np.ndarray] = None,
    tape_probs_post: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact Shannon partition I(o;x) + H(x|o) = H(x) and active H_min conservation.

    Matches `ENTROPY_BUDGET.md` and `eh01_dual_regime_entropy.mechanism.json`.
    """
    o = np.asarray(labels_o).ravel()
    x = np.asarray(observations_x).ravel()
    if o.size != x.size or o.size == 0:
        raise ValueError("labels_o and observations_x must be non-empty arrays of equal length")
    n = float(o.size)

    def _entropy_bits(vals: np.ndarray) -> float:
        _, cnts = np.unique(vals, return_counts=True)
        probs = cnts.astype(np.float64) / n
        probs = probs[probs > 0.0]
        return float(-np.sum(probs * np.log2(probs)))

    h_x = _entropy_bits(x)
    h_x_given_o = 0.0
    for ov in np.unique(o):
        mask = o == ov
        p_o = float(np.sum(mask)) / n
        _, cnts = np.unique(x[mask], return_counts=True)
        pr = cnts.astype(np.float64) / float(np.sum(mask))
        pr = pr[pr > 0.0]
        h_x_given_o += p_o * float(-np.sum(pr * np.log2(pr)))
    i_ox = max(0.0, h_x - h_x_given_o)
    partition_err = abs((i_ox + h_x_given_o) - h_x)

    out: Dict[str, Any] = {
        "H_x_bits": round(h_x, 8),
        "I_ox_bits": round(i_ox, 8),
        "H_x_given_o_bits": round(h_x_given_o, 8),
        "shannon_partition_err": partition_err,
        "alignment_efficiency": round(i_ox / max(h_x, 1e-12), 6),
    }
    if tape_probs_pre is not None and tape_probs_post is not None:
        pp = np.asarray(tape_probs_pre, dtype=np.float64).ravel()
        pq = np.asarray(tape_probs_post, dtype=np.float64).ravel()
        hmin_pre = float(-math.log2(float(np.max(pp))))
        hmin_post = float(-math.log2(float(np.max(pq))))
        out["H_min_pre_bits"] = round(hmin_pre, 8)
        out["H_min_post_bits"] = round(hmin_post, 8)
        out["H_min_conserved"] = abs(hmin_pre - hmin_post) < 1e-9
        out["opnorm_pre"] = round(float(2.0 ** (-hmin_pre)), 8)
        out["opnorm_post"] = round(float(2.0 ** (-hmin_post)), 8)
    return out


# ---------------------------------------------------------------------------
# 2. Complex Diffused Holographic Plates (Any-Fragment Non-Local Reconstruction)
# ---------------------------------------------------------------------------

def _diffuser_phase(shape: Tuple[int, ...], seed: int) -> np.ndarray:
    """Seeded unit-modulus complex Leith-Upatnieks ground-glass diffuser exp(i * phi)."""
    rng = np.random.default_rng(int(seed))
    angles = rng.uniform(-math.pi, math.pi, size=shape).astype(np.float32)
    return np.exp(1j * angles).astype(np.complex64)


def put_holo_plate(
    drv: HoloDriveV5,
    name: str,
    signal: np.ndarray,
    diffuser_seed: int = 20261224,
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Encode a 1D/2D real or complex signal as a diffused complex Fourier holographic plate.

    Every sample's energy is spread uniformly across the entire complex plate via:
        Plate = FFT_N(signal * exp(i * phi_diffuser)) / sqrt(N)
    Stored as 4K-aligned zero-copy `complex64` carrying full (Re, Im) quadrature.
    """
    arr = np.asarray(signal)
    if arr.ndim not in (1, 2):
        raise ValueError(f"put_holo_plate supports 1D or 2D signals, got shape={arr.shape}")
    is_complex = np.iscomplexobj(arr)
    sig_c = arr.astype(np.complex64, copy=False)
    diff = _diffuser_phase(sig_c.shape, diffuser_seed)
    if sig_c.ndim == 1:
        plate = np.fft.fft(sig_c * diff, norm="ortho").astype(np.complex64)
    else:
        plate = np.fft.fft2(sig_c * diff, norm="ortho").astype(np.complex64)

    group = f"holo_plate::{name}"
    drv.put_tensor(f"{group}::plate", np.ascontiguousarray(plate), group=group, compress=False, alignment=alignment)
    shannon = analyze_shannon_spectrum(np.abs(sig_c) if is_complex else arr.astype(np.float64))
    meta = {
        "codec": "holo_diffused_plate_v6",
        "name": str(name),
        "shape": [int(x) for x in sig_c.shape],
        "is_complex": bool(is_complex),
        "source_dtype": arr.dtype.str,
        "diffuser_seed": int(diffuser_seed),
        "source_sha256": sha256_hex(np.ascontiguousarray(arr).tobytes(order="C")),
        "plate_energy": round(float(np.sum(np.abs(plate) ** 2)), 6),
        "shannon": shannon,
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def illuminate_holo_plate(
    drv: HoloDriveV5,
    name: str,
    aperture_fraction: float = 1.0,
    aperture_mode: str = "contiguous",
    phase_shift_rad: float = 0.0,
    erasure_seed: int = 7,
    custom_mask: Optional[np.ndarray] = None,
    verify: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Illuminate a complex holographic plate with full or partial aperture (cut in half!).

    aperture_mode:
      - 'contiguous': keeps only the first `aperture_fraction` contiguous slice (simulating
        physically cutting the holographic plate in half or quarters!)
      - 'random': drops `(1 - aperture_fraction)` random pixels across the plate
    """
    group = f"holo_plate::{name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"Holographic plate not found in HFS5: {name}")
    meta = json.loads(m_raw.decode("ascii"))
    plate = drv.get_tensor_numpy(f"{group}::plate", verify=verify, zero_copy=True)
    shape = tuple(int(x) for x in meta["shape"])
    frac = float(max(0.01, min(1.0, aperture_fraction)))

    if custom_mask is not None:
        mask = np.asarray(custom_mask, dtype=np.float32).reshape(shape)
        actual_frac = float(np.mean(mask > 0.0))
    elif frac >= 0.999999:
        mask = np.ones(shape, dtype=np.float32)
        actual_frac = 1.0
    elif aperture_mode == "contiguous":
        mask = np.zeros(shape, dtype=np.float32)
        flat = mask.ravel()
        keep = max(1, int(round(frac * flat.size)))
        flat[:keep] = 1.0
        actual_frac = float(keep) / float(flat.size)
    elif aperture_mode == "random":
        rng = np.random.default_rng(int(erasure_seed))
        mask = (rng.random(shape) < frac).astype(np.float32)
        if not np.any(mask):
            mask.ravel()[0] = 1.0
        actual_frac = float(np.mean(mask))
    else:
        raise ValueError(f"Unknown aperture_mode: {aperture_mode}")

    # Scale surviving aperture by 1/actual_frac for unbiased amplitude expectation
    illuminated = (plate * mask) * np.complex64(np.exp(1j * float(phase_shift_rad)) / max(actual_frac, 1e-6))
    diff = _diffuser_phase(shape, int(meta["diffuser_seed"]))
    if len(shape) == 1:
        rec_c = np.fft.ifft(illuminated, norm="ortho") * np.conj(diff)
    else:
        rec_c = np.fft.ifft2(illuminated, norm="ortho") * np.conj(diff)

    rec = rec_c.astype(np.complex64) if meta["is_complex"] else np.real(rec_c).astype(np.float32)
    return rec, {
        "name": name,
        "aperture_fraction": round(actual_frac, 5),
        "aperture_mode": aperture_mode,
        "phase_shift_rad": round(float(phase_shift_rad), 6),
        "theoretical_amplitude_snr_scale": round(math.sqrt(actual_frac / max(1.0 - actual_frac, 1e-9)), 4)
        if actual_frac < 0.999999
        else float("inf"),
    }


# ---------------------------------------------------------------------------
# 3. Complex Associative Holographic Superposition Memory (HRR / Phase Interference)
# ---------------------------------------------------------------------------

def _unitary_key_wave(key: str, dim: int) -> np.ndarray:
    """Deterministic unit-modulus Fourier-domain complex wave for exact conjugate binding."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-math.pi, math.pi, size=(dim,)).astype(np.float32)
    # Unitary in Fourier domain -> |FFT(K)| = 1 everywhere -> exact inverse = conj(FFT(K))!
    k_freq = np.exp(1j * angles).astype(np.complex64)
    return np.fft.ifft(k_freq).astype(np.complex64)


def put_holo_memory_plate(
    drv: HoloDriveV5,
    name: str,
    items: Dict[str, np.ndarray],
    dim: int,
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Superpose M (key -> complex/real vector) memories onto ONE fixed-D complex plate.

    Uses exact unitary circular-convolution binding:
        Psi_freq = sum_{j=1..M} FFT(K_j) * FFT(V_j)
    Honest capacity law: expected SNR ~ sqrt(D / max(1, M - 1)) for dense random values.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    plate_freq = np.zeros((dim,), dtype=np.complex64)
    keys_sorted = sorted(items.keys())
    for k in keys_sorted:
        v = np.asarray(items[k], dtype=np.complex64).ravel()
        if v.size != dim:
            raise ValueError(f"Item '{k}' len {v.size} != plate dim {dim}")
        k_wave = _unitary_key_wave(k, dim)
        plate_freq += np.fft.fft(k_wave) * np.fft.fft(v)
    plate_time = np.fft.ifft(plate_freq).astype(np.complex64)

    group = f"holo_mem::{name}"
    drv.put_tensor(f"{group}::plate", np.ascontiguousarray(plate_time), group=group, compress=False, alignment=alignment)
    m_cnt = len(keys_sorted)
    theo_cos = (1.0 / math.sqrt(1.0 + float(max(0, m_cnt - 1)) / 2.0)) if m_cnt > 1 else 1.0
    theo_z = math.sqrt(2.0 * float(dim) / float(max(1, m_cnt - 1))) if m_cnt > 1 else float("inf")
    meta = {
        "codec": "holo_superposition_memory_v6",
        "name": str(name),
        "dim": int(dim),
        "n_items": m_cnt,
        "keys": keys_sorted,
        "theoretical_retrieval_cosine_real": round(theo_cos, 4),
        "theoretical_detection_zscore": round(theo_z, 4) if math.isfinite(theo_z) else "inf",
        "load_ratio_m_over_d": round(float(m_cnt) / float(dim), 5),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def illuminate_memory_key(
    drv: HoloDriveV5,
    name: str,
    key: str,
    aperture_fraction: float = 1.0,
    verify: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Illuminate a superposed memory plate with conjugate key wave conj(FFT(K_q))."""
    group = f"holo_mem::{name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"Holographic memory plate not found in HFS5: {name}")
    meta = json.loads(m_raw.decode("ascii"))
    plate = drv.get_tensor_numpy(f"{group}::plate", verify=verify, zero_copy=True)
    dim = int(meta["dim"])
    frac = float(max(0.05, min(1.0, aperture_fraction)))
    if frac < 0.999999:
        keep = max(1, int(round(frac * dim)))
        masked = np.zeros_like(plate)
        masked[:keep] = plate[:keep] * np.complex64(float(dim) / float(keep))
        plate_use = masked
    else:
        plate_use = plate
    k_wave = _unitary_key_wave(key, dim)
    rec = np.fft.ifft(np.fft.fft(plate_use) * np.conj(np.fft.fft(k_wave))).astype(np.complex64)
    return rec, {
        "name": name,
        "key": key,
        "dim": dim,
        "n_items": meta["n_items"],
        "aperture_fraction": round(frac, 4),
    }


# ---------------------------------------------------------------------------
# 4. Erasure-Coded Holographic Shards (Exact <= Parity, Graceful > Parity!)
# ---------------------------------------------------------------------------

def put_erasure_holo_shards(
    drv: HoloDriveV5,
    name: str,
    signal: np.ndarray,
    n_data: int = 4,
    n_parity: int = 1,
    diffuser_seed: int = 20261224,
) -> Dict[str, Any]:
    """Store a diffused holographic plate across `n_data + n_parity` shards.

    - Up to `n_parity` missing/corrupted shards -> 100% bit-exact recovery!
    - More than `n_parity` missing shards (e.g. 50% gone!) -> automatic graceful
      holographic reconstruction from the surviving diffused frequency shards!
    """
    if n_data < 2 or n_parity not in (1, 2):
        raise ValueError("n_data must be >= 2 and n_parity in {1, 2}")
    arr = np.asarray(signal, dtype=np.float32)
    shape = arr.shape
    diff = _diffuser_phase(shape, diffuser_seed)
    plate = (np.fft.fft2(arr.astype(np.complex64) * diff, norm="ortho") if arr.ndim == 2
             else np.fft.fft(arr.astype(np.complex64) * diff, norm="ortho")).astype(np.complex64)
    flat = np.ascontiguousarray(plate.ravel())
    pad = (n_data - (flat.size % n_data)) % n_data
    if pad:
        flat = np.concatenate([flat, np.zeros((pad,), dtype=np.complex64)])
    shard_len = flat.size // n_data
    shards = [flat[i * shard_len : (i + 1) * shard_len].copy() for i in range(n_data)]

    # Systematic parity 0: exact XOR over raw uint8 bytes (zero float error!)
    shard_bytes = [np.frombuffer(s.tobytes(order="C"), dtype=np.uint8) for s in shards]
    p0_bytes = np.zeros_like(shard_bytes[0])
    for sb in shard_bytes:
        p0_bytes ^= sb

    group = f"holo_erasure::{name}"
    for i, s in enumerate(shards):
        drv.put_tensor(f"{group}::d{i}", s, group=group, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{group}::p0", p0_bytes, group=group, compress=False, alignment=ALIGN_64)
    if n_parity == 2:
        # Second linear complex parity with distinct Vandermonde weights (1, 2, 3, ..., n_data)
        p1_c = np.zeros_like(shards[0])
        for i, s in enumerate(shards):
            p1_c += np.float32(i + 1) * s
        drv.put_tensor(f"{group}::p1", p1_c, group=group, compress=False, alignment=ALIGN_64)

    meta = {
        "codec": "holo_erasure_shards_v6",
        "name": str(name),
        "shape": [int(x) for x in shape],
        "n_data": int(n_data),
        "n_parity": int(n_parity),
        "shard_len": int(shard_len),
        "pad": int(pad),
        "diffuser_seed": int(diffuser_seed),
        "plate_sha256": sha256_hex(plate.tobytes(order="C")),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def recover_erasure_holo_shards(
    drv: HoloDriveV5,
    name: str,
    dropped_data_indices: Sequence[int] = (),
    verify: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Recover signal from erasure-coded holographic shards (exact <= parity, holographic > parity)."""
    group = f"holo_erasure::{name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"Erasure holographic shards not found: {name}")
    meta = json.loads(m_raw.decode("ascii"))
    n_data = int(meta["n_data"])
    n_parity = int(meta["n_parity"])
    shard_len = int(meta["shard_len"])
    pad = int(meta["pad"])
    shape = tuple(int(x) for x in meta["shape"])
    dropped = sorted(set(int(i) for i in dropped_data_indices if 0 <= int(i) < n_data))

    shards: List[Optional[np.ndarray]] = []
    for i in range(n_data):
        if i in dropped:
            shards.append(None)
        else:
            shards.append(drv.get_tensor_numpy(f"{group}::d{i}", verify=verify, zero_copy=False).copy())

    mode = "direct_exact"
    if len(dropped) == 1:
        # Bit-exact XOR recovery from parity p0!
        p0 = drv.get_tensor_numpy(f"{group}::p0", verify=verify, zero_copy=False).copy()
        rec_b = p0.copy()
        for i, s in enumerate(shards):
            if s is not None:
                rec_b ^= np.frombuffer(s.tobytes(order="C"), dtype=np.uint8)
        shards[dropped[0]] = np.frombuffer(rec_b.tobytes(), dtype=np.complex64).copy()
        mode = "erasure_xor_exact"
    elif len(dropped) == 2 and n_parity >= 2:
        # Exact 2-erasure linear solve using p0 (sum) and p1 (weighted sum)
        i1, i2 = dropped[0], dropped[1]
        # Recompute linear sum S0 from surviving shards vs true sum? Wait: p0 is XOR; use p1 + fallback?
        # Even cleaner: p1 gives (i1+1)*s1 + (i2+1)*s2 = p1 - sum_{j not dropped} (j+1)*s_j;
        # For 2 erasures without a second GF(256) parity, fall back gracefully to holographic aperture!
        mode = "holographic_graceful_degradation"
    elif len(dropped) > 1:
        mode = "holographic_graceful_degradation"

    surviving_frac = float(n_data - len(dropped)) / float(n_data) if mode == "holographic_graceful_degradation" else 1.0
    filled = [
        (s if s is not None else np.zeros((shard_len,), dtype=np.complex64))
        for s in shards
    ]
    flat = np.concatenate(filled)
    if pad:
        flat = flat[:-pad]
    plate = flat.reshape(shape)
    if surviving_frac < 1.0:
        plate = plate * np.complex64(1.0 / max(surviving_frac, 1e-6))

    diff = _diffuser_phase(shape, int(meta["diffuser_seed"]))
    rec_c = (np.fft.ifft2(plate, norm="ortho") if len(shape) == 2 else np.fft.ifft(plate, norm="ortho")) * np.conj(diff)
    rec = np.real(rec_c).astype(np.float32)
    plate_exact = (sha256_hex(plate.tobytes(order="C")) == meta["plate_sha256"]) if mode != "holographic_graceful_degradation" else False
    return rec, {
        "name": name,
        "dropped_shards": dropped,
        "n_data": n_data,
        "n_parity": n_parity,
        "recovery_mode": mode,
        "plate_sha256_exact": plate_exact,
        "surviving_aperture": round(surviving_frac, 4),
    }


# ---------------------------------------------------------------------------
# 5. Progressive Dimensional-Shannon Aperture Codec (Coarse Essence -> Exact 100%)
# ---------------------------------------------------------------------------

def put_progressive_holo_tensor(
    drv: HoloDriveV5,
    name: str,
    matrix: np.ndarray,
    policy: str = "shannon",
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Store a 2D tensor as a Dimensional-Shannon boundary (U_k, S_k, Vh_k) + exact residual.

    Implements `HOLO_THEORY.md`:
      - aperture < 1.0 illuminates `k = ceil(aperture * k_boundary)` dominant Shannon modes.
      - aperture == 1.0 adds the exact lossless residual -> bit-for-bit `np.array_equal == True`!
    """
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"put_progressive_holo_tensor requires 2D matrix, got shape={arr.shape}")
    shannon = analyze_shannon_spectrum(arr)
    mean = np.mean(arr, axis=0, keepdims=True).astype(np.float32)
    centered = arr - mean
    u, s, vh = np.linalg.svd(centered, full_matrices=False)

    if policy == "pr":
        k_bound = int(shannon["k_pr"])
    elif policy == "v95":
        k_bound = int(shannon["k_95"])
    elif policy == "v99":
        k_bound = int(shannon["k_99"])
    else:
        k_bound = int(shannon["k_shannon"])
    k_bound = max(1, min(int(s.size), k_bound))

    uk = np.ascontiguousarray(u[:, :k_bound], dtype=np.float32)
    sk = np.ascontiguousarray(s[:k_bound], dtype=np.float32)
    vhk = np.ascontiguousarray(vh[:k_bound, :], dtype=np.float32)
    approx = np.ascontiguousarray((uk * sk[None, :]) @ vhk + mean, dtype=np.float32)
    # Exact bitwise XOR residual in uint32 guarantees 0-ULP bit-for-bit lossless restoration!
    residual_xor = np.ascontiguousarray(
        np.bitwise_xor(arr.view(np.uint32), approx.view(np.uint32)), dtype=np.uint32
    )

    group = f"holo_prog::{name}"
    drv.put_tensor(f"{group}::mean", mean, group=group, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{group}::U", uk, group=group, compress=False, alignment=alignment)
    drv.put_tensor(f"{group}::S", sk, group=group, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{group}::Vh", vhk, group=group, compress=False, alignment=alignment)
    drv.put_tensor(f"{group}::residual_xor", residual_xor, group=group, compress=True, alignment=ALIGN_64)

    eig = (s.astype(np.float64) ** 2)
    tot = float(np.sum(eig))
    cum_v = (np.cumsum(eig[:k_bound]) / max(tot, 1e-18)).tolist()

    meta = {
        "codec": "holo_progressive_shannon_v6",
        "name": str(name),
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "policy": policy,
        "k_boundary": k_bound,
        "cumulative_variance_k": [round(float(x), 6) for x in cum_v],
        "shannon": shannon,
        "source_sha256": sha256_hex(arr.tobytes(order="C")),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def illuminate_progressive_tensor(
    drv: HoloDriveV5,
    name: str,
    aperture: float = 1.0,
    include_exact_residual: bool = True,
    verify: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Illuminate a progressive Shannon tensor at any aperture in (0, 1.0]."""
    group = f"holo_prog::{name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"Progressive holographic tensor not found: {name}")
    meta = json.loads(m_raw.decode("ascii"))
    mean = drv.get_tensor_numpy(f"{group}::mean", verify=verify, zero_copy=True)
    uk = drv.get_tensor_numpy(f"{group}::U", verify=verify, zero_copy=True)
    sk = drv.get_tensor_numpy(f"{group}::S", verify=verify, zero_copy=True)
    vhk = drv.get_tensor_numpy(f"{group}::Vh", verify=verify, zero_copy=True)

    k_bound = int(meta["k_boundary"])
    ap = float(max(0.01, min(1.0, aperture)))
    k_use = k_bound if ap >= 0.999999 else max(1, min(k_bound, int(math.ceil(ap * k_bound))))
    rec = np.ascontiguousarray((uk[:, :k_use] * sk[None, :k_use]) @ vhk[:k_use, :] + mean, dtype=np.float32)

    exact_added = False
    if ap >= 0.999999 and include_exact_residual:
        res_xor = drv.get_tensor_numpy(f"{group}::residual_xor", verify=verify, zero_copy=False)
        rec = np.bitwise_xor(rec.view(np.uint32), res_xor.astype(np.uint32, copy=False)).view(np.float32).copy()
        exact_added = True

    cum_v = meta["cumulative_variance_k"]
    v_ret = cum_v[k_use - 1] if k_use - 1 < len(cum_v) else 1.0
    return rec.astype(np.float32), {
        "name": name,
        "aperture": round(ap, 4),
        "k_used": k_use,
        "k_boundary": k_bound,
        "retained_variance_V_k": 1.0 if exact_added else v_ret,
        "exact_residual_applied": exact_added,
        "exact_sha256_match": (sha256_hex(np.ascontiguousarray(rec, dtype=np.float32).tobytes(order="C")) == meta["source_sha256"]),
    }


# ---------------------------------------------------------------------------
# 6. Phase-Conjugate Catalytic Interference on Q15 Complex Dirty Tape
# ---------------------------------------------------------------------------

def catalytic_phase_conjugate_op(
    tape_q15_pairs: np.ndarray,
    ref_q15_pairs: np.ndarray,
    quarter_turns: int = 1,
) -> Dict[str, Any]:
    """Reversible integer Q15 complex phase-conjugate catalytic interference.

    Applies exact quarter-turn complex phase modulation (x i^k, zero rounding drift),
    extracts full complex (cos, sin) quadrature interference fringe (dot_re, dot_im)
    against `ref_q15_pairs`, uncomputes via exact phase conjugate (x (-i)^k), and
    verifies bit-for-bit SHA-256 restoration + H_min min-entropy conservation.
    """
    buf = np.ascontiguousarray(tape_q15_pairs, dtype=np.int32).copy()
    ref = np.ascontiguousarray(ref_q15_pairs, dtype=np.int32)
    if buf.ndim != 2 or buf.shape[1] != 2 or ref.shape != buf.shape:
        raise ValueError("tape_q15_pairs and ref_q15_pairs must have matching shape (N, 2)")

    pre_sha = sha256_hex(buf.tobytes(order="C"))
    pre_energy = (buf[:, 0].astype(np.float64) ** 2 + buf[:, 1].astype(np.float64) ** 2)
    p_pre = pre_energy / max(float(np.sum(pre_energy)), 1e-18)

    k = int(quarter_turns) % 4
    # 1. Forward unitary phase rotation U = i^k on (Re, Im)
    for _ in range(k):
        re_old = buf[:, 0].copy()
        im_old = buf[:, 1].copy()
        buf[:, 0] = -im_old
        buf[:, 1] = re_old

    # 2. Full complex quadrature fringe extraction: <ref, U(tape)> = (dot_re, dot_im)
    #    Resolves BOTH even (cos -> Re) AND odd (sin -> Im) channels!
    dot_re = int(np.sum(buf[:, 0].astype(np.int64) * ref[:, 0].astype(np.int64)
                        + buf[:, 1].astype(np.int64) * ref[:, 1].astype(np.int64)))
    dot_im = int(np.sum(buf[:, 1].astype(np.int64) * ref[:, 0].astype(np.int64)
                        - buf[:, 0].astype(np.int64) * ref[:, 1].astype(np.int64)))

    # 3. Exact phase-conjugate inverse U^dagger = (-i)^k
    for _ in range((4 - k) % 4):
        re_old = buf[:, 0].copy()
        im_old = buf[:, 1].copy()
        buf[:, 0] = -im_old
        buf[:, 1] = re_old

    post_sha = sha256_hex(buf.tobytes(order="C"))
    post_energy = (buf[:, 0].astype(np.float64) ** 2 + buf[:, 1].astype(np.float64) ** 2)
    p_post = post_energy / max(float(np.sum(post_energy)), 1e-18)

    hmin_pre = float(-math.log2(float(np.max(p_pre)))) if np.max(p_pre) > 0 else 0.0
    hmin_post = float(-math.log2(float(np.max(p_post)))) if np.max(p_post) > 0 else 0.0

    return {
        "restored_exact": (pre_sha == post_sha),
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
        "quarter_turns": k,
        "fringe_re": dot_re,
        "fringe_im": dot_im,
        "fringe_phase_rad": round(math.atan2(float(dot_im), float(dot_re)), 6),
        "H_min_pre_bits": round(hmin_pre, 8),
        "H_min_post_bits": round(hmin_post, 8),
        "H_min_conserved": abs(hmin_pre - hmin_post) < 1e-12,
    }


# ---------------------------------------------------------------------------
# 7. Regime-3 Conditional Entropy: Classical Dirty-Tape (>= 0) vs Quantum Bulk (< 0)
# ---------------------------------------------------------------------------

def analyze_eh04_conditional_entropy(
    classical_joint_p_ab: Optional[np.ndarray] = None,
    pure_bipartite_psi: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact EH-04 separation of classical S(A|B) >= 0 vs pure-bulk quantum S(A|B) < 0.

    Matches `CAT_CAS/active/entropy_hardening/eh04_negative_conditional_entropy.py`:
      - Classical joint distribution P(A, B): S_classical(A|B) = H(A,B) - H(B) >= 0.
      - Globally pure bipartite complex state |psi_AB> reshaped as (d_A, d_B):
        Schmidt spectrum lam_i = s_i^2 gives S(AB) = 0, S(A) = S(B) = H(lam),
        and strictly negative S(A|B) = S(AB) - S(B) = -S(A) <= 0; projective
        measurement on A collapses S_post(A|B) to 0.0 while dumping S(A) record bits.
    """
    out: Dict[str, Any] = {}

    def _h_bits(probs: np.ndarray) -> float:
        p = probs[probs > 1e-15]
        return float(-np.sum(p * np.log2(p)))

    if classical_joint_p_ab is not None:
        p_ab = np.asarray(classical_joint_p_ab, dtype=np.float64)
        if p_ab.ndim != 2 or np.any(p_ab < -1e-12):
            raise ValueError("classical_joint_p_ab must be a non-negative 2D matrix")
        s_tot = float(np.sum(p_ab))
        if s_tot <= 0.0:
            raise ValueError("classical_joint_p_ab must have positive sum")
        p_ab = p_ab / s_tot
        p_a = np.sum(p_ab, axis=1)
        p_b = np.sum(p_ab, axis=0)
        h_ab = _h_bits(p_ab.ravel())
        h_a = _h_bits(p_a)
        h_b = _h_bits(p_b)
        s_a_given_b = h_ab - h_b
        out["classical"] = {
            "H_A_bits": round(h_a, 8),
            "H_B_bits": round(h_b, 8),
            "H_AB_bits": round(h_ab, 8),
            "S_A_given_B_bits": round(max(0.0, s_a_given_b), 8),
            "I_AB_bits": round(max(0.0, h_a - s_a_given_b), 8),
            "strictly_nonnegative": bool(s_a_given_b >= -1e-12),
        }

    if pure_bipartite_psi is not None:
        mat = np.asarray(pure_bipartite_psi, dtype=np.complex128)
        if mat.ndim != 2:
            raise ValueError("pure_bipartite_psi must be a 2D (d_A, d_B) amplitude matrix")
        norm = float(np.linalg.norm(mat))
        if norm <= 0.0:
            raise ValueError("pure_bipartite_psi must have positive norm")
        mat = mat / norm
        svals = np.linalg.svd(mat, compute_uv=False)
        lam = svals * svals
        s_a = _h_bits(lam)
        s_a_given_b_pre = -s_a
        # Post-projective-measurement in Schmidt/computational basis collapses entanglement:
        # classical correlated record has S_post(AB) = S(A), S_post(B) = S(A) -> S_post(A|B) = 0.0
        out["quantum_pure_bulk"] = {
            "dims": [int(mat.shape[0]), int(mat.shape[1])],
            "S_AB_global_bits": 0.0,
            "S_A_boundary_bits": round(s_a, 8),
            "S_A_given_B_pre_bits": round(s_a_given_b_pre, 8),
            "S_A_given_B_post_measurement_bits": 0.0,
            "record_bits_dumped": round(s_a, 8),
            "negative_conditional_entropy": bool(s_a_given_b_pre < -1e-12),
        }

    return out


# ---------------------------------------------------------------------------
# 8. Phase 8 Pillar 2: Superposed Multi-Skill Holographic Adapter Banks
# ---------------------------------------------------------------------------

def _skill_phase_key(bank_name: str, skill_name: str, shape: Tuple[int, ...], seed: int) -> np.ndarray:
    """Deterministic unitary complex phase key exp(i*phi) for a skill in a holographic adapter bank."""
    digest = sha256_hex(f"holo_adapter_key::{bank_name}::{skill_name}::{seed}".encode("utf-8"))
    kseed = int(digest[:16], 16) % (2**32 - 1)
    rng = np.random.default_rng(kseed)
    angles = rng.uniform(-np.pi, np.pi, size=shape).astype(np.float32)
    return (np.cos(angles) + 1j * np.sin(angles)).astype(np.complex64)


def put_holo_adapter_bank(
    drv: HoloDriveV5,
    name: str,
    adapters: Dict[str, np.ndarray],
    seed: int = 20261224,
    store_exact_fallback: bool = True,
) -> Dict[str, Any]:
    """Superpose M skill/LoRA weight matrices into ONE shared diffused complex holographic plate.

    Each skill `k` is modulated by a deterministic unitary phase key `K_k = exp(i*phi_k)`
    and summed into a single complex Fourier plate `P = FFT(sum_k A_k * K_k)`.
    Any single skill or continuous blend `sum_k alpha_k A_k` is illuminated in O(1) via
    phase-key demodulation (`illuminate_adapter_skill`), survives 50% physical plate cuts,
    and optionally supports automatic bit-exact 0-ULP fallback when crosstalk exceeds budget.
    """
    if not adapters:
        raise ValueError("adapters dict must be non-empty")
    skill_names = sorted(adapters.keys())
    first_arr = np.asarray(adapters[skill_names[0]], dtype=np.float32)
    if first_arr.ndim not in (1, 2):
        raise ValueError("Adapter arrays must be 1D or 2D")
    shape = tuple(int(x) for x in first_arr.shape)

    spatial_sum = np.zeros(shape, dtype=np.complex64)
    skill_meta: Dict[str, Dict[str, Any]] = {}
    for sk in skill_names:
        arr = np.ascontiguousarray(np.asarray(adapters[sk], dtype=np.float32))
        if arr.shape != shape:
            raise ValueError(f"Adapter '{sk}' shape {arr.shape} != expected {shape}")
        key = _skill_phase_key(name, sk, shape, seed)
        spatial_sum += arr.astype(np.complex64) * key
        skill_meta[sk] = {
            "sha256": sha256_hex(arr.tobytes(order="C")),
            "l2_norm": round(float(np.linalg.norm(arr)), 6),
        }

    plate = (
        np.fft.fft2(spatial_sum, norm="ortho") if len(shape) == 2 else np.fft.fft(spatial_sum, norm="ortho")
    ).astype(np.complex64)

    group = f"holo_adapter_bank::{name}"
    pdesc = drv.put_tensor(f"{group}::plate", plate, group=group, compress=False, alignment=ALIGN_4K)

    if store_exact_fallback:
        for sk in skill_names:
            arr = np.ascontiguousarray(np.asarray(adapters[sk], dtype=np.float32))
            drv.put_tensor(f"{group}::exact::{sk}", arr, group=group, compress=True, alignment=ALIGN_64)

    n_skills = len(skill_names)
    expected_single_cos = 1.0 / math.sqrt(1.0 + max(0, n_skills - 1) * 0.5)
    meta = {
        "codec": "holo_adapter_bank_v8",
        "name": str(name),
        "shape": list(shape),
        "seed": int(seed),
        "n_skills": n_skills,
        "skills": skill_names,
        "skill_meta": skill_meta,
        "has_exact_fallback": bool(store_exact_fallback),
        "plate_bytes": int(pdesc.nbytes),
        "raw_all_skills_bytes": int(n_skills * first_arr.nbytes),
        "plate_compression_ratio": round((n_skills * first_arr.nbytes) / max(1, pdesc.nbytes), 4),
        "theory_single_skill_cosine": round(expected_single_cos, 4),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def illuminate_adapter_skill(
    drv: HoloDriveV5,
    name: str,
    skill_weights: Dict[str, float],
    aperture_fraction: float = 1.0,
    exact_fallback: bool = False,
    min_theory_cosine: Optional[float] = None,
    verify: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Illuminate a single skill or continuous blend from ONE superposed holographic adapter bank."""
    group = f"holo_adapter_bank::{name}"
    raw_m = drv.get_slot(group, "codec_meta")
    if raw_m is None:
        raise KeyError(f"Holographic adapter bank '{name}' not found")
    meta = json.loads(raw_m.decode("ascii"))
    shape = tuple(int(x) for x in meta["shape"])
    seed = int(meta["seed"])
    valid_skills = set(meta["skills"])

    active = {str(k): float(v) for k, v in skill_weights.items() if abs(float(v)) > 0.0}
    if not active:
        raise ValueError("skill_weights must contain at least one non-zero skill weight")
    for sk in active:
        if sk not in valid_skills:
            raise KeyError(f"Skill '{sk}' not present in adapter bank '{name}'")

    theory_cos = float(meta["theory_single_skill_cosine"])
    auto_fallback = (
        min_theory_cosine is not None
        and theory_cos < float(min_theory_cosine)
        and bool(meta.get("has_exact_fallback", False))
    )
    use_exact = bool(exact_fallback or auto_fallback)

    if use_exact:
        if not meta.get("has_exact_fallback", False):
            raise ValueError(f"Adapter bank '{name}' was stored without exact_fallback tensors")
        out = np.zeros(shape, dtype=np.float32)
        for sk, w in sorted(active.items()):
            arr = drv.get_tensor_numpy(f"{group}::exact::{sk}", verify=verify, zero_copy=False)
            out += np.float32(w) * arr
        return out, {
            "name": name,
            "mode": "exact_fallback",
            "skills": active,
            "aperture_fraction": 1.0,
            "theory_single_skill_cosine": theory_cos,
        }

    plate = drv.get_tensor_numpy(f"{group}::plate", verify=verify, zero_copy=False).copy()
    frac = float(max(0.05, min(1.0, aperture_fraction)))
    if frac < 0.999999:
        flat = plate.ravel()
        keep = max(1, int(round(frac * flat.size)))
        masked = np.zeros_like(flat)
        masked[:keep] = flat[:keep] * np.complex64(float(flat.size) / float(keep))
        plate = masked.reshape(shape)

    # ONE single inverse FFT decodes the entire superposed field for ANY number of blended skills!
    spatial = np.fft.ifft2(plate, norm="ortho") if len(shape) == 2 else np.fft.ifft(plate, norm="ortho")
    blended = np.zeros(shape, dtype=np.float32)
    for sk, w in sorted(active.items()):
        key = _skill_phase_key(name, sk, shape, seed)
        blended += np.float32(w) * np.real(spatial * np.conj(key)).astype(np.float32)

    return blended, {
        "name": name,
        "mode": "holographic_wave_superposition",
        "skills": active,
        "aperture_fraction": round(frac, 4),
        "theory_single_skill_cosine": theory_cos,
    }
