"""index_v5.py - Pillar 2B: Zero-JSON Binary mmap CSR + Multi-Probe T^D Phase Index & Cross-Modal Query.

Eliminates `json.loads()` on cold mount/query for large HFS5 drives by storing
4K-aligned zero-copy binary tables directly inside HFS5:
  - `__sys_index::csr_keys`     (sorted uint64 FNV-1a token hashes, O(log V) searchsorted)
  - `__sys_index::csr_offsets`  (uint32 CSR pointer array, len = V + 1)
  - `__sys_index::csr_postings` (uint32 page_id postings)
  - `__sys_index::phase_matrix` (contiguous int16 (N_valid, D) phase-torus matrix)
  - `__sys_index::phase_codes`  (uint32 SimHash bucket codes for sub-linear multi-probe pruning)
  - `__sys_index::phase_proj`   (float32 (n_bits, D) deterministic orthogonal sign projections)
  - `__sys_index::phase_pids`   (uint32 valid page_ids aligned with phase_matrix rows)
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .holo_v5 import HoloDriveV5
from .phase_v5 import encode_text_phase_q15, phase_similarity_q15, tokenize_hashes
from .spec_v5 import ALIGN_4K, ALIGN_64, canonical_json_bytes

SYS_INDEX_GROUP = "__sys_index"


def _fnv1a_64_list(text: str, max_toks: int = 512) -> List[int]:
    """Deterministic uint64 token hashes aligned with `tokenize_hashes`."""
    return [int(h, 16) for h in tokenize_hashes(text, max_toks=max_toks)]


def _make_sign_projections(dim: int, n_bits: int, seed: int = 20261224) -> np.ndarray:
    rng = np.random.default_rng(seed + dim * 31 + n_bits * 7)
    mat = rng.standard_normal((n_bits, dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return np.ascontiguousarray(mat / norms, dtype=np.float32)


def _simhash_codes(phase_mat_q15: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """Compute uint32 SimHash bit-signature codes for a (N, D) int16 Q15 phase matrix."""
    if phase_mat_q15.shape[0] == 0:
        return np.zeros((0,), dtype=np.uint32)
    # Map Q15 phase angle theta to unit circle cos/sin proxy: cos(theta) via linear projection on radians
    rad = phase_mat_q15.astype(np.float32) * (np.float32(math.pi) / np.float32(32768.0))
    feats = np.cos(rad)
    dots = feats @ proj.T  # (N, n_bits)
    bits = (dots >= 0.0).astype(np.uint32)
    n_bits = proj.shape[0]
    weights = (np.uint32(1) << np.arange(n_bits, dtype=np.uint32))
    return np.sum(bits * weights[None, :], axis=1, dtype=np.uint32)


def _popcount_u32_xor(codes: np.ndarray, q_code: int) -> np.ndarray:
    x = np.bitwise_xor(codes, np.uint32(q_code))
    # Parallel SWAR Hamming weight in pure NumPy uint32
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (((x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)
    return x


def build_binary_index(
    drv: HoloDriveV5,
    n_bits: int = 12,
    alignment: int = ALIGN_4K,
) -> Dict[str, Any]:
    """Build 4K-aligned zero-copy binary CSR + SimHash phase-torus tables inside `drv`."""
    t0 = time.perf_counter()
    if not (4 <= int(n_bits) <= 24):
        raise ValueError("n_bits must be between 4 and 24")

    valid_pages = [p for p in drv.pages if p.page_epoch >= p.valid_epoch]
    inv: Dict[int, List[int]] = {}
    for p in valid_pages:
        txt = drv._read_ref_bytes(p.text_ref).decode("utf-8", errors="ignore")
        for h in _fnv1a_64_list(txt):
            inv.setdefault(h, []).append(int(p.page_id))

    sorted_keys = sorted(inv.keys())
    keys_arr = np.array(sorted_keys, dtype=np.uint64)
    offsets = np.zeros((len(sorted_keys) + 1,), dtype=np.uint32)
    postings_list: List[int] = []
    cur = 0
    for i, k in enumerate(sorted_keys):
        pl = inv[k]
        offsets[i] = cur
        postings_list.extend(pl)
        cur += len(pl)
    offsets[len(sorted_keys)] = cur
    postings_arr = np.array(postings_list, dtype=np.uint32)

    # Phase matrix for dominant int16 phase_dim
    int16_pages = [p for p in valid_pages if p.phase_dtype == "int16"]
    phase_dim = int(int16_pages[0].phase_dim) if int16_pages else 128
    same_dim_pages = [p for p in int16_pages if p.phase_dim == phase_dim]
    if same_dim_pages:
        phase_mat = np.stack([drv.read_page_phase(p.page_id) for p in same_dim_pages], axis=0).astype(np.int16)
        phase_pids = np.array([int(p.page_id) for p in same_dim_pages], dtype=np.uint32)
    else:
        phase_mat = np.zeros((0, phase_dim), dtype=np.int16)
        phase_pids = np.zeros((0,), dtype=np.uint32)

    proj = _make_sign_projections(phase_dim, int(n_bits))
    codes = _simhash_codes(phase_mat, proj)

    drv.put_tensor(f"{SYS_INDEX_GROUP}::csr_keys", keys_arr, group=SYS_INDEX_GROUP, compress=False, alignment=alignment)
    drv.put_tensor(f"{SYS_INDEX_GROUP}::csr_offsets", offsets, group=SYS_INDEX_GROUP, compress=False, alignment=alignment)
    drv.put_tensor(f"{SYS_INDEX_GROUP}::csr_postings", postings_arr, group=SYS_INDEX_GROUP, compress=False, alignment=alignment)
    drv.put_tensor(f"{SYS_INDEX_GROUP}::phase_matrix", phase_mat, group=SYS_INDEX_GROUP, compress=False, alignment=alignment)
    drv.put_tensor(f"{SYS_INDEX_GROUP}::phase_codes", codes, group=SYS_INDEX_GROUP, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{SYS_INDEX_GROUP}::phase_proj", proj, group=SYS_INDEX_GROUP, compress=False, alignment=ALIGN_64)
    drv.put_tensor(f"{SYS_INDEX_GROUP}::phase_pids", phase_pids, group=SYS_INDEX_GROUP, compress=False, alignment=ALIGN_64)

    meta = {
        "version": 1,
        "n_pages_total": len(drv.pages),
        "n_pages_valid": len(valid_pages),
        "vocab_size": int(keys_arr.size),
        "total_postings": int(postings_arr.size),
        "phase_dim": phase_dim,
        "phase_rows": int(phase_mat.shape[0]),
        "n_bits": int(n_bits),
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    drv.put_slot(SYS_INDEX_GROUP, "meta_json", canonical_json_bytes(meta), compress=False)
    return meta


def has_binary_index(drv: HoloDriveV5) -> bool:
    return (SYS_INDEX_GROUP, "meta_json") in drv.slots


def query_binary_index(
    drv: HoloDriveV5,
    query_text: str,
    top_k: int = 5,
    mode: str = "hybrid",
    probe_hamming: int = 3,
    exact_threshold: int = 1024,
    verify: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Query a drive directly off zero-copy 4K mmap CSR + SimHash phase tables (zero json.loads)."""
    t0 = time.perf_counter()
    if not has_binary_index(drv):
        raise KeyError("Drive has no binary CSR+LSH index; call build_binary_index(drv) and commit()")

    keys = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::csr_keys", verify=verify, zero_copy=True)
    offsets = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::csr_offsets", verify=verify, zero_copy=True)
    postings = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::csr_postings", verify=verify, zero_copy=True)
    phase_mat = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::phase_matrix", verify=verify, zero_copy=True)
    phase_codes = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::phase_codes", verify=verify, zero_copy=True)
    phase_proj = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::phase_proj", verify=verify, zero_copy=True)
    phase_pids = drv.get_tensor_numpy(f"{SYS_INDEX_GROUP}::phase_pids", verify=verify, zero_copy=True)

    n_pages = max(1, len(drv.pages))
    idf_acc: Dict[int, float] = {}
    max_idf = 1e-6

    if mode != "torus" and keys.size > 0:
        q_hashes = _fnv1a_64_list(query_text, max_toks=64)
        missing_w = math.log((float(n_pages) + 1.5) / 0.5)
        for qh in q_hashes:
            q_u64 = np.uint64(qh)
            pos = int(np.searchsorted(keys, q_u64))
            if pos < keys.size and keys[pos] == q_u64:
                p0 = int(offsets[pos])
                p1 = int(offsets[pos + 1])
                df = p1 - p0
                w = math.log((float(n_pages) + 1.5) / (float(df) + 0.5))
                max_idf += w
                for pid in postings[p0:p1].tolist():
                    idf_acc[pid] = idf_acc.get(pid, 0.0) + w
            else:
                max_idf += missing_w
    inv_max_idf = 1.0 / max_idf

    n_rows = int(phase_mat.shape[0])
    phase_dim = int(phase_mat.shape[1]) if phase_mat.ndim == 2 else 128
    torus_sims: Dict[int, float] = {}
    pruned_used = False
    cand_count = 0

    if mode != "idf" and n_rows > 0:
        qp = encode_text_phase_q15(query_text, torus_dim=phase_dim)
        if n_rows > exact_threshold:
            q_code = int(_simhash_codes(qp[None, :], phase_proj)[0])
            dists = _popcount_u32_xor(phase_codes, q_code)
            cand_mask = dists <= np.uint32(probe_hamming)
            # Always union IDF-matched pages so keyword matches are never dropped by SimHash pruning
            if idf_acc:
                idf_pid_set = set(idf_acc.keys())
                idf_mask = np.isin(phase_pids, np.fromiter(idf_pid_set, dtype=np.uint32, count=len(idf_pid_set)))
                cand_mask = np.logical_or(cand_mask, idf_mask)
            cand_idx = np.nonzero(cand_mask)[0]
            if cand_idx.size < min(top_k * 4, n_rows):
                # Fallback to nearest Hamming candidates if probe radius was too tight
                cand_idx = np.argsort(dists)[: min(max(top_k * 8, 64), n_rows)]
            pruned_used = True
        else:
            cand_idx = np.arange(n_rows, dtype=np.int64)
        cand_count = int(cand_idx.size)
        sub_mat = np.ascontiguousarray(phase_mat[cand_idx], dtype=np.int16)
        from .accel_v5 import get_hfs5_accel
        acc_c11 = get_hfs5_accel(optional=True)
        if acc_c11 is not None:
            sims = acc_c11.phase_batch_sim_q15(qp, sub_mat).tolist()
        else:
            sims = [phase_similarity_q15(qp, sub_mat[i]) for i in range(sub_mat.shape[0])]
        for r_i, sv in zip(cand_idx.tolist(), sims):
            torus_sims[int(phase_pids[r_i])] = float(sv)

    # Candidate union of scored page_ids
    cand_pids = set(idf_acc.keys()) | set(torus_sims.keys())
    scored: List[Tuple[float, int, float, float, float]] = []
    for pid in cand_pids:
        rec = drv.pages[pid]
        if rec.page_epoch < rec.valid_epoch:
            continue
        t_sc = torus_sims.get(pid, 0.0)
        i_sc = idf_acc.get(pid, 0.0) * inv_max_idf if mode != "torus" else 0.0
        c_sc = rec.credit_score
        if mode == "torus":
            tot = t_sc + 0.18 * c_sc
        elif mode == "idf":
            tot = i_sc
        else:
            tot = 0.45 * t_sc + 0.85 * i_sc + 0.18 * c_sc
        scored.append((tot, -pid, t_sc, i_sc, c_sc))

    scored.sort(reverse=True)
    hits: List[Dict[str, Any]] = []
    for tot, neg_pid, t_sc, i_sc, c_sc in scored[:top_k]:
        pid = -neg_pid
        rec = drv.pages[pid]
        hits.append({
            "page_id": pid,
            "rel_path": rec.rel_path,
            "lines": [rec.line_start, rec.line_end],
            "total_score": round(float(tot), 5),
            "torus_score": round(float(t_sc), 5),
            "idf_score": round(float(i_sc), 5),
            "credit_score": round(float(c_sc), 5),
            "text": drv.read_page(pid),
        })

    telemetry = {
        "query_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "zero_json_index": True,
        "simhash_pruned": pruned_used,
        "phase_candidates_scored": cand_count,
        "total_phase_rows": n_rows,
        "csr_mmap_backed": bool(keys.base is drv._mm or isinstance(keys.base, memoryview)),
    }
    return hits, telemetry


# ---------------------------------------------------------------------------
# Cross-Modal Query (Pages + Geometries + Tensors + Verified Episodes)
# ---------------------------------------------------------------------------

def query_cross_modal(
    drv: HoloDriveV5,
    text: Optional[str] = None,
    carrier_type: Optional[str] = None,
    restored: Optional[bool] = None,
    tensor_group: Optional[str] = None,
    min_phase_cos: float = -1.0,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Unified cross-modal search across pages, geometries, tensors, and verified episodes."""
    t0 = time.perf_counter()

    # 1. Pages (prefer zero-copy binary index if present)
    page_hits: List[Dict[str, Any]] = []
    page_tel: Dict[str, Any] = {}
    if text:
        if has_binary_index(drv):
            page_hits, page_tel = query_binary_index(drv, text, top_k=top_k, mode="hybrid")
        else:
            page_hits = drv.query(text, top_k=top_k, mode="hybrid")
            page_tel = {"zero_json_index": False}
        if min_phase_cos > -1.0:
            page_hits = [h for h in page_hits if float(h["torus_score"]) >= min_phase_cos]

    # 2. Geometries filtered by invariant metadata + optional phase/text affinity
    q_phase = encode_text_phase_q15(text, torus_dim=128) if text else None
    geo_hits: List[Dict[str, Any]] = []
    for gid, gd in drv.geometries.items():
        if carrier_type is not None and gd.carrier_type != carrier_type:
            continue
        if restored is not None and bool(gd.restored) != bool(restored):
            continue
        score = 1.0
        if text is not None and q_phase is not None:
            g_sig = f"{gid} {gd.schema_family} {gd.carrier_type} restored={gd.restored}"
            g_phase = encode_text_phase_q15(g_sig, torus_dim=128)
            score = phase_similarity_q15(q_phase, g_phase)
            if text.lower() in gid.lower():
                score += 0.5
            if score < min_phase_cos:
                continue
        geo_hits.append({
            "geo_id": gid,
            "carrier_type": gd.carrier_type,
            "restored": gd.restored,
            "schema_version": gd.schema_version,
            "object_digest": gd.object_digest,
            "score": round(float(score), 5),
        })
    geo_hits.sort(key=lambda x: (-x["score"], x["geo_id"]))
    geo_hits = geo_hits[:top_k]

    # 3. Tensors matching optional group or text substring
    tensor_hits: List[Dict[str, Any]] = []
    for tname, td in sorted(drv.tensors.items()):
        if tname.startswith(f"{SYS_INDEX_GROUP}::"):
            continue
        if tensor_group is not None and td.group != tensor_group:
            continue
        if text is not None and (text.lower() not in tname.lower() and text.lower() not in td.group.lower()):
            continue
        tensor_hits.append({
            "name": tname,
            "group": td.group,
            "dtype": td.dtype,
            "shape": list(td.shape),
            "nbytes": td.nbytes,
            "aligned_4k": (td.block_ref.payload_off % ALIGN_4K == 0) if td.block_ref.payload_off >= 0 else False,
        })
    tensor_hits = tensor_hits[:top_k]

    # 4. Verified episodes matching text
    ep_hits: List[Dict[str, Any]] = []
    for ep in drv.get_episodes():
        if text is None or text.lower() in json.dumps(ep, sort_keys=True).lower():
            ep_hits.append(ep)
    ep_hits = ep_hits[:top_k]

    return {
        "query_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "pages": page_hits,
        "page_index_telemetry": page_tel,
        "geometries": geo_hits,
        "tensors": tensor_hits,
        "episodes": ep_hits,
    }
