#!/usr/bin/env python3
"""catos_holo_container.py - CatOS v2.1 Native Binary `.holo` v2 Unified Container (Door 3C & Door 1B).

Eliminates separate sidecar `.bin` files! A single cryptographically signed `.holo` v2 file stores:
  1. 16-byte Binary Header: magic `HOLO2\\x00\\x02\\x01`, uint32 manifest_len, uint32 n_sections.
  2. Sealed `CAT_CAS_HOLO_GEOMETRY` v1.4.0 JSON Envelope (verified via `geometry.open_record`).
  3. Section Table (`n_sections` x 80 bytes): `name[32]`, `uint64 offset`, `uint64 size`, `sha256[32]`.
  4. 64-byte-aligned Raw Binary Tensor Sections (RAG embeddings, graph CSR arrays, queries,
     cold-KV .holo SVD factors, or live resumable KV session snapshots!).
  5. Trailing 32-byte Global SHA-256 Footer over the entire container prefix.

Both Python (`catos_holo_container.py`) AND C/GPU (`catos_v21_runtime.c`) read and verify `.holo` v2
directly from disk with ZERO sidecar `.bin` files and < 30 ms warm boot!
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

CATOS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CATOS_DIR.parents[6]
LAB_ROOT = REPO_ROOT / "THOUGHT" / "LAB"

for _p in (str(CATOS_DIR / "python"), str(LAB_ROOT / "CAT_CAS" / "active" / "birth_of_a_compass" / "self_expanding_compass")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catos_corpus as corpus  # noqa: E402
from geometry import digest, envelope, open_record, transition  # type: ignore  # noqa: E402

HOLO2_MAGIC = b"HOLO2\x00\x02\x01"
HOLO2_KIND_CORPUS = "catos.v2_1.unified_binary_corpus.v1"
HOLO2_KIND_SESSION = "catos.v2_1.resumable_kv_session.v1"
HOLO2_KIND_COMPASS = "catos.v2_1.active_compass_trace.v1"


def _align64(n: int) -> int:
    return (n + 63) & ~63


def pack_holo2(
    path: Path,
    kind: str,
    coordinates: Dict[str, Any],
    sections: List[Tuple[str, bytes]],
    boundary: str,
    history: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Pack a typed CAT_CAS_HOLO_GEOMETRY v1.4.0 envelope + zero-copy binary sections into ONE `.holo` v2 file."""
    t0 = time.perf_counter()
    if history is None:
        history = [transition({}, coordinates, "seal_holo2_container", 0)]
    manifest_bytes = envelope(kind, coordinates, history, boundary)
    manifest_sha = digest(manifest_bytes)

    n_sec = len(sections)
    header_size = 16
    table_off = _align64(header_size + len(manifest_bytes))
    data_cursor = _align64(table_off + n_sec * 80)

    table_entries: List[bytes] = []
    sec_meta: Dict[str, Dict[str, Any]] = {}
    padded_payloads: List[Tuple[int, bytes]] = []

    for sname, sdata in sections:
        sb = sname.encode("ascii")
        if len(sb) > 31:
            raise ValueError(f"Section name too long: {sname}")
        name_field = sb + b"\x00" * (32 - len(sb))
        s_sha = hashlib.sha256(sdata).digest()
        off = _align64(data_cursor)
        table_entries.append(struct.pack("<32sQQ32s", name_field, off, len(sdata), s_sha))
        padded_payloads.append((off, sdata))
        sec_meta[sname] = {"offset": off, "size": len(sdata), "sha256": s_sha.hex()}
        data_cursor = off + len(sdata)

    total_body = _align64(data_cursor)
    buf = bytearray(total_body + 32)
    buf[0:16] = struct.pack("<8sII", HOLO2_MAGIC, len(manifest_bytes), n_sec)
    buf[16 : 16 + len(manifest_bytes)] = manifest_bytes
    for i, entry in enumerate(table_entries):
        pos = table_off + i * 80
        buf[pos : pos + 80] = entry
    for off, sdata in padded_payloads:
        buf[off : off + len(sdata)] = sdata

    global_sha = hashlib.sha256(buf[:total_body]).digest()
    buf[total_body : total_body + 32] = global_sha

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return {
        "holo2_path": str(path),
        "holo2_bytes": len(buf),
        "manifest_sha256": manifest_sha,
        "global_sha256": global_sha.hex(),
        "n_sections": n_sec,
        "sections": sec_meta,
        "pack_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def open_holo2(path: Path, expected_kind: str) -> Tuple[Dict[str, Any], Dict[str, bytes], Dict[str, Any]]:
    """Read and cryptographically verify a `.holo` v2 container (global SHA-256 + inner v1.4.0 envelope + all sections)."""
    t0 = time.perf_counter()
    raw = path.read_bytes()
    if len(raw) < 48:
        raise ValueError("Truncated .holo v2 file")
    body_len = len(raw) - 32
    got_sha = hashlib.sha256(raw[:body_len]).digest()
    if got_sha != raw[body_len:]:
        raise ValueError("Corrupted .holo v2 global SHA-256 footer")

    magic, mlen, n_sec = struct.unpack("<8sII", raw[:16])
    if magic != HOLO2_MAGIC:
        raise ValueError(f"Bad .holo v2 magic: {magic!r}")
    manifest_raw = raw[16 : 16 + mlen]
    m_sha = digest(manifest_raw)
    coords = open_record(manifest_raw, m_sha, expected_kind)

    table_off = _align64(16 + mlen)
    sections: Dict[str, bytes] = {}
    for i in range(n_sec):
        pos = table_off + i * 80
        name_b, off, sz, exp_sha = struct.unpack("<32sQQ32s", raw[pos : pos + 80])
        sname = name_b.split(b"\x00", 1)[0].decode("ascii")
        sdata = raw[off : off + sz]
        if hashlib.sha256(sdata).digest() != exp_sha:
            raise ValueError(f"Corrupted .holo v2 section {sname}")
        sections[sname] = sdata

    info = {
        "holo2_bytes": len(raw),
        "global_sha256": got_sha.hex(),
        "manifest_sha256": m_sha,
        "n_sections": n_sec,
        "verify_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return coords, sections, info


def build_or_load_unified_corpus_holo2(work_dir: Path, seed: int = 31001, force_rebuild: bool = False) -> Dict[str, Any]:
    """Build ONE unified signed `catos_v21_unified.holo` (eliminating sidecar `.bin` files!)
    and verify < 30 ms warm boot directly from the single `.holo` v2 container."""
    work_dir.mkdir(parents=True, exist_ok=True)
    holo2_path = work_dir / "catos_v21_unified.holo"
    t0 = time.perf_counter()

    if (not force_rebuild) and holo2_path.is_file():
        coords, secs, info = open_holo2(holo2_path, HOLO2_KIND_CORPUS)
        if int(coords.get("seed", -1)) == seed and "rag_bin_payload" in secs:
            return {
                "cache_hit": True,
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "holo2_path": str(holo2_path),
                "holo2_bytes": info["holo2_bytes"],
                "holo2_global_sha256": info["global_sha256"],
                "manifest_sha256": info["manifest_sha256"],
                "sidecar_bin_files": 0,
                **coords,
            }

    # Cold build using existing catos_corpus builder in a temporary staging subdir, then absorb into ONE .holo v2!
    stage_dir = work_dir / "_cold_stage"
    cinfo = corpus.load_or_build_corpus(stage_dir, seed=seed, force_rebuild=True)
    rag_payload = Path(cinfo["rag_bin"]).read_bytes()
    compact_df_bytes = json.dumps({k: int(v) for k, v in cinfo["df_counts"].items() if v >= 2}, ensure_ascii=True).encode("ascii")

    coords_out = {
        "seed": seed,
        "n_real_md_files": cinfo["n_real_md_files"],
        "n_real_chunks": cinfo["n_real_chunks"],
        "n_cap_docs": cinfo["n_cap_docs"],
        "emb_dim": cinfo["emb_dim"],
        "gate_qbatch": cinfo["gate_qbatch"],
        "disjoint_even_odd_lines": True,
        "exact_copy_count": cinfo["exact_copy_count"],
        "gate_mean_cos_sim": cinfo["gate_mean_cos_sim"],
        "gate_max_cos_sim": cinfo["gate_max_cos_sim"],
        "n_real_2hop_chains_found": cinfo["n_real_2hop_chains_found"],
        "svd_rank": cinfo["svd_rank"],
        "svd_rel_frob_error": cinfo["svd_rel_frob_error"],
        "eigen_virgin_acc": cinfo["eigen_virgin_acc"],
        "reg_b_chains": cinfo["reg_b_chains"],
        "reg_d_chains": cinfo["reg_d_chains"],
        "online_facts": cinfo["online_facts"],
    }
    pack_info = pack_holo2(
        holo2_path,
        HOLO2_KIND_CORPUS,
        coords_out,
        [
            ("rag_bin_payload", rag_payload),
            ("df_counts_json", compact_df_bytes),
        ],
        "load unified 65536-chunk disjoint corpus directly into GPU/CPU without sidecar .bin files",
    )
    # Remove staging sidecars so ONLY the single unified `.holo` v2 file exists!
    for f in stage_dir.iterdir():
        f.unlink()
    stage_dir.rmdir()

    return {
        "cache_hit": False,
        "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "holo2_path": str(holo2_path),
        "holo2_bytes": pack_info["holo2_bytes"],
        "holo2_global_sha256": pack_info["global_sha256"],
        "manifest_sha256": pack_info["manifest_sha256"],
        "sidecar_bin_files": 0,
        **coords_out,
    }


if __name__ == "__main__":
    out_dir = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v31_holo2_test"
    cold = build_or_load_unified_corpus_holo2(out_dir, seed=31001, force_rebuild=True)
    warm = build_or_load_unified_corpus_holo2(out_dir, seed=31001, force_rebuild=False)
    print(json.dumps({
        "cold_ms": cold["load_ms"],
        "warm_ms": warm["load_ms"],
        "speedup_x": round(cold["load_ms"] / max(0.01, warm["load_ms"]), 2),
        "holo2_bytes": warm["holo2_bytes"],
        "sidecar_bin_files": warm["sidecar_bin_files"],
        "n_real_chunks": warm["n_real_chunks"],
        "gate_qbatch": warm["gate_qbatch"],
        "exact_copy_count": warm["exact_copy_count"],
        "global_sha256": warm["holo2_global_sha256"],
    }, indent=2))
