"""git_weights_v5.py - Pillar 1: Git for Neural Weights & Geometric Manifolds in HFS5.

Provides:
  1. Sub-tensor tiled/paged storage (`put_paged_tensor`, `get_paged_tensor`,
     `patch_paged_tensor_rows`) so multi-generation training/evolution checkpoints
     append ONLY changed tiles (O(changed_tiles) instead of O(full_model)).
  2. Structural weight & manifold diffing (`diff_weights`) across any two
     generations (within one drive or across two drives), reporting exact per-tensor
     L-inf delta, relative L2 drift, cosine similarity, tile reuse ratio, and
     geometry/page/episode lineage deltas.
  3. Cryptographic multi-agent DAG merging (`merge_drives`) with mandatory
     `full_audit=True` on both inputs, zero-recompression block copy + SHA-256
     deduplication, deterministic conflict policies, and two-parent `super_root_sha256`
     provenance sealing.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .holo_v5 import HoloDriveV5
from .records_v5 import (
    BlockRef,
    HoloEdgeV5,
    HoloGeometryDescV5,
    HoloIntegrityError,
    HoloPageV5,
    HoloSlotDescV5,
    HoloTensorDescV5,
)
from .spec_v5 import (
    ALIGN_4K,
    ALIGN_64,
    BLOCK_CODEC_RAW,
    BLOCK_CODEC_ZLIB,
    HFS5_TAMPER_DETECTED,
    canonical_json_bytes,
    sha256_hex,
)


# ---------------------------------------------------------------------------
# 1. Sub-Tensor Paged / Tiled Storage (O(changed_tiles) Delta Checkpoints)
# ---------------------------------------------------------------------------

def put_paged_tensor(
    drv: HoloDriveV5,
    name: str,
    array: np.ndarray,
    tile_rows: int = 64,
    alignment: int = ALIGN_4K,
    compress: bool = False,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Store an ND tensor as axis-0 content-addressed tiles for O(changed_tiles) commits."""
    arr = np.ascontiguousarray(array)
    if arr.ndim < 1:
        raise ValueError(f"Paged tensor requires ndim >= 1, got shape={arr.shape}")
    if tile_rows <= 0:
        raise ValueError("tile_rows must be positive")
    n_rows = int(arr.shape[0])
    group = f"paged::{name}"
    tiles_meta: List[Dict[str, Any]] = []

    t_idx = 0
    for r0 in range(0, n_rows, tile_rows):
        r1 = min(n_rows, r0 + tile_rows)
        tile = np.ascontiguousarray(arr[r0:r1])
        tname = f"{group}::t{t_idx}"
        desc = drv.put_tensor(
            tname,
            tile,
            group=group,
            compress=compress,
            alignment=alignment,
            meta={"tile_idx": t_idx, "row_start": r0, "row_end": r1},
        )
        tiles_meta.append({
            "tile_idx": t_idx,
            "tensor_name": tname,
            "row_start": r0,
            "row_end": r1,
            "sha256": desc.block_ref.sha256,
            "nbytes": desc.nbytes,
        })
        t_idx += 1

    manifest = {
        "codec": "paged_tensor_v5",
        "name": str(name),
        "dtype": arr.dtype.str,
        "shape": [int(x) for x in arr.shape],
        "tile_rows": int(tile_rows),
        "alignment": int(alignment),
        "compress": bool(compress),
        "n_tiles": len(tiles_meta),
        "total_nbytes": int(arr.nbytes),
        "full_sha256": sha256_hex(arr.tobytes(order="C")),
        "tiles": tiles_meta,
        "extra_meta": dict(meta) if meta else {},
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(manifest), compress=True)
    return manifest


def get_paged_tensor_manifest(drv: HoloDriveV5, name: str) -> Dict[str, Any]:
    group = f"paged::{name}"
    raw = drv.get_slot(group, "codec_meta")
    if raw is None:
        raise KeyError(f"Paged tensor not found in HFS5: {name}")
    return json.loads(raw.decode("ascii"))


def get_paged_tensor_tile(
    drv: HoloDriveV5,
    name: str,
    tile_idx: int,
    verify: bool = True,
    zero_copy: bool = True,
) -> np.ndarray:
    """Return a single zero-copy mmap-backed tile view for a paged tensor."""
    tname = f"paged::{name}::t{int(tile_idx)}"
    return drv.get_tensor_numpy(tname, verify=verify, zero_copy=zero_copy)


def get_paged_tensor(drv: HoloDriveV5, name: str, verify: bool = True) -> np.ndarray:
    """Assemble a full paged tensor from its content-addressed tiles."""
    man = get_paged_tensor_manifest(drv, name)
    parts = [
        drv.get_tensor_numpy(t["tensor_name"], verify=verify, zero_copy=True)
        for t in man["tiles"]
    ]
    if not parts:
        return np.empty(tuple(man["shape"]), dtype=np.dtype(man["dtype"]))
    return np.concatenate(parts, axis=0)


def patch_paged_tensor_rows(
    drv: HoloDriveV5,
    name: str,
    row_start: int,
    new_rows: np.ndarray,
) -> Dict[str, Any]:
    """Patch a contiguous axis-0 row slice, staging ONLY overlapping changed tiles."""
    man = get_paged_tensor_manifest(drv, name)
    shape = tuple(int(x) for x in man["shape"])
    dt = np.dtype(man["dtype"])
    patch = np.ascontiguousarray(new_rows, dtype=dt)
    if patch.ndim != len(shape) or patch.shape[1:] != shape[1:]:
        raise ValueError(f"Patch shape {patch.shape} incompatible with paged tensor shape {shape}")
    r_lo = int(row_start)
    r_hi = r_lo + int(patch.shape[0])
    if r_lo < 0 or r_hi > shape[0]:
        raise IndexError(f"Row slice [{r_lo}:{r_hi}] out of bounds for n_rows={shape[0]}")

    group = f"paged::{name}"
    alignment = int(man["alignment"])
    compress = bool(man["compress"])
    touched_tiles: List[int] = []
    updated_tiles: List[Dict[str, Any]] = []

    for tm in man["tiles"]:
        t0, t1 = int(tm["row_start"]), int(tm["row_end"])
        ov_lo = max(r_lo, t0)
        ov_hi = min(r_hi, t1)
        if ov_lo >= ov_hi:
            updated_tiles.append(tm)
            continue
        cur = drv.get_tensor_numpy(tm["tensor_name"], verify=True, zero_copy=False).copy()
        cur[ov_lo - t0 : ov_hi - t0] = patch[ov_lo - r_lo : ov_hi - r_lo]
        desc = drv.put_tensor(
            tm["tensor_name"],
            cur,
            group=group,
            compress=compress,
            alignment=alignment,
            meta={"tile_idx": int(tm["tile_idx"]), "row_start": t0, "row_end": t1},
        )
        new_tm = dict(tm)
        new_tm["sha256"] = desc.block_ref.sha256
        new_tm["nbytes"] = desc.nbytes
        updated_tiles.append(new_tm)
        touched_tiles.append(int(tm["tile_idx"]))

    man["tiles"] = updated_tiles
    # Recompute exact full SHA-256 streaming tile-by-tile (bounded RAM)
    import hashlib
    h = hashlib.sha256()
    for tm in updated_tiles:
        tile_arr = drv.get_tensor_numpy(tm["tensor_name"], verify=False, zero_copy=True)
        h.update(tile_arr.tobytes(order="C"))
    man["full_sha256"] = h.hexdigest()
    drv.put_slot(group, "codec_meta", canonical_json_bytes(man), compress=True)
    return {
        "name": name,
        "touched_tiles": touched_tiles,
        "unchanged_tiles": len(updated_tiles) - len(touched_tiles),
        "total_tiles": len(updated_tiles),
        "full_sha256": man["full_sha256"],
    }


# ---------------------------------------------------------------------------
# 2. Structural Weight & Manifold Diff Across Generations or Drives
# ---------------------------------------------------------------------------

def _numeric_drift_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    if a.shape != b.shape:
        return {"shape_changed": True, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    if np.array_equal(a, b):
        return {
            "exact_equal": True,
            "l_inf_delta": 0.0,
            "l2_rel_delta": 0.0,
            "cosine_sim": 1.0,
        }
    af = a.astype(np.float64, copy=False).ravel()
    bf = b.astype(np.float64, copy=False).ravel()
    diff = bf - af
    l_inf = float(np.max(np.abs(diff))) if diff.size else 0.0
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    nd = float(np.linalg.norm(diff))
    cos = float(np.dot(af, bf) / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0
    return {
        "exact_equal": False,
        "l_inf_delta": round(l_inf, 8),
        "l2_rel_delta": round(nd / max(na, 1e-12), 8),
        "cosine_sim": round(cos, 8),
    }


def diff_weights(
    path_a: Path,
    gen_a: Optional[int] = None,
    gen_b: Optional[int] = None,
    path_b: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute structural weight, paged-tensor, and geometry diff across generations or drives."""
    pa = Path(path_a)
    pb = pa if path_b is None else Path(path_b)
    drv_a, info_a = HoloDriveV5.mount(pa, generation=gen_a, full_audit=False)
    drv_b, info_b = HoloDriveV5.mount(pb, generation=gen_b, full_audit=False)
    try:
        # 1. Paged tensors (dedup-aware tile comparison)
        paged_a = {
            mid[len("paged::"):]: json.loads(drv_a.get_slot(mid, "codec_meta").decode("ascii"))
            for (mid, kind) in drv_a.slots
            if kind == "codec_meta" and mid.startswith("paged::")
        }
        paged_b = {
            mid[len("paged::"):]: json.loads(drv_b.get_slot(mid, "codec_meta").decode("ascii"))
            for (mid, kind) in drv_b.slots
            if kind == "codec_meta" and mid.startswith("paged::")
        }
        paged_diffs: Dict[str, Any] = {}
        for pname in sorted(set(paged_a) | set(paged_b)):
            if pname not in paged_a:
                paged_diffs[pname] = {"status": "added", "shape": paged_b[pname]["shape"]}
            elif pname not in paged_b:
                paged_diffs[pname] = {"status": "removed", "shape": paged_a[pname]["shape"]}
            else:
                ma, mb = paged_a[pname], paged_b[pname]
                if ma["full_sha256"] == mb["full_sha256"]:
                    paged_diffs[pname] = {
                        "status": "unchanged",
                        "changed_tiles": 0,
                        "total_tiles": ma["n_tiles"],
                        "cosine_sim": 1.0,
                    }
                else:
                    shas_a = {t["tile_idx"]: t["sha256"] for t in ma["tiles"]}
                    shas_b = {t["tile_idx"]: t["sha256"] for t in mb["tiles"]}
                    changed_tiles = [
                        idx for idx in sorted(set(shas_a) | set(shas_b))
                        if shas_a.get(idx) != shas_b.get(idx)
                    ]
                    arr_a = get_paged_tensor(drv_a, pname, verify=True)
                    arr_b = get_paged_tensor(drv_b, pname, verify=True)
                    stats = _numeric_drift_stats(arr_a, arr_b)
                    paged_diffs[pname] = {
                        "status": "modified",
                        "changed_tiles": len(changed_tiles),
                        "changed_tile_indices": changed_tiles,
                        "total_tiles": mb["n_tiles"],
                        "tile_reuse_pct": round(100.0 * (1.0 - len(changed_tiles) / max(1, mb["n_tiles"])), 2),
                        **stats,
                    }

        # 2. Direct non-paged, non-system tensors
        def _is_direct_tensor(tname: str) -> bool:
            return not (tname.startswith("paged::") or tname.startswith("__sys_index::"))

        ta_names = {k for k in drv_a.tensors if _is_direct_tensor(k)}
        tb_names = {k for k in drv_b.tensors if _is_direct_tensor(k)}
        tensor_diffs: Dict[str, Any] = {}
        for tname in sorted(ta_names | tb_names):
            if tname not in ta_names:
                tensor_diffs[tname] = {"status": "added", "shape": list(drv_b.tensors[tname].shape)}
            elif tname not in tb_names:
                tensor_diffs[tname] = {"status": "removed", "shape": list(drv_a.tensors[tname].shape)}
            else:
                da, db = drv_a.tensors[tname], drv_b.tensors[tname]
                if da.block_ref.sha256 == db.block_ref.sha256 and da.shape == db.shape and da.dtype == db.dtype:
                    tensor_diffs[tname] = {"status": "unchanged", "cosine_sim": 1.0}
                else:
                    aa = drv_a.get_tensor_numpy(tname, verify=True, zero_copy=True)
                    ab = drv_b.get_tensor_numpy(tname, verify=True, zero_copy=True)
                    tensor_diffs[tname] = {"status": "modified", **_numeric_drift_stats(aa, ab)}

        # 3. Geometries & Pages summary diff
        ga = {k: v.block_ref.sha256 for k, v in drv_a.geometries.items()}
        gb = {k: v.block_ref.sha256 for k, v in drv_b.geometries.items()}
        geo_diff = {
            "added": sorted(set(gb) - set(ga)),
            "removed": sorted(set(ga) - set(gb)),
            "modified": sorted(k for k in (set(ga) & set(gb)) if ga[k] != gb[k]),
            "unchanged_count": sum(1 for k in (set(ga) & set(gb)) if ga[k] == gb[k]),
        }

        return {
            "source_a": {"path": str(pa), "generation": info_a["generation"], "super_root_sha256": info_a["super_root_sha256"]},
            "source_b": {"path": str(pb), "generation": info_b["generation"], "super_root_sha256": info_b["super_root_sha256"]},
            "paged_tensors": paged_diffs,
            "direct_tensors": tensor_diffs,
            "geometries": geo_diff,
            "episodes_count": {"a": info_a["n_episodes"], "b": info_b["n_episodes"]},
        }
    finally:
        drv_a.close()
        drv_b.close()


# ---------------------------------------------------------------------------
# 3. Cryptographic Multi-Agent DAG Merge (Zero-Recompression Block Copy)
# ---------------------------------------------------------------------------

def merge_drives(
    drive_a_path: Path,
    drive_b_path: Path,
    out_path: Path,
    conflict_policy: str = "prefer_b",
    branch: str = "merged",
    note: str = "cryptographic two-parent HFS5 merge",
    master_nonce: Optional[bytes] = None,
    tenant_id: Optional[int] = None,
    compress_codec: Optional[int] = None,
) -> Dict[str, Any]:
    """Cryptographically merge two HFS5 drives with mandatory full_audit and SHA-256 dedup.

    conflict_policy:
      - 'fail': raise ValueError if any geometry/tensor/slot key collides with differing SHA-256
      - 'prefer_a': drive A wins on colliding keys
      - 'prefer_b': drive B wins on colliding keys
      - 'namespace': prefix drive B colliding keys with 'b::' so zero data is overwritten
    """
    if conflict_policy not in ("fail", "prefer_a", "prefer_b", "namespace"):
        raise ValueError(f"Unsupported conflict_policy: {conflict_policy}")

    t0 = time.perf_counter()
    pa, pb, pout = Path(drive_a_path), Path(drive_b_path), Path(out_path)

    # Mandatory fail-closed full_audit on BOTH inputs before reading any payload!
    da, info_a = HoloDriveV5.mount(pa, full_audit=True)
    try:
        db, info_b = HoloDriveV5.mount(pb, full_audit=True)
    except Exception:
        da.close()
        raise

    tmp_out = pout.with_suffix(pout.suffix + ".merge.tmp")
    if tmp_out.exists():
        tmp_out.unlink()

    merged: Optional[HoloDriveV5] = None
    try:
        use_tid = da.tenant_id if tenant_id is None else int(tenant_id)
        use_codec = da.compress_codec if compress_codec is None else int(compress_codec)
        merged = HoloDriveV5.create(
            tmp_out,
            tenant_id=use_tid,
            master_nonce=master_nonce,
            branch=branch,
            note="merge init",
            compress_codec=use_codec,
        )
        dedup_hits = 0
        copied_blocks = 0
        conflicts: List[Dict[str, str]] = []

        def _stage_from(src: HoloDriveV5, ref: BlockRef) -> BlockRef:
            nonlocal dedup_hits, copied_blocks
            assert src._mm is not None
            if ref.sha256 in merged._block_cache:
                ex = merged._block_cache[ref.sha256]
                if ex.btype == ref.btype and ex.alignment >= ref.alignment:
                    dedup_hits += 1
                    return ex
            if ref.sha256 in merged._staged_blocks:
                dedup_hits += 1
            else:
                stored = bytes(src._mm[ref.payload_off : ref.payload_off + ref.stored_len])
                merged._staged_blocks[ref.sha256] = (
                    ref.btype,
                    ref.codec,
                    ref.alignment,
                    ref.raw_len,
                    stored,
                    bytes.fromhex(ref.sha256),
                )
                copied_blocks += 1
            return BlockRef(
                btype=ref.btype,
                codec=ref.codec,
                alignment=ref.alignment,
                block_off=-1,
                payload_off=-1,
                raw_len=ref.raw_len,
                stored_len=ref.stored_len,
                sha256=ref.sha256,
            )

        # 1. Pages & Edges (append both, re-indexing page_ids cleanly while deduplicating identical blocks)
        page_seen: Dict[Tuple[str, str], int] = {}
        map_a: Dict[int, int] = {}
        map_b: Dict[int, int] = {}

        def _ingest_pages(src: HoloDriveV5, pid_map: Dict[int, int]) -> None:
            for p in src.pages:
                sig = (p.rel_path, p.text_ref.sha256)
                if sig in page_seen:
                    pid_map[p.page_id] = page_seen[sig]
                    continue
                new_pid = len(merged.pages)
                merged.pages.append(
                    HoloPageV5(
                        page_id=new_pid,
                        tenant_id=use_tid,
                        rel_path=p.rel_path,
                        line_start=p.line_start,
                        line_end=p.line_end,
                        page_epoch=p.page_epoch,
                        valid_epoch=p.valid_epoch,
                        credit_re=p.credit_re,
                        credit_im=p.credit_im,
                        credit_score=p.credit_score,
                        phase_dim=p.phase_dim,
                        phase_dtype=p.phase_dtype,
                        text_ref=_stage_from(src, p.text_ref),
                        phase_ref=_stage_from(src, p.phase_ref),
                    )
                )
                page_seen[sig] = new_pid
                pid_map[p.page_id] = new_pid

        _ingest_pages(da, map_a)
        _ingest_pages(db, map_b)
        merged._index_dirty = True

        edge_seen = set()
        for src, pmap in ((da, map_a), (db, map_b)):
            for e in src.edges:
                new_pid = pmap.get(e.page_id, 0)
                esig = (e.subj, e.rel, e.obj, new_pid, e.bound_ref.sha256)
                if esig in edge_seen:
                    continue
                edge_seen.add(esig)
                merged.edges.append(
                    HoloEdgeV5(
                        page_id=new_pid,
                        epoch=e.epoch,
                        subj=e.subj,
                        rel=e.rel,
                        obj=e.obj,
                        phase_dim=e.phase_dim,
                        bound_ref=_stage_from(src, e.bound_ref),
                    )
                )

        # 2. Geometries (conflict-aware)
        for gid, gd in sorted(da.geometries.items()):
            merged.geometries[gid] = HoloGeometryDescV5(
                geo_id=gd.geo_id,
                schema_family=gd.schema_family,
                schema_version=gd.schema_version,
                carrier_type=gd.carrier_type,
                restored=gd.restored,
                object_digest=gd.object_digest,
                block_ref=_stage_from(da, gd.block_ref),
            )
        for gid, gd in sorted(db.geometries.items()):
            target_gid = gid
            if gid in merged.geometries and merged.geometries[gid].block_ref.sha256 != gd.block_ref.sha256:
                conflicts.append({"section": "geometry", "key": gid, "policy": conflict_policy})
                if conflict_policy == "fail":
                    raise ValueError(f"Merge conflict on geometry '{gid}'")
                if conflict_policy == "prefer_a":
                    continue
                if conflict_policy == "namespace":
                    target_gid = f"b::{gid}"
            merged.geometries[target_gid] = HoloGeometryDescV5(
                geo_id=target_gid,
                schema_family=gd.schema_family,
                schema_version=gd.schema_version,
                carrier_type=gd.carrier_type,
                restored=gd.restored,
                object_digest=gd.object_digest,
                block_ref=_stage_from(db, gd.block_ref),
            )

        # 3. Tensors (conflict-aware)
        for tname, td in sorted(da.tensors.items()):
            merged.tensors[tname] = HoloTensorDescV5(
                name=td.name,
                group=td.group,
                dtype=td.dtype,
                shape=td.shape,
                nbytes=td.nbytes,
                block_ref=_stage_from(da, td.block_ref),
                meta=dict(td.meta),
            )
        for tname, td in sorted(db.tensors.items()):
            target_tname = tname
            if tname in merged.tensors and merged.tensors[tname].block_ref.sha256 != td.block_ref.sha256:
                conflicts.append({"section": "tensor", "key": tname, "policy": conflict_policy})
                if conflict_policy == "fail":
                    raise ValueError(f"Merge conflict on tensor '{tname}'")
                if conflict_policy == "prefer_a":
                    continue
                if conflict_policy == "namespace":
                    target_tname = f"b::{tname}"
            merged.tensors[target_tname] = HoloTensorDescV5(
                name=target_tname,
                group=td.group,
                dtype=td.dtype,
                shape=td.shape,
                nbytes=td.nbytes,
                block_ref=_stage_from(db, td.block_ref),
                meta=dict(td.meta),
            )

        # 4. Slots (conflict-aware)
        for skey, sd in sorted(da.slots.items()):
            merged.slots[skey] = HoloSlotDescV5(
                model_id=sd.model_id,
                kind=sd.kind,
                block_ref=_stage_from(da, sd.block_ref),
            )
        for skey, sd in sorted(db.slots.items()):
            target_skey = skey
            if skey in merged.slots and merged.slots[skey].block_ref.sha256 != sd.block_ref.sha256:
                conflicts.append({"section": "slot", "key": f"{skey[0]}:{skey[1]}", "policy": conflict_policy})
                if conflict_policy == "fail":
                    raise ValueError(f"Merge conflict on slot '{skey}'")
                if conflict_policy == "prefer_a":
                    continue
                if conflict_policy == "namespace":
                    target_skey = (f"b::{skey[0]}", skey[1])
            merged.slots[target_skey] = HoloSlotDescV5(
                model_id=target_skey[0],
                kind=target_skey[1],
                block_ref=_stage_from(db, sd.block_ref),
            )

        # 5. Verified Episodes (union + deduplicate) + Cryptographic Merge Provenance Record
        ep_seen = set()
        for ep in da.get_episodes() + db.get_episodes():
            ep_key = canonical_json_bytes(ep)
            if ep_key not in ep_seen:
                ep_seen.add(ep_key)
                merged.episodes.append(ep)
        merged._episodes_loaded = True

        merge_parents = [
            {
                "role": "parent_a",
                "source_path": str(pa),
                "branch": info_a["branch"],
                "generation": info_a["generation"],
                "commit_id": info_a["commit_id"],
                "super_root_sha256": info_a["super_root_sha256"],
            },
            {
                "role": "parent_b",
                "source_path": str(pb),
                "branch": info_b["branch"],
                "generation": info_b["generation"],
                "commit_id": info_b["commit_id"],
                "super_root_sha256": info_b["super_root_sha256"],
            },
        ]
        merge_meta = {
            "event": "hfs5_cryptographic_merge",
            "verified": True,
            "conflict_policy": conflict_policy,
            "conflicts": conflicts,
            "copied_blocks": copied_blocks,
            "dedup_hits": dedup_hits,
            "parents": merge_parents,
        }
        merged.put_slot("__hfs5_merge__", "lineage_json", canonical_json_bytes(merge_meta), compress=True)
        merged.append_verified_episode(merge_meta)

        cinfo = merged.commit(note=note, branch=branch)
        merged.close()

        # Mandatory fail-closed full_audit on merged output before atomic replace!
        ver_drv, ver_info = HoloDriveV5.mount(tmp_out, master_nonce=merged.master_nonce, full_audit=True)
        ver_drv.close()
        os.replace(tmp_out, pout)

        return {
            "ok": True,
            "out_path": str(pout),
            "bytes": pout.stat().st_size,
            "generation": cinfo["generation"],
            "super_root_sha256": cinfo["super_root_sha256"],
            "parents": merge_parents,
            "copied_blocks": copied_blocks,
            "dedup_hits": dedup_hits,
            "conflicts": conflicts,
            "n_pages": ver_info["n_pages"],
            "n_geometries": ver_info["n_geometries"],
            "n_tensors": ver_info["n_tensors"],
            "n_slots": ver_info["n_slots"],
            "merge_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception:
        if merged is not None:
            merged.close()
        if tmp_out.exists():
            tmp_out.unlink()
        raise
    finally:
        da.close()
        db.close()
