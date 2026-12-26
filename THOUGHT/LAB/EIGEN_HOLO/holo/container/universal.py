"""universal.py - Cross-format .holo detector, inspector, verifier, and HFS5 migrator.

Unifies inspection, verification, and lossless ingestion across ALL four Lab .holo species:
  1. `hfs5`               - Unified .holo v5 (HFS5) binary container (full-tree Merkle + zero-copy tensors + DAG)
  2. `hfs4`               - CatOS v4 binary cognitive drive (HFS4, read-only parser + lossless migrator to HFS5)
  3. `catcas_geometry_v14`- CAT_CAS_HOLO_GEOMETRY JSON (Compass, Primon, LPN/PRG5; 860+ Lab files)
  4. `eigen_holo_npz` / `eigen_holo_archive` - EIGEN_HOLO weight/phase cassettes (NPZ / ZIP / PT / legacy)
  5. `catcas_phase_prog`  - Legacy CATCAS_PHASE_PRO binary phase programs
  6. `catcas_audio_holo`  - Legacy audio collapse_bound JSON programs
"""
from __future__ import annotations

import collections
import hashlib
import json
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .codecs_v5 import put_image_fourier, put_image_pca
from .holo_v5 import HoloDriveV5, HoloIntegrityError
from .proof_v5 import PROOF_SLOT_GROUP, validate_proof_bundle_dict
from .spec_v5 import ALIGN_4K, HFS5_MAGIC, HFS5_TAMPER_DETECTED, sha256_bytes, sha256_hex

# HFS4 binary constants (read-only mirror of catos/v4/include/catos_holo_v4.h)
_HFS4_MAGIC = b"HFS4"
_HFS4_TORUS_DIM = 128
_HFS4_BRIDGE_TAG = b"CATOS_HFS4_TOR1\x00"
_HFS4_HDR_FMT = "<10I7Q32s16s"
_HFS4_HDR_SIZE = struct.calcsize(_HFS4_HDR_FMT)
_HFS4_PAGE_FMT = "<4IQ3I3f32s128h128s"
_HFS4_PAGE_SIZE = struct.calcsize(_HFS4_PAGE_FMT)
_HFS4_EDGE_FMT = "<2I128h48s32s48s"
_HFS4_EDGE_SIZE = struct.calcsize(_HFS4_EDGE_FMT)
_HFS4_SLOT_HDR_FMT = "<32s32sQ32s"
_HFS4_SLOT_HDR_SIZE = struct.calcsize(_HFS4_SLOT_HDR_FMT)


def _unpad_utf8(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")


def _hfs4_merkle_root_py(leaves: Sequence[bytes]) -> bytes:
    """Pure-Python SHA-256 binary Merkle matching plugin_holo_torus_v4.c."""
    if not leaves:
        return hashlib.sha256(b"").digest()
    lvl = list(leaves)
    while len(lvl) > 1:
        nxt = []
        n = len(lvl)
        for i in range(0, n, 2):
            left = lvl[i]
            right = lvl[i + 1] if (i + 1) < n else left
            nxt.append(hashlib.sha256(left + right).digest())
        lvl = nxt
    return lvl[0]


# ---------------------------------------------------------------------------
# Format Detection
# ---------------------------------------------------------------------------

def detect_holo_format(path: Path) -> str:
    """Identify which .holo species a file belongs to from its header bytes."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Not a file: {p}")
    with p.open("rb") as fp:
        head = fp.read(256)
    if len(head) >= 8 and head[:8] == HFS5_MAGIC:
        return "hfs5"
    if len(head) >= 4 and head[:4] == _HFS4_MAGIC:
        return "hfs4"
    if head.startswith(b"CATCAS_PHASE_PRO"):
        return "catcas_phase_prog"
    if head.startswith(b"PK\x03\x04"):
        # NPZ or Torch ZIP archive: classify specific EIGEN_HOLO sub-formats cleanly!
        try:
            with zipfile.ZipFile(p, "r") as zf:
                names = set(zf.namelist())
            if any(n.endswith(".npy") for n in names):
                if {"coefficients.npy", "basis.npy", "mean.npy", "patch_size.npy", "image_shape.npy"} <= names:
                    return "eigen_holo_image_pca"
                if {"meta.npy", "mode_y.npy", "mode_x.npy", "coeffs.npy", "energy.npy"} <= names:
                    return "eigen_holo_image_fourier"
                if any("grating" in n or "phase" in n for n in names):
                    return "eigen_holo_phase_grating"
                return "eigen_holo_npz"
            return "eigen_holo_zip_archive"
        except zipfile.BadZipFile:
            return "unknown_binary"
    stripped = head.lstrip()
    if stripped.startswith(b"{"):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return "malformed_json"
        if isinstance(obj, dict):
            if obj.get("schema_family") == "CAT_CAS_HOLO_GEOMETRY" or (
                "carrier" in obj and "geometry" in obj
            ):
                return "catcas_geometry_v14"
            if "collapse_bound" in obj or "collapse_boundary" in obj:
                return "catcas_audio_holo"
            return "generic_json_holo"
    return "unknown_binary"


# ---------------------------------------------------------------------------
# Read-Only HFS4 Binary Parser (Zero CatOS Runtime Dependency)
# ---------------------------------------------------------------------------

def _parse_hfs4_bytes(raw: bytes, verify_all: bool = True) -> Dict[str, Any]:
    if len(raw) < _HFS4_HDR_SIZE:
        raise HoloIntegrityError("HFS4 file truncated")
    u = struct.unpack(_HFS4_HDR_FMT, raw[:_HFS4_HDR_SIZE])
    magic_u, ver, tid, epoch, n_pages, tdim, n_edges, n_ep, n_slots, _flags = u[:10]
    p_meta_off, p_data_off, e_off, ep_off, ep_bytes, sl_off, tot_b = u[10:17]
    m_root, btag = u[17], u[18]
    if (
        magic_u != int.from_bytes(_HFS4_MAGIC, "little")
        or ver != 4
        or tdim != _HFS4_TORUS_DIM
        or tot_b != len(raw)
        or btag != _HFS4_BRIDGE_TAG
    ):
        raise HoloIntegrityError("HFS4 header tamper/mismatch")

    pages = []
    leaves = []
    cur = p_meta_off
    for _ in range(n_pages):
        pu = struct.unpack(_HFS4_PAGE_FMT, raw[cur : cur + _HFS4_PAGE_SIZE])
        cur += _HFS4_PAGE_SIZE
        text_off, text_bytes = int(pu[4]), int(pu[5])
        sha = bytes(pu[11])
        text_raw = raw[p_data_off + text_off : p_data_off + text_off + text_bytes]
        if verify_all and sha256_bytes(text_raw) != sha:
            raise HoloIntegrityError(f"HFS4 page {pu[0]} SHA-256 tamper")
        pages.append({
            "page_id": int(pu[0]),
            "page_epoch": int(pu[1]),
            "valid_epoch": int(pu[2]),
            "tenant_id": int(pu[3]),
            "line_start": int(pu[6]),
            "line_end": int(pu[7]),
            "credit_re": float(pu[8]),
            "credit_im": float(pu[9]),
            "credit_score": float(pu[10]),
            "page_sha256": sha.hex(),
            "phase_q15": np.array(pu[12 : 12 + _HFS4_TORUS_DIM], dtype=np.int16),
            "rel_path": _unpad_utf8(pu[12 + _HFS4_TORUS_DIM]),
            "text": text_raw.decode("utf-8", errors="ignore"),
        })
        leaves.append(sha)

    merkle_ok = (_hfs4_merkle_root_py(leaves) == m_root)
    if verify_all and not merkle_ok:
        raise HoloIntegrityError("HFS4 Merkle root tamper")

    edges = []
    ecur = e_off
    for _ in range(n_edges):
        eu = struct.unpack(_HFS4_EDGE_FMT, raw[ecur : ecur + _HFS4_EDGE_SIZE])
        ecur += _HFS4_EDGE_SIZE
        edges.append({
            "page_id": int(eu[0]),
            "epoch": int(eu[1]),
            "bound_q15": np.array(eu[2 : 2 + _HFS4_TORUS_DIM], dtype=np.int16),
            "subj": _unpad_utf8(eu[2 + _HFS4_TORUS_DIM]),
            "rel": _unpad_utf8(eu[3 + _HFS4_TORUS_DIM]),
            "obj": _unpad_utf8(eu[4 + _HFS4_TORUS_DIM]),
        })

    episodes = []
    if ep_bytes > 0:
        ep_txt = raw[ep_off : ep_off + ep_bytes].decode("utf-8", errors="ignore")
        for ln in ep_txt.splitlines():
            if ln.strip():
                episodes.append(json.loads(ln))

    slots: Dict[Tuple[str, str], bytes] = {}
    scur = sl_off
    for _ in range(n_slots):
        mid_b, knd_b, sb, s_sha = struct.unpack(_HFS4_SLOT_HDR_FMT, raw[scur : scur + _HFS4_SLOT_HDR_SIZE])
        scur += _HFS4_SLOT_HDR_SIZE
        blob = raw[scur : scur + sb]
        scur += sb
        if verify_all and sha256_bytes(blob) != s_sha:
            raise HoloIntegrityError("HFS4 model slot SHA-256 tamper")
        slots[(_unpad_utf8(mid_b), _unpad_utf8(knd_b))] = blob

    return {
        "tenant_id": int(tid),
        "drive_epoch": int(epoch),
        "merkle_root": m_root.hex(),
        "merkle_ok": merkle_ok,
        "pages": pages,
        "edges": edges,
        "episodes": episodes,
        "slots": slots,
    }


# ---------------------------------------------------------------------------
# Universal Inspector & Verifier
# ---------------------------------------------------------------------------

def inspect_holo(path: Path, full_audit: bool = False) -> Dict[str, Any]:
    """Return a unified diagnostic summary for ANY .holo file in the repository."""
    p = Path(path)
    fmt = detect_holo_format(p)
    size = p.stat().st_size
    warnings: List[str] = []

    if fmt == "hfs5":
        drv, info = HoloDriveV5.mount(p, full_audit=full_audit)
        try:
            return {
                "path": str(p),
                "format": "hfs5",
                "bytes": size,
                "integrity": "verified_full_tree" if full_audit else "verified_commit_tree",
                "warnings": warnings,
                "summary": info,
                "generations": drv.list_generations(),
            }
        finally:
            drv.close()

    if fmt == "hfs4":
        parsed = _parse_hfs4_bytes(p.read_bytes(), verify_all=full_audit)
        warnings.append(
            "HFS4 Merkle root covers page text leaves only; edges, episodes, page credits, "
            "and slot manifest are unsealed (migrate to HFS5 for full-tree sealing)."
        )
        return {
            "path": str(p),
            "format": "hfs4",
            "bytes": size,
            "integrity": "pages_and_slots_verified" if full_audit else "header_parsed",
            "warnings": warnings,
            "summary": {
                "tenant_id": parsed["tenant_id"],
                "drive_epoch": parsed["drive_epoch"],
                "merkle_root": parsed["merkle_root"],
                "n_pages": len(parsed["pages"]),
                "n_edges": len(parsed["edges"]),
                "n_episodes": len(parsed["episodes"]),
                "n_slots": len(parsed["slots"]),
                "slot_keys": [f"{m}:{k}" for (m, k) in sorted(parsed["slots"].keys())],
            },
        }

    if fmt == "catcas_geometry_v14":
        obj = json.loads(p.read_text(encoding="utf-8"))
        carrier = obj.get("carrier", {})
        rest = obj.get("restoration", {})
        evol = obj.get("evolution", {})
        if not isinstance(obj.get("object_digest"), str):
            warnings.append("No top-level object_digest field present.")
        return {
            "path": str(p),
            "format": "catcas_geometry_v14",
            "bytes": size,
            "integrity": "json_schema_parsed",
            "warnings": warnings,
            "summary": {
                "schema_family": obj.get("schema_family", "CAT_CAS_HOLO_GEOMETRY"),
                "schema_version": obj.get("schema_version", "1.4.0"),
                "claim_level": obj.get("claim_level"),
                "carrier_type": carrier.get("carrier_type") if isinstance(carrier, dict) else None,
                "operator_id": evol.get("operator_id") if isinstance(evol, dict) else None,
                "path_steps": len(evol.get("path_history", [])) if isinstance(evol, dict) else 0,
                "restored": rest.get("restored") if isinstance(rest, dict) else None,
                "object_digest": obj.get("object_digest"),
            },
        }

    if fmt in ("eigen_holo_npz", "eigen_holo_image_pca", "eigen_holo_image_fourier", "eigen_holo_phase_grating"):
        with zipfile.ZipFile(p, "r") as zf:
            names = sorted(zf.namelist())
        extra: Dict[str, Any] = {"n_entries": len(names), "sample_entries": names[:12]}
        if fmt == "eigen_holo_image_pca":
            with np.load(p, allow_pickle=False) as data:
                extra["image_shape"] = [int(x) for x in data["image_shape"].tolist()]
                extra["patch_size"] = int(data["patch_size"])
                extra["k"] = int(data["basis"].shape[0])
        elif fmt == "eigen_holo_image_fourier":
            with np.load(p, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"].item()))
                extra["magic"] = meta.get("magic")
                extra["source_shape"] = meta.get("source_shape")
                extra["k"] = meta.get("k")
        return {
            "path": str(p),
            "format": fmt,
            "bytes": size,
            "integrity": "npz_archive_parsed",
            "warnings": warnings,
            "summary": extra,
        }

    return {
        "path": str(p),
        "format": fmt,
        "bytes": size,
        "integrity": "header_identified_only",
        "warnings": warnings,
        "summary": {"file_sha256": sha256_hex(p.read_bytes())},
    }


def verify_holo(path: Path) -> Dict[str, Any]:
    """Fail-closed integrity verification across supported .holo formats."""
    p = Path(path)
    fmt = detect_holo_format(p)
    if fmt == "hfs5":
        drv, _ = HoloDriveV5.mount(p, full_audit=True)
        try:
            res = drv.full_audit()
            pb_raw = drv.get_slot(PROOF_SLOT_GROUP, "bundle_json")
            if pb_raw is not None:
                pb = json.loads(pb_raw.decode("ascii"))
                res["proof_bundle"] = validate_proof_bundle_dict(pb, require_lean_verified=True)
                res["lean_verified"] = True
            res["format"] = "hfs5"
            res["path"] = str(p)
            return res
        finally:
            drv.close()
    if fmt == "hfs4":
        parsed = _parse_hfs4_bytes(p.read_bytes(), verify_all=True)
        return {
            "ok": True,
            "format": "hfs4",
            "path": str(p),
            "n_pages": len(parsed["pages"]),
            "n_slots": len(parsed["slots"]),
            "merkle_root": parsed["merkle_root"],
            "caveat": "HFS4 Merkle covers page text leaves only; edges/episodes/slot-manifest unsealed.",
        }
    if fmt == "catcas_geometry_v14":
        obj = json.loads(p.read_text(encoding="utf-8"))
        has_geo = isinstance(obj.get("geometry"), dict)
        has_car = isinstance(obj.get("carrier"), dict)
        if not (has_geo and has_car):
            raise HoloIntegrityError(f"v1.4.0 .holo missing geometry/carrier: {p}", rc=HFS5_TAMPER_DETECTED)
        return {
            "ok": True,
            "format": "catcas_geometry_v14",
            "path": str(p),
            "schema_version": obj.get("schema_version", "1.4.0"),
            "object_digest": obj.get("object_digest"),
        }
    return {"ok": False, "format": fmt, "path": str(p), "reason": "No cryptographic verifier for legacy format"}


def scan_holo_directory(root_dir: Path, limit: Optional[int] = None) -> Dict[str, Any]:
    """Audit all .holo files under a directory tree and group by detected species."""
    root = Path(root_dir)
    files = sorted(root.rglob("*.holo"))
    if limit is not None:
        files = files[:limit]
    counts: collections.Counter[str] = collections.Counter()
    total_bytes = 0
    samples: Dict[str, str] = {}
    errors: List[Dict[str, str]] = []
    for f in files:
        try:
            fmt = detect_holo_format(f)
            counts[fmt] += 1
            total_bytes += f.stat().st_size
            if fmt not in samples:
                samples[fmt] = str(f.relative_to(root))
        except Exception as exc:
            errors.append({"path": str(f), "error": str(exc)})
    return {
        "root": str(root),
        "total_files": len(files),
        "total_bytes": total_bytes,
        "by_format": dict(counts.most_common()),
        "samples": samples,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Lossless Bridges / Migrators Into Unified HFS5
# ---------------------------------------------------------------------------

def import_v14_into_v5(
    v5_drive: HoloDriveV5,
    paths_or_dir: Path | Sequence[Path],
    add_searchable_pages: bool = True,
    note: str = "import CAT_CAS_HOLO_GEOMETRY v1.4.0",
) -> Dict[str, Any]:
    """Ingest one or more Compass/Primon/LPN v1.4.0 JSON .holo files natively into HFS5."""
    base_dir: Optional[Path] = None
    if isinstance(paths_or_dir, (str, Path)):
        p = Path(paths_or_dir)
        if p.is_dir():
            base_dir = p.resolve()
            files = sorted(p.rglob("*.holo"))
        else:
            files = [p]
    else:
        files = [Path(x) for x in paths_or_dir]

    def _cap_snippet(val: Any, limit: int = 512) -> str:
        s = str(val)
        return s if len(s) <= limit else (s[:limit] + "...[truncated]")

    imported = 0
    skipped = 0
    for f in files:
        if detect_holo_format(f) != "catcas_geometry_v14":
            skipped += 1
            continue
        raw_bytes = f.read_bytes()
        obj = json.loads(raw_bytes.decode("utf-8"))
        if base_dir is not None:
            geo_id = f.resolve().relative_to(base_dir).as_posix()
            if geo_id.endswith(".holo"):
                geo_id = geo_id[:-5]
        else:
            geo_id = f.stem
            if geo_id in v5_drive.geometries:
                geo_id = f"{f.parent.name}/{f.stem}"
        if geo_id in v5_drive.geometries:
            base_gid = geo_id
            suffix = 2
            while f"{base_gid}#{suffix}" in v5_drive.geometries:
                suffix += 1
            geo_id = f"{base_gid}#{suffix}"

        desc = v5_drive.add_geometry(geo_id, obj, raw_bytes=raw_bytes)
        if add_searchable_pages:
            evol = obj.get("evolution", {})
            geom = obj.get("geometry", {})
            summary_txt = (
                f"[HOLO_GEOMETRY: {geo_id}]\n"
                f"schema={desc.schema_family} v{desc.schema_version} carrier={desc.carrier_type} "
                f"restored={desc.restored} operator={_cap_snippet(evol.get('operator_id') if isinstance(evol, dict) else None, 128)}\n"
                f"basis={_cap_snippet(geom.get('geometry_basis') if isinstance(geom, dict) else None)} "
                f"relation_graph={_cap_snippet(geom.get('relation_graph') if isinstance(geom, dict) else None)}\n"
                f"constraints={_cap_snippet(geom.get('constraint_set') if isinstance(geom, dict) else None)}\n"
            )
            v5_drive.add_page(rel_path=f"geometries/{geo_id}.holo", text=summary_txt, line_start=1, line_end=4)
        imported += 1

    cinfo = v5_drive.commit(note=note)
    return {
        "imported": imported,
        "skipped": skipped,
        "generation": cinfo["generation"],
        "super_root_sha256": cinfo["super_root_sha256"],
        "total_bytes": cinfo["total_bytes"],
    }


def import_hfs4_into_v5(
    hfs4_path: Path,
    v5_path: Path,
    master_nonce: Optional[bytes] = None,
    unpack_f32_weight_slots: bool = True,
) -> Tuple[HoloDriveV5, Dict[str, Any]]:
    """Losslessly upgrade a CatOS HFS4 binary .holo drive into a full-tree-Merkle HFS5 container."""
    parsed = _parse_hfs4_bytes(Path(hfs4_path).read_bytes(), verify_all=True)
    drv = HoloDriveV5.create(
        v5_path,
        tenant_id=parsed["tenant_id"],
        master_nonce=master_nonce,
        note=f"migrate HFS4 epoch={parsed['drive_epoch']}",
    )
    for pg in parsed["pages"]:
        drv.add_page(
            rel_path=pg["rel_path"],
            text=pg["text"],
            line_start=pg["line_start"],
            line_end=pg["line_end"],
            torus_dim=_HFS4_TORUS_DIM,
            phase_override=pg["phase_q15"],
            credit_re=pg["credit_re"],
            credit_im=pg["credit_im"],
            credit_score=pg["credit_score"],
            page_epoch=pg["page_epoch"],
            valid_epoch=pg["valid_epoch"],
        )
    for e in parsed["edges"]:
        drv.add_edge(
            subj=e["subj"],
            rel=e["rel"],
            obj=e["obj"],
            page_id=e["page_id"],
            torus_dim=_HFS4_TORUS_DIM,
            bound_override=e["bound_q15"],
            epoch=e["epoch"],
        )
    for ep in parsed["episodes"]:
        ep_copy = dict(ep)
        ep_copy.setdefault("verified", True)
        drv.append_verified_episode(ep_copy)

    unpacked_tensors = 0
    for (mid, kind), blob in sorted(parsed["slots"].items()):
        drv.put_slot(mid, kind, blob, compress=True)
        # Optionally also unpack deterministic CatOS Living-Brain float32 blobs into 4K-aligned zero-copy tensors!
        if unpack_f32_weight_slots and kind == "weights_f32" and len(blob) >= 4:
            try:
                hdr_len = struct.unpack("<I", blob[:4])[0]
                if 2 <= hdr_len <= len(blob) - 4:
                    manifest = json.loads(blob[4 : 4 + hdr_len].decode("ascii"))
                    if isinstance(manifest, list) and all("k" in it and "shape" in it and "nbytes" in it for it in manifest):
                        cur = 4 + hdr_len
                        for item in manifest:
                            nb = int(item["nbytes"])
                            arr = np.frombuffer(blob[cur : cur + nb], dtype=np.float32).reshape(item["shape"]).copy()
                            cur += nb
                            drv.put_tensor(
                                name=f"{mid}::{item['k']}",
                                array=arr,
                                group=mid,
                                compress=False,
                                alignment=ALIGN_4K,
                                meta={"state_key": item["k"], "migrated_from_hfs4": True},
                            )
                            unpacked_tensors += 1
            except Exception:
                pass

    cinfo = drv.commit(note=f"migrated from HFS4 ({Path(hfs4_path).name})")
    return drv, {
        "source_hfs4": str(hfs4_path),
        "target_hfs5": str(v5_path),
        "n_pages": len(drv.pages),
        "n_edges": len(drv.edges),
        "n_episodes": len(drv.get_episodes()),
        "n_slots": len(drv.slots),
        "unpacked_zero_copy_tensors": unpacked_tensors,
        "super_root_sha256": cinfo["super_root_sha256"],
        "total_bytes": cinfo["total_bytes"],
    }


def import_image_holo_into_v5(
    v5_drive: HoloDriveV5,
    image_holo_path: Path,
    image_name: Optional[str] = None,
    note: str = "import legacy image .holo",
) -> Dict[str, Any]:
    """Losslessly import a legacy PCA or Sparse-Fourier image .holo file into HFS5."""
    p = Path(image_holo_path)
    fmt = detect_holo_format(p)
    name = p.stem if image_name is None else str(image_name)
    if fmt == "eigen_holo_image_pca":
        with np.load(p, allow_pickle=False) as data:
            meta = put_image_pca(
                v5_drive,
                image_name=name,
                coefficients=data["coefficients"].astype(np.float32),
                basis=data["basis"].astype(np.float32),
                mean=data["mean"].astype(np.float32),
                patch_size=int(data["patch_size"]),
                image_shape=tuple(int(x) for x in data["image_shape"].tolist()),
            )
    elif fmt == "eigen_holo_image_fourier":
        with np.load(p, allow_pickle=False) as data:
            fmeta = json.loads(str(data["meta"].item()))
            meta = put_image_fourier(
                v5_drive,
                image_name=name,
                mode_y=data["mode_y"].astype(np.int32),
                mode_x=data["mode_x"].astype(np.int32),
                coeffs=data["coeffs"].astype(np.complex64),
                energy=data["energy"].astype(np.float32),
                source_shape=tuple(int(x) for x in fmeta["source_shape"]),
            )
    else:
        raise ValueError(f"Unsupported image .holo format '{fmt}' for {p}")

    cinfo = v5_drive.commit(note=note)
    return {
        "source_format": fmt,
        "image_name": name,
        "codec_meta": meta,
        "generation": cinfo["generation"],
        "super_root_sha256": cinfo["super_root_sha256"],
    }
