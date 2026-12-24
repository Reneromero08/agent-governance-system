"""holo_v5.py - Unified .holo v5 (HFS5) Executable Geometric-Memory & Tensor Container.

Fixes all six architectural gaps audited across the Lab's .holo formats:
  1. Full-tree cryptographic super_root_sha256 covering EVERY section (file header,
     pages + metadata + credits + phases, relational edges, verified episodes, native
     CAT_CAS_HOLO_GEOMETRY records, tensor directory, binary slots, and persisted index).
  2. True append-only O(delta) copy-on-write commits with content-addressed block
     deduplication and an on-disk generation DAG (time-travel checkout, diff, branching).
  3. Zero-copy 64-byte / 4096-byte aligned lazy mmap tensor access (0 bytes of weights
     copied into Python heap on mount; supports EigenBuddyV4.7 state dicts, Q16 int64
     dirty tapes, EIGEN_HOLO SVD/MERA factors, and NEO-style chunked blocks).
  4. Persisted compressed inverted token index (zero cold-mount full-corpus scan) and
     unbounded UTF-8 strings (zero rel_path[128] or symbol[48] truncation).
  5. First-class native CAT_CAS_HOLO_GEOMETRY storage and catalytic borrow-restore
     verification (`borrow_tensor`) inside the same binary container.
  6. Fail-closed capability tokens (HMAC-SHA256), Anti-Ghost epochs, and living-brain
     promotion (`try_promote`) preserving every prior generation on disk.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import mmap
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .spec_v5 import (
    ALIGN_4K,
    ALIGN_64,
    BLK_HDR_SIZE,
    BLOCK_CODEC_RAW,
    BLOCK_CODEC_ZLIB,
    BTYPE_COMMIT,
    BTYPE_EPISODE_CHUNK,
    BTYPE_GEOMETRY,
    BTYPE_INDEX,
    BTYPE_PAGE_TEXT,
    BTYPE_PHASE_VEC,
    BTYPE_SLOT_BLOB,
    BTYPE_TENSOR,
    FILE_HDR_SIZE,
    FTR_SIZE,
    GENESIS_PARENT_ID,
    HFS5_OK,
    HFS5_STALE_EPOCH_BLOCKED,
    HFS5_TAMPER_DETECTED,
    HFS5_TENANT_CAP_DENIED,
    HFS5_VERSION,
    align_up,
    canonical_json_bytes,
    compute_super_root,
    decode_block_payload,
    encode_block_payload,
    merkle_root_bytes,
    merkle_root_hex,
    mint_capability_token,
    pack_block_header,
    pack_file_header,
    pack_footer,
    sha256_bytes,
    sha256_hex,
    unpack_block_header,
    unpack_file_header,
    unpack_footer,
    verify_capability_token,
)

TEXT_EXTS = {
    ".c", ".h", ".py", ".md", ".txt", ".lean", ".json", ".toml", ".yaml", ".yml", ".sh", ".rs", ".js", ".ts",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", ".venv-linux", "node_modules", ".pytest_cache", "_tmp"}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,64}")


class HoloIntegrityError(ValueError):
    """Raised on any cryptographic, structural, or catalytic restoration tamper."""

    def __init__(self, message: str, rc: int = HFS5_TAMPER_DETECTED) -> None:
        super().__init__(f"{message} (rc={rc})")
        self.rc = rc


class HoloCapabilityError(PermissionError):
    """Raised on capability token denial or Anti-Ghost stale epoch violation."""

    def __init__(self, message: str, rc: int = HFS5_TENANT_CAP_DENIED) -> None:
        super().__init__(f"{message} (rc={rc})")
        self.rc = rc


# ---------------------------------------------------------------------------
# Deterministic pure-NumPy variable-dim Torus phase & tokenization primitives
# ---------------------------------------------------------------------------

def tokenize_hashes(text: str, max_toks: int = 2048) -> List[str]:
    """Deterministic lowercase token hashes (16-hex truncated SHA-256)."""
    out: List[str] = []
    seen = set()
    for m in _TOKEN_RE.finditer(text.lower()):
        tok = m.group(0)
        if tok in seen:
            continue
        seen.add(tok)
        out.append(hashlib.sha256(tok.encode("ascii", errors="ignore")).hexdigest()[:16])
        if len(out) >= max_toks:
            break
    return out


def encode_text_phase_q15(text: str, torus_dim: int = 128) -> np.ndarray:
    """Encode arbitrary text onto T^D as int16 Q15 quantized angles in (-pi, pi]."""
    toks = _TOKEN_RE.findall(text.lower())[:2048]
    if not toks:
        return np.zeros((torus_dim,), dtype=np.int16)
    acc_re = np.zeros((torus_dim,), dtype=np.float64)
    acc_im = np.zeros((torus_dim,), dtype=np.float64)
    idx = np.arange(torus_dim, dtype=np.float64)
    for tok in toks:
        d = hashlib.sha256(tok.encode("utf-8", errors="ignore")).digest()
        h0 = int.from_bytes(d[0:8], "little")
        h1 = int.from_bytes(d[8:16], "little")
        base = ((h0 % 65536) / 65536.0) * (2.0 * math.pi)
        step = ((h1 % 65536) / 65536.0) * (2.0 * math.pi)
        ang = base + step * (idx + 1.0)
        acc_re += np.cos(ang)
        acc_im += np.sin(ang)
    phases = np.arctan2(acc_im, acc_re)
    q15 = np.clip(np.round(phases * (32767.0 / math.pi)), -32767, 32767).astype(np.int16)
    return q15


def bind_edge_phase_q15(subj: str, rel: str, obj: str, torus_dim: int = 128) -> np.ndarray:
    """Bind (subj, rel, obj) via additive phase composition on T^D."""
    ps = encode_text_phase_q15(subj, torus_dim).astype(np.float64) * (math.pi / 32767.0)
    pr = encode_text_phase_q15(rel, torus_dim).astype(np.float64) * (math.pi / 32767.0)
    po = encode_text_phase_q15(obj, torus_dim).astype(np.float64) * (math.pi / 32767.0)
    # Circular shift on object phase for non-commutative binding
    po_shift = np.roll(po, 1)
    bound = np.arctan2(np.sin(ps + pr + po_shift), np.cos(ps + pr + po_shift))
    return np.clip(np.round(bound * (32767.0 / math.pi)), -32767, 32767).astype(np.int16)


def unbind_object_phase_q15(bound_q15: np.ndarray, subj: str, rel: str) -> np.ndarray:
    """Unbind (subj, rel) from bound_q15 to recover shifted object phase on T^D."""
    dim = int(bound_q15.shape[0])
    pb = bound_q15.astype(np.float64) * (math.pi / 32767.0)
    ps = encode_text_phase_q15(subj, dim).astype(np.float64) * (math.pi / 32767.0)
    pr = encode_text_phase_q15(rel, dim).astype(np.float64) * (math.pi / 32767.0)
    diff = pb - ps - pr
    rec = np.roll(np.arctan2(np.sin(diff), np.cos(diff)), -1)
    return np.clip(np.round(rec * (32767.0 / math.pi)), -32767, 32767).astype(np.int16)


def phase_similarity_q15(a_q15: np.ndarray, b_q15: np.ndarray) -> float:
    """Mean cosine similarity on T^D."""
    if a_q15.shape != b_q15.shape or a_q15.size == 0:
        return 0.0
    diff = (a_q15.astype(np.float64) - b_q15.astype(np.float64)) * (math.pi / 32767.0)
    return float(np.mean(np.cos(diff)))


def chunk_file_with_headers(
    rel_path: str, text: str, max_lines: int = 36, max_chars: int = 1600
) -> List[Tuple[int, int, str]]:
    """Split a text file along line boundaries, prefixing [FILE: ... | LINES: ...]."""
    lines = text.splitlines()
    if not lines:
        return [(1, 1, f"[FILE: {rel_path} | LINES: 1-1]\n")]
    chunks: List[Tuple[int, int, str]] = []
    i = 0
    while i < len(lines):
        start = i
        buf: List[str] = []
        chars = 0
        while i < len(lines) and (i - start) < max_lines:
            ln = lines[i]
            if buf and chars + len(ln) + 1 > max_chars:
                break
            buf.append(ln)
            chars += len(ln) + 1
            i += 1
        ls, le = start + 1, i
        body = f"[FILE: {rel_path} | LINES: {ls}-{le}]\n" + "\n".join(buf) + "\n"
        chunks.append((ls, le, body))
    return chunks


def extract_auto_edges(rel_path: str, text: str, page_id: int) -> List[Tuple[str, str, str, int]]:
    edges: List[Tuple[str, str, str, int]] = []
    ext = Path(rel_path).suffix.lower()
    if ext in (".c", ".h", ".hpp"):
        for m in re.finditer(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s/*]+)", text, flags=re.MULTILINE):
            edges.append((m.group(1), "defines", m.group(2), page_id))
    elif ext == ".py":
        for m in re.finditer(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", text, flags=re.MULTILINE):
            edges.append((Path(rel_path).name, "declares", m.group(1), page_id))
    return edges[:16]


# ---------------------------------------------------------------------------
# In-memory descriptors for HFS5 sections
# ---------------------------------------------------------------------------

@dataclass
class BlockRef:
    btype: int
    codec: int
    alignment: int
    block_off: int
    payload_off: int
    raw_len: int
    stored_len: int
    sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "btype": self.btype,
            "codec": self.codec,
            "alignment": self.alignment,
            "block_off": self.block_off,
            "payload_off": self.payload_off,
            "raw_len": self.raw_len,
            "stored_len": self.stored_len,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BlockRef":
        return cls(
            btype=int(d["btype"]),
            codec=int(d["codec"]),
            alignment=int(d["alignment"]),
            block_off=int(d["block_off"]),
            payload_off=int(d["payload_off"]),
            raw_len=int(d["raw_len"]),
            stored_len=int(d["stored_len"]),
            sha256=str(d["sha256"]),
        )


@dataclass
class HoloPageV5:
    page_id: int
    page_epoch: int
    valid_epoch: int
    tenant_id: int
    rel_path: str
    line_start: int
    line_end: int
    credit_re: float
    credit_im: float
    credit_score: float
    phase_dim: int
    phase_dtype: str
    text_ref: BlockRef
    phase_ref: BlockRef

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "page_epoch": self.page_epoch,
            "valid_epoch": self.valid_epoch,
            "tenant_id": self.tenant_id,
            "rel_path": self.rel_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "credit_re": round(float(self.credit_re), 7),
            "credit_im": round(float(self.credit_im), 7),
            "credit_score": round(float(self.credit_score), 7),
            "phase_dim": self.phase_dim,
            "phase_dtype": self.phase_dtype,
            "text_ref": self.text_ref.to_dict(),
            "phase_ref": self.phase_ref.to_dict(),
        }

    @classmethod
    def from_manifest(cls, d: Dict[str, Any]) -> "HoloPageV5":
        return cls(
            page_id=int(d["page_id"]),
            page_epoch=int(d["page_epoch"]),
            valid_epoch=int(d["valid_epoch"]),
            tenant_id=int(d["tenant_id"]),
            rel_path=str(d["rel_path"]),
            line_start=int(d["line_start"]),
            line_end=int(d["line_end"]),
            credit_re=float(d["credit_re"]),
            credit_im=float(d["credit_im"]),
            credit_score=float(d["credit_score"]),
            phase_dim=int(d["phase_dim"]),
            phase_dtype=str(d["phase_dtype"]),
            text_ref=BlockRef.from_dict(d["text_ref"]),
            phase_ref=BlockRef.from_dict(d["phase_ref"]),
        )


@dataclass
class HoloEdgeV5:
    page_id: int
    epoch: int
    subj: str
    rel: str
    obj: str
    phase_dim: int
    bound_ref: BlockRef

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "page_id": self.page_id,
            "epoch": self.epoch,
            "subj": self.subj,
            "rel": self.rel,
            "obj": self.obj,
            "phase_dim": self.phase_dim,
            "bound_ref": self.bound_ref.to_dict(),
        }

    @classmethod
    def from_manifest(cls, d: Dict[str, Any]) -> "HoloEdgeV5":
        return cls(
            page_id=int(d["page_id"]),
            epoch=int(d["epoch"]),
            subj=str(d["subj"]),
            rel=str(d["rel"]),
            obj=str(d["obj"]),
            phase_dim=int(d["phase_dim"]),
            bound_ref=BlockRef.from_dict(d["bound_ref"]),
        )


@dataclass
class HoloGeometryDescV5:
    geo_id: str
    schema_family: str
    schema_version: str
    carrier_type: str
    restored: bool
    object_digest: str
    block_ref: BlockRef

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "geo_id": self.geo_id,
            "schema_family": self.schema_family,
            "schema_version": self.schema_version,
            "carrier_type": self.carrier_type,
            "restored": bool(self.restored),
            "object_digest": self.object_digest,
            "block_ref": self.block_ref.to_dict(),
        }

    @classmethod
    def from_manifest(cls, d: Dict[str, Any]) -> "HoloGeometryDescV5":
        return cls(
            geo_id=str(d["geo_id"]),
            schema_family=str(d["schema_family"]),
            schema_version=str(d["schema_version"]),
            carrier_type=str(d["carrier_type"]),
            restored=bool(d["restored"]),
            object_digest=str(d["object_digest"]),
            block_ref=BlockRef.from_dict(d["block_ref"]),
        )


@dataclass
class HoloTensorDescV5:
    name: str
    group: str
    dtype: str
    shape: Tuple[int, ...]
    nbytes: int
    block_ref: BlockRef
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "nbytes": self.nbytes,
            "block_ref": self.block_ref.to_dict(),
            "meta": self.meta,
        }

    @classmethod
    def from_manifest(cls, d: Dict[str, Any]) -> "HoloTensorDescV5":
        return cls(
            name=str(d["name"]),
            group=str(d["group"]),
            dtype=str(d["dtype"]),
            shape=tuple(int(x) for x in d["shape"]),
            nbytes=int(d["nbytes"]),
            block_ref=BlockRef.from_dict(d["block_ref"]),
            meta=dict(d.get("meta", {})),
        )


@dataclass
class HoloSlotDescV5:
    model_id: str
    kind: str
    block_ref: BlockRef

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "kind": self.kind,
            "block_ref": self.block_ref.to_dict(),
        }

    @classmethod
    def from_manifest(cls, d: Dict[str, Any]) -> "HoloSlotDescV5":
        return cls(
            model_id=str(d["model_id"]),
            kind=str(d["kind"]),
            block_ref=BlockRef.from_dict(d["block_ref"]),
        )


# ---------------------------------------------------------------------------
# HoloDriveV5: Unified Append-Only, Full-Merkle, Zero-Copy .holo v5 Container
# ---------------------------------------------------------------------------

class HoloDriveV5:
    """Unified .holo v5 (HFS5) cognitive, geometric, and zero-copy tensor drive."""

    def __init__(
        self,
        path: Path,
        tenant_id: int,
        created_unix_ns: int,
        drive_uuid: bytes,
        master_nonce: bytes,
        generation: int = 0,
        branch: str = "main",
        parent_commit_id: str = GENESIS_PARENT_ID,
        parent_commit_off: int = 0,
        commit_id: str = GENESIS_PARENT_ID,
        super_root: bytes = b"\x00" * 32,
        pages: Optional[List[HoloPageV5]] = None,
        edges: Optional[List[HoloEdgeV5]] = None,
        episodes: Optional[List[Dict[str, Any]]] = None,
        geometries: Optional[Dict[str, HoloGeometryDescV5]] = None,
        tensors: Optional[Dict[str, HoloTensorDescV5]] = None,
        slots: Optional[Dict[Tuple[str, str], HoloSlotDescV5]] = None,
        index_ref: Optional[BlockRef] = None,
        episodes_ref: Optional[BlockRef] = None,
        commit_history: Optional[List[Dict[str, Any]]] = None,
        block_cache: Optional[Dict[str, BlockRef]] = None,
        mm: Optional[mmap.mmap] = None,
        fp: Optional[Any] = None,
    ) -> None:
        self.path = Path(path)
        self.tenant_id = int(tenant_id)
        self.created_unix_ns = int(created_unix_ns)
        self.drive_uuid = bytes(drive_uuid)
        self.master_nonce = bytes(master_nonce)
        self.generation = int(generation)
        self.branch = str(branch)
        self.parent_commit_id = str(parent_commit_id)
        self.parent_commit_off = int(parent_commit_off)
        self.commit_id = str(commit_id)
        self.super_root = bytes(super_root)
        self.pages: List[HoloPageV5] = list(pages) if pages else []
        self.edges: List[HoloEdgeV5] = list(edges) if edges else []
        self.episodes: List[Dict[str, Any]] = list(episodes) if episodes else []
        self.geometries: Dict[str, HoloGeometryDescV5] = dict(geometries) if geometries else {}
        self.tensors: Dict[str, HoloTensorDescV5] = dict(tensors) if tensors else {}
        self.slots: Dict[Tuple[str, str], HoloSlotDescV5] = dict(slots) if slots else {}
        self.index_ref = index_ref
        self.episodes_ref = episodes_ref
        self.commit_history: List[Dict[str, Any]] = list(commit_history) if commit_history else []
        self._block_cache: Dict[str, BlockRef] = dict(block_cache) if block_cache else {}
        # Staged raw payloads keyed by sha256_hex -> (btype, codec, alignment, raw_bytes)
        self._staged_blocks: Dict[str, Tuple[int, int, int, bytes]] = {}
        self._mm = mm
        self._fp = fp
        self._cached_index: Optional[Dict[str, List[int]]] = None
        self._index_dirty = False
        self._episodes_loaded = episodes is not None
        self.cap_token = mint_capability_token(
            self.tenant_id, self.generation, self.super_root, self.master_nonce
        )

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                # Caller still holds a live zero-copy mmap-backed NumPy view;
                # drop our reference so mmap closes automatically once views release.
                pass
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "HoloDriveV5":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Creation & Mounting
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        path: Path,
        tenant_id: int = 1,
        master_nonce: Optional[bytes] = None,
        branch: str = "main",
        note: str = "genesis",
    ) -> "HoloDriveV5":
        """Create a fresh HFS5 .holo container with a sealed genesis commit."""
        target = Path(path)
        nonce = secrets.token_bytes(16) if master_nonce is None else bytes(master_nonce)
        drv = cls(
            path=target,
            tenant_id=tenant_id,
            created_unix_ns=time.time_ns(),
            drive_uuid=secrets.token_bytes(16),
            master_nonce=nonce,
            generation=0,
            branch=branch,
            episodes=[],
        )
        drv.commit(note=note, branch=branch)
        return drv

    @classmethod
    def from_directory(
        cls,
        root_dir: Path,
        out_path: Path,
        tenant_id: int = 1,
        master_nonce: Optional[bytes] = None,
        torus_dim: int = 128,
        max_files: int = 256,
        note: str = "directory ingest",
    ) -> Tuple["HoloDriveV5", Dict[str, Any]]:
        """Ingest a source directory into a new HFS5 .holo container."""
        t0 = time.perf_counter()
        root = Path(root_dir)
        drv = cls.create(out_path, tenant_id=tenant_id, master_nonce=master_nonce, note="init")
        files: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix.lower() in TEXT_EXTS and p.is_file() and p.stat().st_size <= 512_000:
                    files.append(p)
                    if len(files) >= max_files:
                        break
            if len(files) >= max_files:
                break
        for fp in files:
            rel = str(fp.relative_to(root)).replace("\\", "/")
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for ls, le, body in chunk_file_with_headers(rel, txt):
                pid = drv.add_page(rel_path=rel, text=body, line_start=ls, line_end=le, torus_dim=torus_dim)
                for s, r, o, ep_id in extract_auto_edges(rel, body, pid):
                    drv.add_edge(s, r, o, ep_id, torus_dim=torus_dim)
        info = drv.commit(note=note)
        info["files_ingested"] = len(files)
        info["total_ingest_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return drv, info

    @classmethod
    def mount(
        cls,
        path: Path,
        master_nonce: Optional[bytes] = None,
        generation: Optional[int] = None,
        commit_id: Optional[str] = None,
        full_audit: bool = False,
    ) -> Tuple["HoloDriveV5", Dict[str, Any]]:
        """O(1) lazy mmap mount (0 bytes of tensors/pages copied on mount!).

        Supports time-travel checkout via `generation=<int>` or `commit_id=<hex>`.
        """
        t0 = time.perf_counter()
        target = Path(path)
        nonce = secrets.token_bytes(16) if master_nonce is None else bytes(master_nonce)
        fp = target.open("rb")
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            fsize = len(mm)
            if fsize < FILE_HDR_SIZE + FTR_SIZE:
                raise HoloIntegrityError("HFS5 file truncated")
            hdr = unpack_file_header(mm[0:FILE_HDR_SIZE])
            ftr = unpack_footer(mm[fsize - FTR_SIZE : fsize])
            if ftr["tenant_id"] != hdr["tenant_id"]:
                raise HoloIntegrityError("HFS5 header/footer tenant_id mismatch")

            head_commit, head_sroot = cls._read_and_verify_commit(
                mm, ftr["commit_block_off"], ftr["commit_block_raw_len"], hdr
            )
            if head_sroot != ftr["super_root_sha256"]:
                raise HoloIntegrityError("HFS5 footer super_root_sha256 mismatch")
            if int(head_commit["generation"]) != ftr["generation"]:
                raise HoloIntegrityError("HFS5 footer generation mismatch")

            selected_commit = head_commit
            selected_sroot = head_sroot
            selected_off = int(ftr["commit_block_off"])
            selected_raw_len = int(ftr["commit_block_raw_len"])
            all_hist = list(head_commit.get("commit_history", [])) + [{
                "generation": int(head_commit["generation"]),
                "branch": str(head_commit.get("branch", "main")),
                "note": str(head_commit.get("note", "")),
                "commit_id": head_sroot.hex(),
                "parent_commit_id": str(head_commit.get("parent_commit_id", GENESIS_PARENT_ID)),
                "super_root_sha256": head_sroot.hex(),
                "commit_block_off": selected_off,
                "commit_block_raw_len": selected_raw_len,
            }]
            if generation is not None or commit_id is not None:
                match = None
                for entry in reversed(all_hist):
                    if commit_id is not None and entry["commit_id"] == commit_id:
                        match = entry
                        break
                    if generation is not None and int(entry["generation"]) == int(generation):
                        match = entry
                        break
                if match is None:
                    raise HoloIntegrityError(
                        f"Requested generation={generation} commit_id={commit_id} not found",
                        rc=HFS5_STALE_EPOCH_BLOCKED,
                    )
                selected_off = int(match["commit_block_off"])
                selected_raw_len = int(match["commit_block_raw_len"])
                selected_commit, selected_sroot = cls._read_and_verify_commit(
                    mm, selected_off, selected_raw_len, hdr
                )
                if selected_sroot.hex() != match["super_root_sha256"]:
                    raise HoloIntegrityError("HFS5 historical commit super_root mismatch")

            drv = cls._hydrate_from_commit(
                target, hdr, selected_commit, selected_sroot, selected_off, selected_raw_len, nonce, mm, fp
            )
            if full_audit:
                drv.full_audit()
            info = {
                "path": str(target),
                "bytes": fsize,
                "version": HFS5_VERSION,
                "tenant_id": drv.tenant_id,
                "generation": drv.generation,
                "branch": drv.branch,
                "commit_id": drv.commit_id,
                "super_root_sha256": drv.super_root.hex(),
                "n_pages": len(drv.pages),
                "n_edges": len(drv.edges),
                "n_episodes": int(selected_commit.get("n_episodes", 0)),
                "n_geometries": len(drv.geometries),
                "n_tensors": len(drv.tensors),
                "n_slots": len(drv.slots),
                "n_history": len(drv.commit_history),
                "mount_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "lazy_mmap": True,
                "full_audit": full_audit,
            }
            return drv, info
        except Exception:
            try:
                mm.close()
            except BufferError:
                pass
            fp.close()
            raise

    @staticmethod
    def _read_block_from_mm(mm: mmap.mmap, block_off: int, expected_sha_hex: Optional[str] = None) -> Tuple[int, int, int, bytes]:
        fsize = len(mm)
        if block_off < FILE_HDR_SIZE or block_off + BLK_HDR_SIZE > fsize:
            raise HoloIntegrityError(f"HFS5 block offset out of bounds: {block_off}")
        with memoryview(mm) as mv:
            with mv[block_off : block_off + BLK_HDR_SIZE] as hdr_mv:
                btype, codec, align_log2, raw_len, stored_len, raw_sha = unpack_block_header(hdr_mv)
            pay_off = block_off + BLK_HDR_SIZE
            if pay_off + stored_len > fsize:
                raise HoloIntegrityError(f"HFS5 block payload out of bounds at {block_off}")
            with mv[pay_off : pay_off + stored_len] as pay_mv:
                try:
                    raw = decode_block_payload(pay_mv, codec, raw_len)
                except ValueError as exc:
                    raise HoloIntegrityError(str(exc)) from exc
        actual_sha = sha256_bytes(raw)
        if actual_sha != raw_sha:
            raise HoloIntegrityError(f"HFS5 block SHA-256 mismatch at offset {block_off}")
        if expected_sha_hex is not None and actual_sha.hex() != expected_sha_hex:
            raise HoloIntegrityError(f"HFS5 expected block SHA-256 mismatch at offset {block_off}")
        return btype, codec, (1 << align_log2), raw

    @classmethod
    def _read_and_verify_commit(
        cls,
        mm: mmap.mmap,
        commit_off: int,
        expected_raw_len: int,
        hdr: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], bytes]:
        btype, _codec, _align, raw = cls._read_block_from_mm(mm, commit_off)
        if btype != BTYPE_COMMIT or len(raw) != expected_raw_len:
            raise HoloIntegrityError("HFS5 commit block type/length tamper")
        commit_obj = json.loads(raw.decode("ascii"))
        # Verify file header binding inside commit!
        hb = commit_obj.get("header_binding", {})
        if (
            int(hb.get("version", -1)) != hdr["version"]
            or int(hb.get("tenant_id", -1)) != hdr["tenant_id"]
            or int(hb.get("flags", -1)) != hdr["flags"]
            or int(hb.get("created_unix_ns", -1)) != hdr["created_unix_ns"]
            or str(hb.get("drive_uuid", "")) != hdr["drive_uuid"].hex()
        ):
            raise HoloIntegrityError("HFS5 offset-0 header binding tamper detected")

        # Verify EVERY section Merkle root inside commit manifest!
        cls._verify_section_roots(commit_obj)

        sroot_bytes, _ = compute_super_root(commit_obj)
        return commit_obj, sroot_bytes

    @staticmethod
    def _compute_section_roots_from_manifest(commit_obj: Dict[str, Any]) -> Dict[str, str]:
        page_leaves = [sha256_bytes(canonical_json_bytes(p)) for p in commit_obj.get("pages", [])]
        edge_leaves = [sha256_bytes(canonical_json_bytes(e)) for e in commit_obj.get("edges", [])]
        geo_leaves = [sha256_bytes(canonical_json_bytes(g)) for g in commit_obj.get("geometries", [])]
        tensor_leaves = [sha256_bytes(canonical_json_bytes(t)) for t in commit_obj.get("tensors", [])]
        slot_leaves = [sha256_bytes(canonical_json_bytes(s)) for s in commit_obj.get("slots", [])]
        ep_ref = commit_obj.get("episodes_ref")
        idx_ref = commit_obj.get("index_ref")
        return {
            "pages_merkle_root": merkle_root_hex(page_leaves),
            "edges_merkle_root": merkle_root_hex(edge_leaves),
            "geometries_merkle_root": merkle_root_hex(geo_leaves),
            "tensors_merkle_root": merkle_root_hex(tensor_leaves),
            "slots_merkle_root": merkle_root_hex(slot_leaves),
            "episodes_block_sha256": str(ep_ref["sha256"]) if ep_ref else sha256_hex(b""),
            "index_block_sha256": str(idx_ref["sha256"]) if idx_ref else sha256_hex(b""),
        }

    @classmethod
    def _verify_section_roots(cls, commit_obj: Dict[str, Any]) -> None:
        recorded = commit_obj.get("section_roots", {})
        expected = cls._compute_section_roots_from_manifest(commit_obj)
        for k, v in expected.items():
            if recorded.get(k) != v:
                raise HoloIntegrityError(f"HFS5 section root mismatch for {k}")

    @classmethod
    def _hydrate_from_commit(
        cls,
        path: Path,
        hdr: Dict[str, Any],
        commit_obj: Dict[str, Any],
        sroot: bytes,
        commit_block_off: int,
        commit_block_raw_len: int,
        nonce: bytes,
        mm: mmap.mmap,
        fp: Any,
    ) -> "HoloDriveV5":
        pages = [HoloPageV5.from_manifest(p) for p in commit_obj.get("pages", [])]
        edges = [HoloEdgeV5.from_manifest(e) for e in commit_obj.get("edges", [])]
        geometries = {
            g["geo_id"]: HoloGeometryDescV5.from_manifest(g)
            for g in commit_obj.get("geometries", [])
        }
        tensors = {
            t["name"]: HoloTensorDescV5.from_manifest(t)
            for t in commit_obj.get("tensors", [])
        }
        slots = {
            (s["model_id"], s["kind"]): HoloSlotDescV5.from_manifest(s)
            for s in commit_obj.get("slots", [])
        }
        idx_ref = BlockRef.from_dict(commit_obj["index_ref"]) if commit_obj.get("index_ref") else None
        ep_ref = BlockRef.from_dict(commit_obj["episodes_ref"]) if commit_obj.get("episodes_ref") else None

        block_cache: Dict[str, BlockRef] = {}
        for p in pages:
            block_cache[p.text_ref.sha256] = p.text_ref
            block_cache[p.phase_ref.sha256] = p.phase_ref
        for e in edges:
            block_cache[e.bound_ref.sha256] = e.bound_ref
        for g in geometries.values():
            block_cache[g.block_ref.sha256] = g.block_ref
        for t in tensors.values():
            block_cache[t.block_ref.sha256] = t.block_ref
        for s in slots.values():
            block_cache[s.block_ref.sha256] = s.block_ref
        if idx_ref is not None:
            block_cache[idx_ref.sha256] = idx_ref
        if ep_ref is not None:
            block_cache[ep_ref.sha256] = ep_ref

        return cls(
            path=path,
            tenant_id=hdr["tenant_id"],
            created_unix_ns=hdr["created_unix_ns"],
            drive_uuid=hdr["drive_uuid"],
            master_nonce=nonce,
            generation=int(commit_obj["generation"]),
            branch=str(commit_obj.get("branch", "main")),
            parent_commit_id=str(commit_obj.get("parent_commit_id", GENESIS_PARENT_ID)),
            parent_commit_off=int(commit_obj.get("parent_commit_off", 0)),
            commit_id=sroot.hex(),
            super_root=sroot,
            pages=pages,
            edges=edges,
            episodes=None,
            geometries=geometries,
            tensors=tensors,
            slots=slots,
            index_ref=idx_ref,
            episodes_ref=ep_ref,
            commit_history=list(commit_obj.get("commit_history", [])) + [{
                "generation": int(commit_obj["generation"]),
                "branch": str(commit_obj.get("branch", "main")),
                "note": str(commit_obj.get("note", "")),
                "commit_id": sroot.hex(),
                "parent_commit_id": str(commit_obj.get("parent_commit_id", GENESIS_PARENT_ID)),
                "super_root_sha256": sroot.hex(),
                "commit_block_off": int(commit_block_off),
                "commit_block_raw_len": int(commit_block_raw_len),
            }],
            block_cache=block_cache,
            mm=mm,
            fp=fp,
        )

    # ------------------------------------------------------------------
    # Capability & Full Cryptographic Audit
    # ------------------------------------------------------------------

    def check_capability(
        self, req_tid: Optional[int] = None, cap_token: Optional[bytes] = None, req_gen: Optional[int] = None
    ) -> None:
        tid = self.tenant_id if req_tid is None else req_tid
        cap = self.cap_token if cap_token is None else cap_token
        gen = self.generation if req_gen is None else req_gen
        rc = verify_capability_token(
            tid, self.tenant_id, gen, self.generation, self.super_root, self.master_nonce, cap
        )
        if rc != HFS5_OK:
            raise HoloCapabilityError("HFS5 capability/epoch check denied", rc=rc)

    def _read_ref_bytes(self, ref: BlockRef) -> bytes:
        staged = self._staged_blocks.get(ref.sha256)
        if staged is not None:
            return staged[3]
        if self._mm is None:
            raise HoloIntegrityError("HFS5 drive has no active mmap for on-disk block")
        btype, _codec, _align, raw = self._read_block_from_mm(self._mm, ref.block_off, expected_sha_hex=ref.sha256)
        if btype != ref.btype or len(raw) != ref.raw_len:
            raise HoloIntegrityError(f"HFS5 block metadata mismatch at offset {ref.block_off}")
        return raw

    def full_audit(self) -> Dict[str, Any]:
        """Exhaustively verify header, footer, every section Merkle root, every block SHA-256, and commit history."""
        if self._mm is None:
            raise HoloIntegrityError("Cannot full_audit uncommitted drive with no mmap")
        fsize = len(self._mm)
        hdr = unpack_file_header(self._mm[0:FILE_HDR_SIZE])
        ftr = unpack_footer(self._mm[fsize - FTR_SIZE : fsize])
        head_commit, head_sroot = self._read_and_verify_commit(
            self._mm, ftr["commit_block_off"], ftr["commit_block_raw_len"], hdr
        )
        if head_sroot != ftr["super_root_sha256"]:
            raise HoloIntegrityError("HFS5 full_audit footer super_root mismatch")

        checked_blocks = 0
        refs: List[BlockRef] = []
        for p in self.pages:
            refs.append(p.text_ref)
            refs.append(p.phase_ref)
        for e in self.edges:
            refs.append(e.bound_ref)
        for g in self.geometries.values():
            refs.append(g.block_ref)
        for t in self.tensors.values():
            refs.append(t.block_ref)
        for s in self.slots.values():
            refs.append(s.block_ref)
        if self.index_ref is not None:
            refs.append(self.index_ref)
        if self.episodes_ref is not None:
            refs.append(self.episodes_ref)

        seen_offs = set()
        for ref in refs:
            if ref.block_off in seen_offs:
                continue
            seen_offs.add(ref.block_off)
            if ref.codec == BLOCK_CODEC_RAW and (ref.payload_off % ref.alignment) != 0:
                raise HoloIntegrityError(
                    f"HFS5 alignment violation at payload_off={ref.payload_off} align={ref.alignment}"
                )
            self._read_ref_bytes(ref)
            checked_blocks += 1

        # Verify every historical commit block in the DAG
        verified_commits = 0
        for entry in head_commit.get("commit_history", []):
            c_obj, c_sroot = self._read_and_verify_commit(
                self._mm, int(entry["commit_block_off"]), int(entry["commit_block_raw_len"]), hdr
            )
            if c_sroot.hex() != entry["super_root_sha256"]:
                raise HoloIntegrityError(f"HFS5 history commit tamper at gen={entry['generation']}")
            if int(c_obj["generation"]) != int(entry["generation"]):
                raise HoloIntegrityError("HFS5 history generation mismatch")
            verified_commits += 1

        return {
            "ok": True,
            "rc": HFS5_OK,
            "checked_blocks": checked_blocks,
            "verified_commits": verified_commits,
            "super_root_sha256": self.super_root.hex(),
        }

    # ------------------------------------------------------------------
    # Content-Addressed Block Staging
    # ------------------------------------------------------------------

    def _stage_block(self, btype: int, raw: bytes, codec: int = BLOCK_CODEC_ZLIB, alignment: int = ALIGN_64) -> BlockRef:
        digest_hex = sha256_hex(raw)
        existing = self._block_cache.get(digest_hex)
        if existing is not None and existing.btype == btype and existing.alignment >= alignment:
            return existing
        self._staged_blocks[digest_hex] = (btype, codec, alignment, raw)
        return BlockRef(
            btype=btype,
            codec=codec,
            alignment=alignment,
            block_off=-1,
            payload_off=-1,
            raw_len=len(raw),
            stored_len=-1,
            sha256=digest_hex,
        )

    # ------------------------------------------------------------------
    # Section 1 & 2: Pages, Edges, & Persisted Inverted Index Querying
    # ------------------------------------------------------------------

    def add_page(
        self,
        rel_path: str,
        text: str,
        line_start: int = 1,
        line_end: int = 1,
        torus_dim: int = 128,
        phase_override: Optional[np.ndarray] = None,
        credit_re: float = 0.0,
        credit_im: float = 0.0,
        credit_score: float = 0.0,
        page_epoch: Optional[int] = None,
        valid_epoch: Optional[int] = None,
    ) -> int:
        raw = text.encode("utf-8", errors="ignore")
        if phase_override is not None:
            ph_arr = np.ascontiguousarray(phase_override)
            ph_dim = int(ph_arr.size)
            ph_dtype = str(ph_arr.dtype)
        else:
            ph_arr = encode_text_phase_q15(text, torus_dim=torus_dim)
            ph_dim = torus_dim
            ph_dtype = "int16"
        t_ref = self._stage_block(BTYPE_PAGE_TEXT, raw, codec=BLOCK_CODEC_ZLIB, alignment=ALIGN_64)
        p_ref = self._stage_block(BTYPE_PHASE_VEC, ph_arr.tobytes(), codec=BLOCK_CODEC_RAW, alignment=ALIGN_64)
        ep = max(1, self.generation + 1) if page_epoch is None else int(page_epoch)
        vep = ep if valid_epoch is None else int(valid_epoch)
        pid = len(self.pages)
        self.pages.append(
            HoloPageV5(
                page_id=pid,
                page_epoch=ep,
                valid_epoch=vep,
                tenant_id=self.tenant_id,
                rel_path=str(rel_path),
                line_start=int(line_start),
                line_end=int(line_end),
                credit_re=float(credit_re),
                credit_im=float(credit_im),
                credit_score=float(credit_score),
                phase_dim=ph_dim,
                phase_dtype=ph_dtype,
                text_ref=t_ref,
                phase_ref=p_ref,
            )
        )
        self._index_dirty = True
        return pid

    def read_page(
        self,
        page_id: int,
        req_tid: Optional[int] = None,
        cap_token: Optional[bytes] = None,
        req_gen: Optional[int] = None,
    ) -> str:
        self.check_capability(req_tid=req_tid, cap_token=cap_token, req_gen=req_gen)
        rec = self.pages[page_id]
        if rec.page_epoch < rec.valid_epoch:
            raise HoloCapabilityError(f"HFS5 stale page epoch on page {page_id}", rc=HFS5_STALE_EPOCH_BLOCKED)
        raw = self._read_ref_bytes(rec.text_ref)
        return raw.decode("utf-8", errors="ignore")

    def read_page_phase(self, page_id: int) -> np.ndarray:
        rec = self.pages[page_id]
        raw = self._read_ref_bytes(rec.phase_ref)
        return np.frombuffer(raw, dtype=np.dtype(rec.phase_dtype)).copy()

    def patch_file(self, rel_path: str, new_text: str, torus_dim: int = 128, note: Optional[str] = None) -> Dict[str, Any]:
        """Append-only file patch: stages only changed chunks, marks surplus old pages stale, commits O(delta)."""
        t0 = time.perf_counter()
        old_indices = [i for i, p in enumerate(self.pages) if p.rel_path == rel_path]
        chunks = chunk_file_with_headers(rel_path, new_text)
        new_ep = self.generation + 1
        patched_ids: List[int] = []
        stale_ids: List[int] = []
        for idx, (ls, le, body) in enumerate(chunks):
            raw = body.encode("utf-8", errors="ignore")
            ph = encode_text_phase_q15(body, torus_dim=torus_dim)
            t_ref = self._stage_block(BTYPE_PAGE_TEXT, raw, codec=BLOCK_CODEC_ZLIB, alignment=ALIGN_64)
            p_ref = self._stage_block(BTYPE_PHASE_VEC, ph.tobytes(), codec=BLOCK_CODEC_RAW, alignment=ALIGN_64)
            if idx < len(old_indices):
                pg = old_indices[idx]
                rec = self.pages[pg]
                rec.page_epoch = new_ep
                rec.valid_epoch = new_ep
                rec.line_start = ls
                rec.line_end = le
                rec.text_ref = t_ref
                rec.phase_ref = p_ref
                patched_ids.append(pg)
            else:
                pg = self.add_page(rel_path, body, ls, le, torus_dim=torus_dim, page_epoch=new_ep, valid_epoch=new_ep)
                patched_ids.append(pg)
        for extra_pg in old_indices[len(chunks) :]:
            self.pages[extra_pg].valid_epoch = new_ep + 1
            stale_ids.append(extra_pg)
        old_set = set(old_indices)
        self.edges = [e for e in self.edges if e.page_id not in old_set]
        for pg in patched_ids:
            body_txt = self._read_ref_bytes(self.pages[pg].text_ref).decode("utf-8", errors="ignore")
            for s, r, o, pid in extract_auto_edges(rel_path, body_txt, pg):
                self.add_edge(s, r, o, pid, torus_dim=torus_dim)
        self._index_dirty = True
        cinfo = self.commit(note=note or f"patch {rel_path}")
        return {
            "rel_path": rel_path,
            "generation": cinfo["generation"],
            "patched_pages": patched_ids,
            "stale_blocked_pages": stale_ids,
            "bytes_appended": cinfo["bytes_appended"],
            "patch_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def add_edge(
        self,
        subj: str,
        rel: str,
        obj: str,
        page_id: int,
        torus_dim: int = 128,
        bound_override: Optional[np.ndarray] = None,
        epoch: Optional[int] = None,
    ) -> None:
        arr = (
            np.ascontiguousarray(bound_override, dtype=np.int16)
            if bound_override is not None
            else bind_edge_phase_q15(subj, rel, obj, torus_dim=torus_dim)
        )
        b_ref = self._stage_block(BTYPE_PHASE_VEC, arr.tobytes(), codec=BLOCK_CODEC_RAW, alignment=ALIGN_64)
        self.edges.append(
            HoloEdgeV5(
                page_id=int(page_id),
                epoch=max(1, self.generation + 1) if epoch is None else int(epoch),
                subj=str(subj),
                rel=str(rel),
                obj=str(obj),
                phase_dim=int(arr.size),
                bound_ref=b_ref,
            )
        )

    def unbind_hop(self, subj: str, rel: str, top_k: int = 3) -> List[Dict[str, Any]]:
        scored: List[Tuple[float, HoloEdgeV5]] = []
        for e in self.edges:
            b_arr = np.frombuffer(self._read_ref_bytes(e.bound_ref), dtype=np.int16)
            rec_obj = unbind_object_phase_q15(b_arr, subj, rel)
            cand_obj = encode_text_phase_q15(e.obj, torus_dim=e.phase_dim)
            scored.append((phase_similarity_q15(rec_obj, cand_obj), e))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"subj": e.subj, "rel": e.rel, "obj": e.obj, "page_id": e.page_id, "torus_sim": round(sim, 5)}
            for sim, e in scored[:top_k]
        ]

    def _build_inverted_index(self) -> Dict[str, List[int]]:
        inv: Dict[str, List[int]] = {}
        for rec in self.pages:
            if rec.page_epoch < rec.valid_epoch:
                continue
            txt = self._read_ref_bytes(rec.text_ref).decode("utf-8", errors="ignore")
            for h in tokenize_hashes(txt):
                inv.setdefault(h, []).append(rec.page_id)
        return inv

    def _get_inverted_index(self) -> Dict[str, List[int]]:
        if self._cached_index is not None and not self._index_dirty:
            return self._cached_index
        if not self._index_dirty and self.index_ref is not None:
            raw = self._read_ref_bytes(self.index_ref)
            self._cached_index = json.loads(raw.decode("ascii"))
            return self._cached_index
        self._cached_index = self._build_inverted_index()
        return self._cached_index

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        mode: str = "hybrid",
        req_tid: Optional[int] = None,
        cap_token: Optional[bytes] = None,
    ) -> List[Dict[str, Any]]:
        """Query pages using persisted inverted index + T^D phase similarity + verified credits."""
        self.check_capability(req_tid=req_tid, cap_token=cap_token)
        valid_pages = [p for p in self.pages if p.page_epoch >= p.valid_epoch]
        if not valid_pages:
            return []
        n_pages = len(self.pages)
        inv = self._get_inverted_index()
        idf_acc: Dict[int, float] = {}
        max_idf = 1e-6
        if mode != "torus":
            q_hashes = tokenize_hashes(query_text, max_toks=64)
            missing_w = math.log((float(n_pages) + 1.5) / 0.5)
            for h in q_hashes:
                postings = inv.get(h)
                if postings:
                    w = math.log((float(n_pages) + 1.5) / (float(len(postings)) + 0.5))
                    max_idf += w
                    for pid in postings:
                        idf_acc[pid] = idf_acc.get(pid, 0.0) + w
                else:
                    max_idf += missing_w
        inv_max_idf = 1.0 / max_idf

        q_phases: Dict[int, np.ndarray] = {}
        # Optional zero-AVX C11 batch phase similarity accelerator
        c11_sims: Dict[int, float] = {}
        if mode != "idf":
            from .accel_v5 import get_hfs5_accel
            acc_c11 = get_hfs5_accel(optional=True)
            if acc_c11 is not None:
                by_dim: Dict[int, List[HoloPageV5]] = {}
                for rec in valid_pages:
                    if rec.phase_dtype == "int16":
                        by_dim.setdefault(rec.phase_dim, []).append(rec)
                for dim, recs in by_dim.items():
                    qp = encode_text_phase_q15(query_text, torus_dim=dim)
                    q_phases[dim] = qp
                    mat = np.stack([self.read_page_phase(r.page_id) for r in recs], axis=0)
                    sims = acc_c11.phase_batch_sim_q15(qp, mat)
                    for r, sv in zip(recs, sims.tolist()):
                        c11_sims[r.page_id] = float(sv)

        scored: List[Tuple[float, int, float, float, float]] = []
        for rec in valid_pages:
            t_sc = 0.0
            if mode != "idf" and rec.phase_dtype == "int16":
                if rec.page_id in c11_sims:
                    t_sc = c11_sims[rec.page_id]
                else:
                    qp = q_phases.get(rec.phase_dim)
                    if qp is None:
                        qp = encode_text_phase_q15(query_text, torus_dim=rec.phase_dim)
                        q_phases[rec.phase_dim] = qp
                    t_sc = phase_similarity_q15(qp, self.read_page_phase(rec.page_id))
            i_sc = idf_acc.get(rec.page_id, 0.0) * inv_max_idf if mode != "torus" else 0.0
            c_sc = rec.credit_score
            if mode == "torus":
                tot = t_sc + 0.18 * c_sc
            elif mode == "idf":
                tot = i_sc
            else:
                tot = 0.45 * t_sc + 0.85 * i_sc + 0.18 * c_sc
            scored.append((tot, -rec.page_id, t_sc, i_sc, c_sc))

        scored.sort(reverse=True)
        out: List[Dict[str, Any]] = []
        for tot, neg_pid, t_sc, i_sc, c_sc in scored[:top_k]:
            pid = -neg_pid
            rec = self.pages[pid]
            out.append({
                "page_id": pid,
                "rel_path": rec.rel_path,
                "lines": [rec.line_start, rec.line_end],
                "epoch": rec.page_epoch,
                "total_score": round(float(tot), 5),
                "torus_score": round(float(t_sc), 5),
                "idf_score": round(float(i_sc), 5),
                "credit_score": round(float(c_sc), 5),
                "text": self.read_page(pid, req_tid=req_tid, cap_token=cap_token),
            })
        return out

    # ------------------------------------------------------------------
    # Section 3: Verified Episodes
    # ------------------------------------------------------------------

    def get_episodes(self) -> List[Dict[str, Any]]:
        if not self._episodes_loaded:
            if self.episodes_ref is not None:
                raw = self._read_ref_bytes(self.episodes_ref)
                self.episodes = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
            else:
                self.episodes = []
            self._episodes_loaded = True
        return list(self.episodes)

    def append_verified_episode(self, episode: Dict[str, Any]) -> None:
        if not episode.get("verified", False):
            raise ValueError("Refusing to log unverified episode into HFS5 verified ledger")
        self.get_episodes()
        ep = dict(episode)
        ep.setdefault("generation", self.generation + 1)
        self.episodes.append(ep)

    # ------------------------------------------------------------------
    # Section 4: Native CAT_CAS_HOLO_GEOMETRY v1.4.0 Storage
    # ------------------------------------------------------------------

    def add_geometry(self, geo_id: str, geo_obj: Dict[str, Any]) -> HoloGeometryDescV5:
        """Store a CAT_CAS_HOLO_GEOMETRY record natively (content-addressed + Merkle-sealed)."""
        if not isinstance(geo_obj, dict):
            raise ValueError("Geometry object must be a dict")
        if "geometry" not in geo_obj or "carrier" not in geo_obj:
            raise ValueError("Geometry object missing required 'geometry' or 'carrier' sections")
        raw = canonical_json_bytes(geo_obj)
        ref = self._stage_block(BTYPE_GEOMETRY, raw, codec=BLOCK_CODEC_ZLIB, alignment=ALIGN_64)
        carrier = geo_obj.get("carrier", {})
        rest = geo_obj.get("restoration", {})
        desc = HoloGeometryDescV5(
            geo_id=str(geo_id),
            schema_family=str(geo_obj.get("schema_family", "CAT_CAS_HOLO_GEOMETRY")),
            schema_version=str(geo_obj.get("schema_version", "1.4.0")),
            carrier_type=str(carrier.get("carrier_type", "unknown")) if isinstance(carrier, dict) else "unknown",
            restored=bool(rest.get("restored", False)) if isinstance(rest, dict) else False,
            object_digest=str(geo_obj.get("object_digest", ref.sha256)),
            block_ref=ref,
        )
        self.geometries[desc.geo_id] = desc
        return desc

    def get_geometry(self, geo_id: str) -> Dict[str, Any]:
        desc = self.geometries[geo_id]
        raw = self._read_ref_bytes(desc.block_ref)
        return json.loads(raw.decode("utf-8"))

    # ------------------------------------------------------------------
    # Section 5: Zero-Copy Aligned Tensors, State Dicts & Catalytic Borrow
    # ------------------------------------------------------------------

    def put_tensor(
        self,
        name: str,
        array: np.ndarray,
        group: str = "default",
        compress: bool = False,
        alignment: int = ALIGN_4K,
        meta: Optional[Dict[str, Any]] = None,
    ) -> HoloTensorDescV5:
        """Stage a NumPy tensor for zero-copy 4K/64B aligned storage (or zlib compressed)."""
        arr = np.ascontiguousarray(array)
        raw = arr.tobytes(order="C")
        codec = BLOCK_CODEC_ZLIB if compress else BLOCK_CODEC_RAW
        eff_align = ALIGN_64 if compress else int(alignment)
        ref = self._stage_block(BTYPE_TENSOR, raw, codec=codec, alignment=eff_align)
        desc = HoloTensorDescV5(
            name=str(name),
            group=str(group),
            dtype=arr.dtype.str,
            shape=tuple(int(x) for x in arr.shape),
            nbytes=len(raw),
            block_ref=ref,
            meta=dict(meta) if meta else {},
        )
        self.tensors[desc.name] = desc
        return desc

    def get_tensor_numpy(
        self,
        name: str,
        verify: bool = True,
        zero_copy: bool = True,
        req_tid: Optional[int] = None,
        cap_token: Optional[bytes] = None,
    ) -> np.ndarray:
        """Retrieve tensor as a read-only zero-copy mmap-backed NumPy view (when RAW)."""
        self.check_capability(req_tid=req_tid, cap_token=cap_token)
        desc = self.tensors[name]
        ref = desc.block_ref
        dt = np.dtype(desc.dtype)

        # Uncommitted staged tensor in memory
        staged = self._staged_blocks.get(ref.sha256)
        if staged is not None:
            arr = np.frombuffer(staged[3], dtype=dt).reshape(desc.shape)
            return arr if zero_copy else arr.copy()

        if self._mm is None:
            raise HoloIntegrityError("HFS5 drive has no active mmap")

        if zero_copy and ref.codec == BLOCK_CODEC_RAW:
            pay_off = ref.payload_off
            if (pay_off % ref.alignment) != 0:
                raise HoloIntegrityError(f"HFS5 tensor {name} alignment broken at {pay_off}")
            mv_full = memoryview(self._mm)
            mv = mv_full[pay_off : pay_off + ref.raw_len]
            mv_full.release()
            if verify:
                btype, codec, _al, raw_len, stored_len, raw_sha = unpack_block_header(
                    self._mm[ref.block_off : ref.block_off + BLK_HDR_SIZE]
                )
                if btype != BTYPE_TENSOR or codec != BLOCK_CODEC_RAW or raw_len != ref.raw_len or stored_len != ref.raw_len:
                    mv.release()
                    raise HoloIntegrityError(f"HFS5 tensor header mismatch for {name}")
                actual_sha = hashlib.sha256(mv).digest()
                if actual_sha != raw_sha or actual_sha.hex() != ref.sha256:
                    mv.release()
                    raise HoloIntegrityError(f"HFS5 tensor SHA-256 tamper detected for {name}")
            arr = np.ndarray(shape=desc.shape, dtype=dt, buffer=mv)
            arr.setflags(write=False)
            return arr

        raw = self._read_ref_bytes(ref)
        return np.frombuffer(raw, dtype=dt).reshape(desc.shape).copy()

    def put_state_dict(
        self,
        group: str,
        state_dict: Dict[str, Any],
        alignment: int = ALIGN_4K,
        compress: bool = False,
    ) -> Dict[str, Any]:
        """Store a PyTorch or NumPy state_dict deterministically as aligned HFS5 tensors (zero pickle)."""
        names: List[str] = []
        total_bytes = 0
        hasher = hashlib.sha256()
        for k in sorted(state_dict.keys()):
            val = state_dict[k]
            if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
                arr = val.detach().cpu().contiguous().numpy()
            else:
                arr = np.ascontiguousarray(val)
            tname = f"{group}::{k}"
            desc = self.put_tensor(
                name=tname,
                array=arr,
                group=group,
                compress=compress,
                alignment=alignment,
                meta={"state_key": k},
            )
            names.append(tname)
            total_bytes += desc.nbytes
            hasher.update(k.encode("utf-8"))
            hasher.update(bytes.fromhex(desc.block_ref.sha256))
        return {"group": group, "n_tensors": len(names), "total_bytes": total_bytes, "group_sha256": hasher.hexdigest()}

    def load_state_dict_numpy(self, group: str, verify: bool = True, zero_copy: bool = True) -> Dict[str, np.ndarray]:
        """Load all tensors in `group` as zero-copy NumPy arrays keyed by original state_dict key."""
        out: Dict[str, np.ndarray] = {}
        prefix = f"{group}::"
        for name, desc in sorted(self.tensors.items()):
            if desc.group != group:
                continue
            key = str(desc.meta.get("state_key", name[len(prefix) :] if name.startswith(prefix) else name))
            out[key] = self.get_tensor_numpy(name, verify=verify, zero_copy=zero_copy)
        return out

    @contextlib.contextmanager
    def borrow_tensor(self, name: str) -> Iterator[Tuple[np.ndarray, Dict[str, Any]]]:
        """Catalytic borrow-disturb-uncompute context manager with fail-closed SHA-256 verification.

        Yields `(mutable_buffer, receipt_dict)`. On exit, asserts bit-exact SHA-256
        restoration (`post_sha256 == pre_sha256`); raises HoloIntegrityError if not restored.
        """
        view = self.get_tensor_numpy(name, verify=True, zero_copy=True)
        buf = np.array(view, copy=True)
        pre_sha = sha256_hex(buf.tobytes(order="C"))
        receipt: Dict[str, Any] = {
            "layer": "holo_v5_tensor",
            "tensor_name": name,
            "borrowed_bytes": int(buf.nbytes),
            "pre_sha256": pre_sha,
            "post_sha256": None,
            "restored": False,
        }
        try:
            yield buf, receipt
        finally:
            post_sha = sha256_hex(buf.tobytes(order="C"))
            receipt["post_sha256"] = post_sha
            receipt["restored"] = (post_sha == pre_sha)
            if not receipt["restored"]:
                raise HoloIntegrityError(
                    f"Catalytic borrow restoration failed for tensor '{name}': "
                    f"pre={pre_sha[:16]} post={post_sha[:16]}"
                )

    # ------------------------------------------------------------------
    # Section 6: General Model Slots (Backward-Compatible with HFS4 Slots)
    # ------------------------------------------------------------------

    def put_slot(self, model_id: str, kind: str, payload: bytes, compress: bool = True) -> HoloSlotDescV5:
        codec = BLOCK_CODEC_ZLIB if compress else BLOCK_CODEC_RAW
        ref = self._stage_block(BTYPE_SLOT_BLOB, bytes(payload), codec=codec, alignment=ALIGN_64)
        desc = HoloSlotDescV5(model_id=str(model_id), kind=str(kind), block_ref=ref)
        self.slots[(desc.model_id, desc.kind)] = desc
        return desc

    def get_slot(self, model_id: str, kind: str) -> Optional[bytes]:
        desc = self.slots.get((str(model_id), str(kind)))
        if desc is None:
            return None
        return self._read_ref_bytes(desc.block_ref)

    # ------------------------------------------------------------------
    # Append-Only Copy-on-Write Commit & Generation DAG Operations
    # ------------------------------------------------------------------

    def _collect_active_refs(self) -> List[BlockRef]:
        refs: List[BlockRef] = []
        for p in self.pages:
            refs.append(p.text_ref)
            refs.append(p.phase_ref)
        for e in self.edges:
            refs.append(e.bound_ref)
        for g in self.geometries.values():
            refs.append(g.block_ref)
        for t in self.tensors.values():
            refs.append(t.block_ref)
        for s in self.slots.values():
            refs.append(s.block_ref)
        return refs

    def commit(self, note: str = "", branch: Optional[str] = None) -> Dict[str, Any]:
        """Append ONLY new content-addressed blocks + Commit Block + 64-byte EOF Footer (O(delta)!)."""
        t0 = time.perf_counter()
        use_branch = self.branch if branch is None else str(branch)

        # Prepare persisted inverted index block & verified episodes block
        inv = self._get_inverted_index()
        inv_raw = canonical_json_bytes(inv)
        idx_ref = self._stage_block(BTYPE_INDEX, inv_raw, codec=BLOCK_CODEC_ZLIB, alignment=ALIGN_64)

        eps = self.get_episodes()
        ep_raw = (
            ("\n".join(json.dumps(ep, sort_keys=True, ensure_ascii=True) for ep in eps) + "\n").encode("ascii")
            if eps
            else b""
        )
        ep_ref = self._stage_block(BTYPE_EPISODE_CHUNK, ep_raw, codec=BLOCK_CODEC_ZLIB, alignment=ALIGN_64)

        # Ensure file exists with 64-byte header if brand new
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0

        # Close read mmap before appending (safe on Linux & Windows)
        self.close()

        mode = "wb" if is_new else "r+b"
        with self.path.open(mode) as fp:
            if is_new:
                hdr_bytes = pack_file_header(self.tenant_id, self.created_unix_ns, self.drive_uuid, flags=0)
                fp.write(hdr_bytes)
                cursor = FILE_HDR_SIZE
                start_size = 0
            else:
                fp.seek(0, os.SEEK_END)
                start_size = fp.tell()
                cursor = start_size

            # Write ONLY staged blocks not already present on disk!
            written_refs: Dict[str, BlockRef] = dict(self._block_cache)
            new_blocks = 0

            def _write_one(btype: int, codec: int, alignment: int, raw: bytes) -> BlockRef:
                nonlocal cursor, new_blocks
                raw_sha = sha256_bytes(raw)
                sha_h = raw_sha.hex()
                stored = encode_block_payload(raw, codec)
                # Ensure payload_off is strictly aligned to `alignment` (64 or 4096)
                eff_align = alignment if codec == BLOCK_CODEC_RAW else ALIGN_64
                payload_off = align_up(cursor + BLK_HDR_SIZE, eff_align)
                block_off = payload_off - BLK_HDR_SIZE
                if block_off > cursor:
                    fp.write(b"\x00" * (block_off - cursor))
                    cursor = block_off
                align_log2 = int(round(math.log2(eff_align)))
                bhdr = pack_block_header(btype, codec, align_log2, len(raw), len(stored), raw_sha)
                fp.write(bhdr)
                fp.write(stored)
                cursor += BLK_HDR_SIZE + len(stored)
                new_blocks += 1
                ref = BlockRef(
                    btype=btype,
                    codec=codec,
                    alignment=eff_align,
                    block_off=block_off,
                    payload_off=payload_off,
                    raw_len=len(raw),
                    stored_len=len(stored),
                    sha256=sha_h,
                )
                written_refs[sha_h] = ref
                return ref

            # Flush all referenced staged blocks deterministically
            active_refs = self._collect_active_refs() + [idx_ref, ep_ref]
            for ref in active_refs:
                if ref.sha256 in written_refs and written_refs[ref.sha256].block_off >= FILE_HDR_SIZE:
                    continue
                staged = self._staged_blocks.get(ref.sha256)
                if staged is not None:
                    _write_one(*staged)

            # Bind final on-disk BlockRefs onto all live descriptors
            def _resolve(r: BlockRef) -> BlockRef:
                resolved = written_refs.get(r.sha256)
                if resolved is None or resolved.block_off < FILE_HDR_SIZE:
                    raise HoloIntegrityError(f"Unresolved block ref sha={r.sha256}")
                return resolved

            for p in self.pages:
                p.text_ref = _resolve(p.text_ref)
                p.phase_ref = _resolve(p.phase_ref)
            for e in self.edges:
                e.bound_ref = _resolve(e.bound_ref)
            for g in self.geometries.values():
                g.block_ref = _resolve(g.block_ref)
            for t in self.tensors.values():
                t.block_ref = _resolve(t.block_ref)
            for s in self.slots.values():
                s.block_ref = _resolve(s.block_ref)
            self.index_ref = _resolve(idx_ref)
            self.episodes_ref = _resolve(ep_ref)

            next_gen = 0 if (is_new and len(self.commit_history) == 0) else (self.generation + 1)
            prev_commit_id = GENESIS_PARENT_ID if next_gen == 0 else self.commit_id
            prev_commit_off = 0 if next_gen == 0 else (
                int(self.commit_history[-1]["commit_block_off"]) if self.commit_history else 0
            )

            commit_body: Dict[str, Any] = {
                "version": HFS5_VERSION,
                "generation": next_gen,
                "branch": use_branch,
                "note": str(note),
                "timestamp_ns": time.time_ns(),
                "parent_commit_id": prev_commit_id,
                "parent_commit_off": prev_commit_off,
                "header_binding": {
                    "version": HFS5_VERSION,
                    "tenant_id": self.tenant_id,
                    "flags": 0,
                    "created_unix_ns": self.created_unix_ns,
                    "drive_uuid": self.drive_uuid.hex(),
                },
                "pages": [p.to_manifest() for p in self.pages],
                "edges": [e.to_manifest() for e in self.edges],
                "geometries": [self.geometries[k].to_manifest() for k in sorted(self.geometries.keys())],
                "tensors": [self.tensors[k].to_manifest() for k in sorted(self.tensors.keys())],
                "slots": [self.slots[k].to_manifest() for k in sorted(self.slots.keys())],
                "n_episodes": len(eps),
                "episodes_ref": self.episodes_ref.to_dict(),
                "index_ref": self.index_ref.to_dict(),
                "commit_history": list(self.commit_history),
            }
            commit_body["section_roots"] = self._compute_section_roots_from_manifest(commit_body)
            sroot_bytes, sroot_hex = compute_super_root(commit_body)

            commit_raw = canonical_json_bytes(commit_body)
            commit_ref = _write_one(BTYPE_COMMIT, BLOCK_CODEC_ZLIB, ALIGN_64, commit_raw)

            # Append 64-byte aligned EOF footer pointing to this commit block
            ftr_off = align_up(cursor, ALIGN_64)
            if ftr_off > cursor:
                fp.write(b"\x00" * (ftr_off - cursor))
                cursor = ftr_off
            ftr_bytes = pack_footer(
                generation=next_gen,
                tenant_id=self.tenant_id,
                commit_block_off=commit_ref.block_off,
                commit_block_raw_len=commit_ref.raw_len,
                super_root_sha256=sroot_bytes,
            )
            fp.write(ftr_bytes)
            cursor += FTR_SIZE
            fp.flush()
            os.fsync(fp.fileno())
            end_size = cursor

        # Update in-memory state and re-open lazy mmap
        self.generation = next_gen
        self.branch = use_branch
        self.parent_commit_id = prev_commit_id
        self.parent_commit_off = prev_commit_off
        self.commit_id = sroot_hex
        self.super_root = sroot_bytes
        self.commit_history.append({
            "generation": next_gen,
            "branch": use_branch,
            "note": str(note),
            "commit_id": sroot_hex,
            "parent_commit_id": prev_commit_id,
            "super_root_sha256": sroot_hex,
            "commit_block_off": commit_ref.block_off,
            "commit_block_raw_len": commit_ref.raw_len,
        })
        self._block_cache = written_refs
        self._staged_blocks.clear()
        self._index_dirty = False
        self.cap_token = mint_capability_token(
            self.tenant_id, self.generation, self.super_root, self.master_nonce
        )

        fp_ro = self.path.open("rb")
        self._fp = fp_ro
        self._mm = mmap.mmap(fp_ro.fileno(), 0, access=mmap.ACCESS_READ)
        return {
            "path": str(self.path),
            "generation": self.generation,
            "branch": self.branch,
            "commit_id": self.commit_id,
            "super_root_sha256": sroot_hex,
            "total_bytes": end_size,
            "bytes_appended": end_size - start_size,
            "new_blocks_written": new_blocks,
            "commit_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def list_generations(self) -> List[Dict[str, Any]]:
        """Return the on-disk generation DAG history."""
        return list(self.commit_history)

    def try_promote(
        self,
        group: str,
        candidate_state_dict: Dict[str, Any],
        new_val_score: float,
        ood_restore_err: float,
        min_margin: float = -0.005,
        note: str = "promote",
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fail-closed living-brain promotion preserving ALL prior generations on disk."""
        meta_raw = self.get_slot(group, "brain_meta_json")
        prev_meta = json.loads(meta_raw.decode("ascii")) if meta_raw else {"val_score": -1e9, "generation": -1}
        prev_score = float(prev_meta.get("val_score", -1e9))
        prev_sha = str(prev_meta.get("weights_sha256", ""))

        restore_ok = float(ood_restore_err) == 0.0
        score_ok = float(new_val_score) >= prev_score + float(min_margin)
        if not (restore_ok and score_ok):
            return {
                "promoted": False,
                "reason": "restore_failed" if not restore_ok else "validation_regression",
                "preserved_generation": self.generation,
                "preserved_super_root": self.super_root.hex(),
                "preserved_weights_sha256": prev_sha,
                "prev_val_score": prev_score,
                "cand_val_score": float(new_val_score),
            }

        sd_info = self.put_state_dict(group, candidate_state_dict, alignment=ALIGN_4K, compress=False)
        new_meta = {
            "group": group,
            "val_score": float(new_val_score),
            "ood_restore_err": float(ood_restore_err),
            "weights_sha256": sd_info["group_sha256"],
            "n_tensors": sd_info["n_tensors"],
            "total_bytes": sd_info["total_bytes"],
            "extra": dict(extra_meta) if extra_meta else {},
        }
        self.put_slot(group, "brain_meta_json", canonical_json_bytes(new_meta), compress=True)
        self.append_verified_episode({
            "verified": True,
            "event": note,
            "group": group,
            "val_score": float(new_val_score),
            "ood_restore_err": float(ood_restore_err),
            "weights_sha256": sd_info["group_sha256"],
        })
        cinfo = self.commit(note=note)
        return {
            "promoted": True,
            "generation": cinfo["generation"],
            "super_root_sha256": cinfo["super_root_sha256"],
            "weights_sha256": sd_info["group_sha256"],
            "val_score": float(new_val_score),
            "bytes_appended": cinfo["bytes_appended"],
        }

    @classmethod
    def compact(
        cls,
        src_path: Path,
        out_path: Optional[Path] = None,
        keep_generations: Optional[Sequence[int]] = None,
        master_nonce: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """Safe copy-on-write garbage collection / vacuum for an HFS5 container.

        Replays ONLY the pinned generations (default: latest head generation) into a
        fresh compacted file with full-tree Merkle re-sealing and mandatory `full_audit()`
        before atomically replacing `out_path` (or `src_path` in-place).
        """
        t0 = time.perf_counter()
        src = Path(src_path)
        dst = src if out_path is None else Path(out_path)
        orig_bytes = src.stat().st_size

        head_drv, head_info = cls.mount(src, master_nonce=master_nonce, full_audit=True)
        try:
            all_gens = [int(h["generation"]) for h in head_drv.list_generations()]
            if keep_generations is None:
                selected_gens = [int(head_info["generation"])]
            else:
                selected_gens = sorted(set(int(g) for g in keep_generations))
                missing = [g for g in selected_gens if g not in set(all_gens)]
                if missing:
                    raise HoloIntegrityError(
                        f"Cannot compact: requested generations not found: {missing}",
                        rc=HFS5_STALE_EPOCH_BLOCKED,
                    )
            tid = head_drv.tenant_id
            nonce = head_drv.master_nonce
        finally:
            head_drv.close()

        tmp_path = dst.with_suffix(dst.suffix + ".compact.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        new_drv: Optional[HoloDriveV5] = None
        try:
            for idx, gen in enumerate(selected_gens):
                src_g, _ = cls.mount(src, master_nonce=nonce, generation=gen, full_audit=False)
                try:
                    if new_drv is None:
                        new_drv = cls(
                            path=tmp_path,
                            tenant_id=tid,
                            created_unix_ns=src_g.created_unix_ns,
                            drive_uuid=src_g.drive_uuid,
                            master_nonce=nonce,
                            generation=0,
                            branch=src_g.branch,
                            episodes=[],
                        )
                    # Replace live state with exact snapshot of generation `gen`
                    new_drv.pages = []
                    for p in src_g.pages:
                        raw_txt = src_g._read_ref_bytes(p.text_ref).decode("utf-8", errors="ignore")
                        ph_arr = src_g.read_page_phase(p.page_id)
                        new_drv.add_page(
                            rel_path=p.rel_path,
                            text=raw_txt,
                            line_start=p.line_start,
                            line_end=p.line_end,
                            torus_dim=p.phase_dim,
                            phase_override=ph_arr,
                            credit_re=p.credit_re,
                            credit_im=p.credit_im,
                            credit_score=p.credit_score,
                            page_epoch=p.page_epoch,
                            valid_epoch=p.valid_epoch,
                        )
                    new_drv.edges = []
                    for e in src_g.edges:
                        b_arr = np.frombuffer(src_g._read_ref_bytes(e.bound_ref), dtype=np.int16).copy()
                        new_drv.add_edge(
                            subj=e.subj,
                            rel=e.rel,
                            obj=e.obj,
                            page_id=e.page_id,
                            torus_dim=e.phase_dim,
                            bound_override=b_arr,
                            epoch=e.epoch,
                        )
                    new_drv.geometries = {}
                    for gid, gd in sorted(src_g.geometries.items()):
                        new_drv.add_geometry(gid, src_g.get_geometry(gid))
                    new_drv.tensors = {}
                    for tname, td in sorted(src_g.tensors.items()):
                        t_arr = src_g.get_tensor_numpy(tname, verify=True, zero_copy=False)
                        new_drv.put_tensor(
                            name=tname,
                            array=t_arr,
                            group=td.group,
                            compress=(td.block_ref.codec == BLOCK_CODEC_ZLIB),
                            alignment=td.block_ref.alignment,
                            meta=td.meta,
                        )
                    new_drv.slots = {}
                    for (mid, kind), sd in sorted(src_g.slots.items()):
                        s_raw = src_g._read_ref_bytes(sd.block_ref)
                        new_drv.put_slot(
                            mid, kind, s_raw, compress=(sd.block_ref.codec == BLOCK_CODEC_ZLIB)
                        )
                    new_drv.episodes = src_g.get_episodes()
                    new_drv._episodes_loaded = True
                    new_drv.commit(note=f"compacted from gen={gen}", branch=src_g.branch)
                finally:
                    src_g.close()

            assert new_drv is not None
            new_drv.close()

            # Mandatory fail-closed full_audit on compacted file BEFORE atomic replace!
            ver_drv, ver_info = cls.mount(tmp_path, master_nonce=nonce, full_audit=True)
            ver_drv.close()
            os.replace(tmp_path, dst)
            new_bytes = dst.stat().st_size
            return {
                "source": str(src),
                "target": str(dst),
                "kept_source_generations": selected_gens,
                "new_generations": len(selected_gens),
                "orig_bytes": orig_bytes,
                "compacted_bytes": new_bytes,
                "bytes_reclaimed": orig_bytes - new_bytes,
                "super_root_sha256": ver_info["super_root_sha256"],
                "compact_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        except Exception:
            if new_drv is not None:
                new_drv.close()
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    @classmethod
    def diff_generations(cls, path: Path, gen_a: int, gen_b: int) -> Dict[str, Any]:
        """Compute structural & cryptographic diff between any two generations inside one .holo v5 file."""
        da, _ = cls.mount(path, generation=gen_a, full_audit=False)
        db, _ = cls.mount(path, generation=gen_b, full_audit=False)
        try:
            ta = {k: v.block_ref.sha256 for k, v in da.tensors.items()}
            tb = {k: v.block_ref.sha256 for k, v in db.tensors.items()}
            pa = {p.page_id: p.text_ref.sha256 for p in da.pages}
            pb = {p.page_id: p.text_ref.sha256 for p in db.pages}
            ga = {k: v.block_ref.sha256 for k, v in da.geometries.items()}
            gb = {k: v.block_ref.sha256 for k, v in db.geometries.items()}
            sa = {f"{m}:{k}": v.block_ref.sha256 for (m, k), v in da.slots.items()}
            sb = {f"{m}:{k}": v.block_ref.sha256 for (m, k), v in db.slots.items()}

            def _map_diff(m1: Dict[Any, str], m2: Dict[Any, str]) -> Dict[str, List[Any]]:
                k1, k2 = set(m1.keys()), set(m2.keys())
                return {
                    "added": sorted(k2 - k1),
                    "removed": sorted(k1 - k2),
                    "changed": sorted(k for k in (k1 & k2) if m1[k] != m2[k]),
                    "unchanged_count": sum(1 for k in (k1 & k2) if m1[k] == m2[k]),
                }

            return {
                "gen_a": gen_a,
                "gen_b": gen_b,
                "super_root_a": da.super_root.hex(),
                "super_root_b": db.super_root.hex(),
                "pages": _map_diff(pa, pb),
                "tensors": _map_diff(ta, tb),
                "geometries": _map_diff(ga, gb),
                "slots": _map_diff(sa, sb),
                "episodes_delta": len(db.get_episodes()) - len(da.get_episodes()),
            }
        finally:
            da.close()
            db.close()
