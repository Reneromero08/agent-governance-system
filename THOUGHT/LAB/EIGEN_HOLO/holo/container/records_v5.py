"""records_v5.py - Typed manifest descriptors and fail-closed exceptions for .holo v5 (HFS5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from .spec_v5 import HFS5_TAMPER_DETECTED, HFS5_TENANT_CAP_DENIED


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


@dataclass(frozen=True)
class HoloExtentV5:
    """Public read-only verified byte-extent descriptor for external runtimes (e.g. NEO, CatOS, C/Rust)."""
    name: str
    group: str
    path: str
    file_offset: int
    block_offset: int
    raw_len: int
    stored_len: int
    codec: int
    alignment: int
    dtype: str
    shape: Tuple[int, ...]
    sha256: str
    super_root_sha256: str
    generation: int
    verified: bool
    zero_copy_raw: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "path": self.path,
            "file_offset": self.file_offset,
            "block_offset": self.block_offset,
            "raw_len": self.raw_len,
            "stored_len": self.stored_len,
            "codec": self.codec,
            "alignment": self.alignment,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "sha256": self.sha256,
            "super_root_sha256": self.super_root_sha256,
            "generation": self.generation,
            "verified": self.verified,
            "zero_copy_raw": self.zero_copy_raw,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HoloExtentV5":
        return cls(
            name=str(d["name"]),
            group=str(d["group"]),
            path=str(d["path"]),
            file_offset=int(d["file_offset"]),
            block_offset=int(d["block_offset"]),
            raw_len=int(d["raw_len"]),
            stored_len=int(d["stored_len"]),
            codec=int(d["codec"]),
            alignment=int(d["alignment"]),
            dtype=str(d["dtype"]),
            shape=tuple(int(x) for x in d["shape"]),
            sha256=str(d["sha256"]),
            super_root_sha256=str(d["super_root_sha256"]),
            generation=int(d["generation"]),
            verified=bool(d["verified"]),
            zero_copy_raw=bool(d["zero_copy_raw"]),
        )
