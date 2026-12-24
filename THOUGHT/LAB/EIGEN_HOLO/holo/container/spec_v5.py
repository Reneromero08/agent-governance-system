"""spec_v5.py - Binary layout, alignment, and cryptographic primitives for .holo v5 (HFS5).

Design invariants:
  1. Pure stdlib + NumPy (zero PyTorch required at import or runtime).
  2. 64-byte aligned content-addressed blocks (`HBLK`) + optional 4096-byte page alignment
     for zero-copy memory-mapped tensors (`ALIGN_4K`).
  3. Full-tree cryptographic `super_root_sha256` covering EVERY section:
     header metadata, pages (text + metadata + credit + phase), relational edges,
     verified episodes, native CAT_CAS_HOLO_GEOMETRY records, tensor directory,
     persisted inverted index, and parent commit hash.
  4. Append-only generation commit DAG (`HCOM`) + 64-byte EOF footer (`HFTR`) for O(1)
     cold mount, O(delta) copy-on-write commits, time-travel checkout, and branching.
  5. Fail-closed return codes matching CatOS HFS4 conventions (-10, -11, -12).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import struct
import zlib
from typing import Any, Dict, Sequence, Tuple

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+ stdlib
    HAS_ZSTD = True
except ImportError:  # pragma: no cover
    _stdlib_zstd = None
    HAS_ZSTD = False

# ---------------------------------------------------------------------------
# Magic tags, versions, alignment, and fail-closed return codes
# ---------------------------------------------------------------------------

HFS5_MAGIC = b"HFS5\x00\x00\x00\x00"  # 8 bytes
HFS5_VERSION = 5

BLK_MAGIC = b"HBLK"   # 4 bytes
FTR_MAGIC = b"HFTR"   # 4 bytes

ALIGN_64 = 64
ALIGN_4K = 4096

# Block type codes
BTYPE_PAGE_TEXT = 1
BTYPE_PHASE_VEC = 2
BTYPE_GEOMETRY = 3
BTYPE_TENSOR = 4
BTYPE_SLOT_BLOB = 5
BTYPE_INDEX = 6
BTYPE_EPISODE_CHUNK = 7
BTYPE_COMMIT = 8

# Compression codecs
BLOCK_CODEC_RAW = 0
BLOCK_CODEC_ZLIB = 1
BLOCK_CODEC_ZSTD = 2


def resolve_compress_codec(name: str = "auto") -> int:
    """Resolve compression codec name ('raw', 'zlib', 'zstd', 'auto') to integer code."""
    key = str(name).strip().lower()
    if key == "raw":
        return BLOCK_CODEC_RAW
    if key == "zlib":
        return BLOCK_CODEC_ZLIB
    if key == "zstd":
        if not HAS_ZSTD:
            raise RuntimeError("Zstd codec requested but Python stdlib compression.zstd is unavailable")
        return BLOCK_CODEC_ZSTD
    if key == "auto":
        return BLOCK_CODEC_ZSTD if HAS_ZSTD else BLOCK_CODEC_ZLIB
    raise ValueError(f"Unknown HFS5 compression codec: {name}")

# Fail-closed return codes (aligned with CatOS HFS4 ABI)
HFS5_OK = 0
HFS5_ERR_IO = -1
HFS5_ERR_ARG = -2
HFS5_STALE_EPOCH_BLOCKED = -10
HFS5_TENANT_CAP_DENIED = -11
HFS5_TAMPER_DETECTED = -12

# ---------------------------------------------------------------------------
# Binary struct formats (strictly little-endian, 64-byte aligned records)
# ---------------------------------------------------------------------------

# File header at offset 0 (64 bytes):
#   8s magic, I version, I tenant_id, I flags, I reserved0,
#   Q created_unix_ns, 16s drive_uuid, 16s reserved1
FILE_HDR_FMT = "<8sIIIIQ16s16s"
FILE_HDR_SIZE = struct.calcsize(FILE_HDR_FMT)  # 64 bytes

# Content-addressed block header (64 bytes):
#   4s magic ("HBLK"), H btype, B codec, B align_log2,
#   Q raw_len, Q stored_len, 32s raw_sha256, Q reserved
BLK_HDR_FMT = "<4sHBBQQ32sQ"
BLK_HDR_SIZE = struct.calcsize(BLK_HDR_FMT)  # 64 bytes

# Append-only EOF footer (64 bytes):
#   4s magic ("HFTR"), I version, I generation, I tenant_id,
#   Q commit_block_off, Q commit_block_raw_len, 32s super_root_sha256
FTR_FMT = "<4sIIIQQ32s"
FTR_SIZE = struct.calcsize(FTR_FMT)  # 64 bytes

GENESIS_PARENT_ID = "0" * 64


# ---------------------------------------------------------------------------
# Alignment, canonical JSON, SHA-256, Merkle tree, and HMAC capabilities
# ---------------------------------------------------------------------------

def align_up(offset: int, alignment: int) -> int:
    """Round offset up to the next multiple of power-of-two alignment."""
    if alignment <= 1:
        return offset
    mask = alignment - 1
    return (offset + mask) & ~mask


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding for hashing and manifests."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_bytes(data: bytes | memoryview) -> bytes:
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def merkle_root_bytes(leaves: Sequence[bytes]) -> bytes:
    """Deterministic binary SHA-256 Merkle root with domain separation.

    Empty sequence returns SHA-256(b"HFS5_EMPTY_MERKLE").
    Leaf hashing uses 0x00 prefix; internal nodes use 0x01 prefix to prevent
    second-preimage collisions.
    """
    if not leaves:
        return sha256_bytes(b"HFS5_EMPTY_MERKLE")
    level = [sha256_bytes(b"\x00" + leaf) for leaf in leaves]
    while len(level) > 1:
        nxt = []
        n = len(level)
        for i in range(0, n, 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < n else left
            nxt.append(sha256_bytes(b"\x01" + left + right))
        level = nxt
    return level[0]


def merkle_root_hex(leaves: Sequence[bytes]) -> str:
    return merkle_root_bytes(leaves).hex()


def mint_capability_token(
    tenant_id: int,
    generation: int,
    super_root: bytes,
    master_nonce: bytes,
) -> bytes:
    """Mint a 16-byte keyed HMAC-SHA256 capability token bound to super_root."""
    msg = struct.pack("<II", int(tenant_id), int(generation)) + super_root
    return hmac.new(master_nonce, msg, hashlib.sha256).digest()[:16]


def verify_capability_token(
    req_tenant_id: int,
    live_tenant_id: int,
    req_generation: int,
    live_generation: int,
    super_root: bytes,
    master_nonce: bytes,
    presented_token: bytes,
) -> int:
    """Fail-closed capability & anti-ghost epoch verification."""
    if int(req_tenant_id) != int(live_tenant_id):
        return HFS5_TENANT_CAP_DENIED
    if int(req_generation) < int(live_generation):
        return HFS5_STALE_EPOCH_BLOCKED
    expected = mint_capability_token(live_tenant_id, req_generation, super_root, master_nonce)
    if not hmac.compare_digest(bytes(presented_token), expected):
        return HFS5_TENANT_CAP_DENIED
    return HFS5_OK


def encode_block_payload(raw: bytes, codec: int) -> bytes:
    if codec == BLOCK_CODEC_RAW:
        return raw
    if codec == BLOCK_CODEC_ZLIB:
        return zlib.compress(raw, level=6)
    if codec == BLOCK_CODEC_ZSTD:
        if not HAS_ZSTD or _stdlib_zstd is None:
            raise ValueError("HFS5 zstd codec unavailable on this Python runtime")
        return _stdlib_zstd.compress(raw, level=3)
    raise ValueError(f"Unsupported HFS5 block codec: {codec}")


def decode_block_payload(stored: bytes | memoryview, codec: int, expected_raw_len: int) -> bytes:
    if codec == BLOCK_CODEC_RAW:
        out = bytes(stored)
    elif codec == BLOCK_CODEC_ZLIB:
        try:
            out = zlib.decompress(stored)
        except zlib.error as exc:
            raise ValueError(f"HFS5 zlib tamper/corruption rc={HFS5_TAMPER_DETECTED}: {exc}") from exc
    elif codec == BLOCK_CODEC_ZSTD:
        if not HAS_ZSTD or _stdlib_zstd is None:
            raise ValueError("HFS5 zstd codec unavailable on this Python runtime")
        try:
            out = _stdlib_zstd.decompress(bytes(stored))
        except Exception as exc:
            raise ValueError(f"HFS5 zstd tamper/corruption rc={HFS5_TAMPER_DETECTED}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported HFS5 block codec: {codec}")
    if len(out) != expected_raw_len:
        raise ValueError(f"HFS5 decoded length mismatch rc={HFS5_TAMPER_DETECTED}: got {len(out)} expected {expected_raw_len}")
    return out


def pack_file_header(tenant_id: int, created_unix_ns: int, drive_uuid: bytes, flags: int = 0) -> bytes:
    if len(drive_uuid) != 16:
        raise ValueError("drive_uuid must be exactly 16 bytes")
    return struct.pack(
        FILE_HDR_FMT,
        HFS5_MAGIC,
        HFS5_VERSION,
        int(tenant_id),
        int(flags),
        0,
        int(created_unix_ns),
        drive_uuid,
        b"\x00" * 16,
    )


def unpack_file_header(buf: bytes | memoryview) -> Dict[str, Any]:
    if len(buf) < FILE_HDR_SIZE:
        raise ValueError(f"HFS5 header truncated rc={HFS5_TAMPER_DETECTED}")
    magic, ver, tid, flags, _res0, created_ns, uuid_b, _res1 = struct.unpack(FILE_HDR_FMT, buf[:FILE_HDR_SIZE])
    if magic != HFS5_MAGIC or ver != HFS5_VERSION:
        raise ValueError(f"HFS5 header magic/version mismatch rc={HFS5_TAMPER_DETECTED}")
    return {
        "version": int(ver),
        "tenant_id": int(tid),
        "flags": int(flags),
        "created_unix_ns": int(created_ns),
        "drive_uuid": uuid_b,
    }


def pack_block_header(
    btype: int,
    codec: int,
    align_log2: int,
    raw_len: int,
    stored_len: int,
    raw_sha256: bytes,
) -> bytes:
    if len(raw_sha256) != 32:
        raise ValueError("raw_sha256 must be 32 bytes")
    return struct.pack(
        BLK_HDR_FMT,
        BLK_MAGIC,
        int(btype),
        int(codec),
        int(align_log2),
        int(raw_len),
        int(stored_len),
        raw_sha256,
        0,
    )


def unpack_block_header(buf: bytes | memoryview) -> Tuple[int, int, int, int, int, bytes]:
    if len(buf) < BLK_HDR_SIZE:
        raise ValueError(f"HFS5 block header truncated rc={HFS5_TAMPER_DETECTED}")
    magic, btype, codec, align_log2, raw_len, stored_len, raw_sha, _res = struct.unpack(
        BLK_HDR_FMT, buf[:BLK_HDR_SIZE]
    )
    if magic != BLK_MAGIC:
        raise ValueError(f"HFS5 block magic tamper rc={HFS5_TAMPER_DETECTED}")
    return int(btype), int(codec), int(align_log2), int(raw_len), int(stored_len), bytes(raw_sha)


def pack_footer(
    generation: int,
    tenant_id: int,
    commit_block_off: int,
    commit_block_raw_len: int,
    super_root_sha256: bytes,
) -> bytes:
    if len(super_root_sha256) != 32:
        raise ValueError("super_root_sha256 must be 32 bytes")
    return struct.pack(
        FTR_FMT,
        FTR_MAGIC,
        HFS5_VERSION,
        int(generation),
        int(tenant_id),
        int(commit_block_off),
        int(commit_block_raw_len),
        super_root_sha256,
    )


def unpack_footer(buf: bytes | memoryview) -> Dict[str, Any]:
    if len(buf) < FTR_SIZE:
        raise ValueError(f"HFS5 footer truncated rc={HFS5_TAMPER_DETECTED}")
    magic, ver, gen, tid, coff, clen, sroot = struct.unpack(FTR_FMT, buf[:FTR_SIZE])
    if magic != FTR_MAGIC or ver != HFS5_VERSION:
        raise ValueError(f"HFS5 footer magic/version tamper rc={HFS5_TAMPER_DETECTED}")
    return {
        "version": int(ver),
        "generation": int(gen),
        "tenant_id": int(tid),
        "commit_block_off": int(coff),
        "commit_block_raw_len": int(clen),
        "super_root_sha256": bytes(sroot),
    }


def compute_super_root(commit_body: Dict[str, Any]) -> Tuple[bytes, str]:
    """Compute canonical SHA-256 super-root over the entire generation commit body."""
    digest = sha256_bytes(canonical_json_bytes(commit_body))
    return digest, digest.hex()
