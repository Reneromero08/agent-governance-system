#!/usr/bin/env python3
"""holo_drive_v4.py - CatOS v4.0 Model-Independent ".holo" v4 ("HFS4") Cognitive Drive.

Zero GPU required. Calls zero-AVX C11 plugin_holo_torus_v4.so via ctypes for:
  - Per-page SHA-256 + binary Merkle tree verification (lazy mmap mount, 1-bit tamper rc=-12)
  - Keyed 128-bit SHA-256 workspace capability tokens (rc=-11) & Anti-Ghost epochs (rc=-10)
  - Complex-Phase Torus (T^128) page encoding, relational binding/unbinding & phase-credit routing
  - File-header-preserving real-directory ingestion (/mount-dir) and millisecond live /patch
  - Model-independent storage + optional model_id-tagged accelerator slots (EigenBuddy/LoRA/KV)
"""
from __future__ import annotations

import array
import ctypes
import heapq
import json
import math
import mmap
import os
import re
import secrets
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
PLUGIN_SRC = V4_DIR / "plugins" / "plugin_holo_torus_v4.c"
DEFAULT_BUILD_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_build"

HFS4_MAGIC = b"HFS4"
HFS4_VERSION = 4
HFS4_TORUS_DIM = 128
HFS4_BRIDGE_TAG = b"CATOS_HFS4_TOR1\x00"

HFS4_OK = 0
HFS4_STALE_EPOCH_BLOCKED = -10
HFS4_TENANT_CAP_DENIED = -11
HFS4_TAMPER_DETECTED = -12

# Binary struct formats matching catos_holo_v4.h (explicit little-endian packing)
HDR_FMT = "<10I7Q32s16s"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 144 bytes (explicit packed header)

PAGE_FMT = "<4IQ3I3f32s128h128s"
PAGE_SIZE = struct.calcsize(PAGE_FMT)

EDGE_FMT = "<2I128h48s32s48s"
EDGE_SIZE = struct.calcsize(EDGE_FMT)

SLOT_HDR_FMT = "<32s32sQ32s"  # model_id[32], kind[32], n_bytes, sha256[32]
SLOT_HDR_SIZE = struct.calcsize(SLOT_HDR_FMT)

C_FLAGS = [
    "-O3", "-std=c11", "-march=x86-64",
    "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
    "-Wall", "-Wextra", "-Werror",
]

TEXT_EXTS = {
    ".c", ".h", ".py", ".md", ".txt", ".lean", ".json", ".toml", ".yaml", ".yml", ".sh", ".rs", ".js", ".ts",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", ".venv-linux", "node_modules", ".pytest_cache", "_tmp"}


class Hfs4ScoreHit(ctypes.Structure):
    _fields_ = [
        ("page_id", ctypes.c_uint32),
        ("total_score", ctypes.c_float),
        ("torus_score", ctypes.c_float),
        ("idf_score", ctypes.c_float),
        ("credit_score", ctypes.c_float),
    ]


class TorusV4Plugin:
    """Thin ctypes wrapper around zero-AVX plugin_holo_torus_v4.so."""

    def __init__(self, so_path: Optional[Path] = None) -> None:
        self.so_path = build_torus_v4_plugin() if so_path is None else so_path
        lib = ctypes.CDLL(str(self.so_path))
        self.lib = lib

        lib.hfs4_sha256.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
        lib.hfs4_sha256.restype = None

        lib.hfs4_merkle_root.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p]
        lib.hfs4_merkle_root.restype = ctypes.c_int

        lib.hfs4_mint_cap.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p
        ]
        lib.hfs4_mint_cap.restype = None

        lib.hfs4_verify_cap.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ]
        lib.hfs4_verify_cap.restype = ctypes.c_int

        lib.hfs4_verify_page_bytes.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
        lib.hfs4_verify_page_bytes.restype = ctypes.c_int

        lib.hfs4_torus_encode_text.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int16)
        ]
        lib.hfs4_torus_encode_text.restype = ctypes.c_int

        lib.hfs4_torus_similarity.argtypes = [
            ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16)
        ]
        lib.hfs4_torus_similarity.restype = ctypes.c_float

        lib.hfs4_torus_batch_similarity.argtypes = [
            ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
        ]
        lib.hfs4_torus_batch_similarity.restype = ctypes.c_int

        lib.hfs4_torus_encode_numeric_phases.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int16),
        ]
        lib.hfs4_torus_encode_numeric_phases.restype = ctypes.c_int

        lib.hfs4_torus_encode_log_phases.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_uint32,
            ctypes.c_double, ctypes.POINTER(ctypes.c_int16),
        ]
        lib.hfs4_torus_encode_log_phases.restype = ctypes.c_int

        lib.hfs4_tokenize_hashes.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32,
        ]
        lib.hfs4_tokenize_hashes.restype = ctypes.c_uint32

        lib.hfs4_torus_bind_edge.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int16)
        ]
        lib.hfs4_torus_bind_edge.restype = ctypes.c_int

        lib.hfs4_torus_unbind_object.argtypes = [
            ctypes.POINTER(ctypes.c_int16), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int16),
        ]
        lib.hfs4_torus_unbind_object.restype = ctypes.c_int

        lib.hfs4_torus_update_credit.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float,
        ]
        lib.hfs4_torus_update_credit.restype = None

        lib.hfs4_query_pages.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(Hfs4ScoreHit), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.hfs4_query_pages.restype = ctypes.c_int

    def sha256(self, data: bytes) -> bytes:
        out = ctypes.create_string_buffer(32)
        self.lib.hfs4_sha256(data, len(data), out)
        return out.raw

    def merkle_root(self, leaves: Sequence[bytes]) -> bytes:
        out = ctypes.create_string_buffer(32)
        blob = b"".join(leaves)
        rc = self.lib.hfs4_merkle_root(blob, len(leaves), out)
        if rc != 0:
            raise RuntimeError(f"hfs4_merkle_root failed rc={rc}")
        return out.raw

    def mint_cap(self, tid: int, epoch: int, root: bytes, nonce: bytes) -> bytes:
        out = ctypes.create_string_buffer(16)
        self.lib.hfs4_mint_cap(tid, epoch, root, nonce, out)
        return out.raw

    def verify_cap(
        self, req_tid: int, live_tid: int, req_epoch: int, live_epoch: int,
        root: bytes, nonce: bytes, presented_cap: bytes,
    ) -> int:
        return int(self.lib.hfs4_verify_cap(req_tid, live_tid, req_epoch, live_epoch, root, nonce, presented_cap))

    def verify_page_bytes(self, data: bytes, expected_sha: bytes) -> int:
        return int(self.lib.hfs4_verify_page_bytes(data, len(data), expected_sha))

    def encode_text(self, text: str) -> Tuple[int, ...]:
        raw = text.encode("utf-8", errors="ignore")
        arr = (ctypes.c_int16 * HFS4_TORUS_DIM)()
        rc = self.lib.hfs4_torus_encode_text(raw, len(raw), arr)
        if rc != 0:
            raise RuntimeError(f"hfs4_torus_encode_text rc={rc}")
        return tuple(int(arr[i]) for i in range(HFS4_TORUS_DIM))

    def similarity(self, a: Sequence[int], b: Sequence[int]) -> float:
        aa = (ctypes.c_int16 * HFS4_TORUS_DIM)(*a)
        bb = (ctypes.c_int16 * HFS4_TORUS_DIM)(*b)
        return float(self.lib.hfs4_torus_similarity(aa, bb))

    def encode_numeric_phases(
        self, vals: Any, bases: Optional[Sequence[int]] = None
    ) -> Tuple[int, ...]:
        """Native C11 multi-base phase-numeric encoder onto T^128 (zero text hashing!)."""
        seq = [vals] if isinstance(vals, (int, float)) else list(vals)
        nv = len(seq)
        v_arr = (ctypes.c_double * max(1, nv))(*[float(x) for x in seq]) if nv else None
        nb = len(bases) if bases else 0
        b_arr = (ctypes.c_uint32 * nb)(*[int(x) for x in bases]) if nb else None
        out = (ctypes.c_int16 * HFS4_TORUS_DIM)()
        rc = self.lib.hfs4_torus_encode_numeric_phases(v_arr, nv, b_arr, nb, out)
        if rc != 0:
            raise RuntimeError(f"hfs4_torus_encode_numeric_phases rc={rc}")
        return tuple(int(out[i]) for i in range(HFS4_TORUS_DIM))

    def encode_log_phases(self, vals: Sequence[float], scale: float = 1.0) -> Tuple[int, ...]:
        """Native C11 Riemann / L-function log-scale phase encoder onto T^128."""
        nv = len(vals)
        v_arr = (ctypes.c_double * max(1, nv))(*[float(x) for x in vals]) if nv else None
        out = (ctypes.c_int16 * HFS4_TORUS_DIM)()
        rc = self.lib.hfs4_torus_encode_log_phases(v_arr, nv, float(scale), out)
        if rc != 0:
            raise RuntimeError(f"hfs4_torus_encode_log_phases rc={rc}")
        return tuple(int(out[i]) for i in range(HFS4_TORUS_DIM))

    def tokenize_hashes(self, raw: bytes, max_toks: int = 1024) -> List[int]:
        """Call C11 hfs4_tokenize_hashes for exact token-hash extraction."""
        if not raw:
            return []
        buf = (ctypes.c_uint64 * max_toks)()
        nt = int(self.lib.hfs4_tokenize_hashes(raw, len(raw), buf, max_toks))
        return [int(buf[i]) for i in range(nt)]

    def batch_similarity(
        self, query_phase: Sequence[int], page_phases_flat: Any, n_pages: Optional[int] = None
    ) -> List[float]:
        """Single-call C11 LUT-accelerated batch torus similarity over n_pages."""
        if n_pages is None:
            seq = list(page_phases_flat)
            n_pages = len(seq)
            flat_h = array.array("h")
            for ph in seq:
                flat_h.extend(ph)
            page_phases_flat = (ctypes.c_int16 * (n_pages * HFS4_TORUS_DIM)).from_buffer(flat_h)
        qa = (ctypes.c_int16 * HFS4_TORUS_DIM)(*query_phase)
        out = (ctypes.c_float * max(1, n_pages))()
        rc = self.lib.hfs4_torus_batch_similarity(qa, page_phases_flat, n_pages, out)
        if rc != 0:
            raise RuntimeError(f"hfs4_torus_batch_similarity rc={rc}")
        return [float(out[i]) for i in range(n_pages)]

    def bind_edge(self, subj: str, rel: str, obj: str) -> Tuple[int, ...]:
        arr = (ctypes.c_int16 * HFS4_TORUS_DIM)()
        rc = self.lib.hfs4_torus_bind_edge(
            subj.encode("utf-8"), rel.encode("utf-8"), obj.encode("utf-8"), arr
        )
        if rc != 0:
            raise RuntimeError(f"hfs4_torus_bind_edge rc={rc}")
        return tuple(int(arr[i]) for i in range(HFS4_TORUS_DIM))

    def unbind_object(self, bound_q15: Sequence[int], subj: str, rel: str) -> Tuple[int, ...]:
        ba = (ctypes.c_int16 * HFS4_TORUS_DIM)(*bound_q15)
        out = (ctypes.c_int16 * HFS4_TORUS_DIM)()
        rc = self.lib.hfs4_torus_unbind_object(ba, subj.encode("utf-8"), rel.encode("utf-8"), out)
        if rc != 0:
            raise RuntimeError(f"hfs4_torus_unbind_object rc={rc}")
        return tuple(int(out[i]) for i in range(HFS4_TORUS_DIM))

    def update_credit(self, re_v: float, im_v: float, sc_v: float, win: bool, step: float = 0.85) -> Tuple[float, float, float]:
        cr = ctypes.c_float(re_v)
        ci = ctypes.c_float(im_v)
        cs = ctypes.c_float(sc_v)
        self.lib.hfs4_torus_update_credit(ctypes.byref(cr), ctypes.byref(ci), ctypes.byref(cs), 1 if win else 0, step)
        return float(cr.value), float(ci.value), float(cs.value)


def build_torus_v4_plugin(build_dir: Path = DEFAULT_BUILD_DIR) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "plugin_holo_torus_v4.so"
    hdr_path = V4_DIR / "include" / "catos_holo_v4.h"
    src_mtime = max(PLUGIN_SRC.stat().st_mtime, hdr_path.stat().st_mtime)
    if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
        return so_path
    cmd = ["gcc", *C_FLAGS, "-fPIC", "-shared", str(PLUGIN_SRC), "-lm", "-o", str(so_path)]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Failed compiling plugin_holo_torus_v4.so:\n{r.stderr}")
    return so_path


def _pad_bytes(s: str, n: int) -> bytes:
    b = s.encode("utf-8", errors="ignore")[: n - 1]
    return b + b"\x00" * (n - len(b))


def _unpad_bytes(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")


def chunk_file_with_headers(rel_path: str, text: str, max_lines: int = 36, max_chars: int = 1600) -> List[Tuple[int, int, str]]:
    """Split a file along logical line boundaries, embedding [FILE: ... | LINES: ...] on every page."""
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
    """Extract clean symbolic edges by file language (C #define in .c/.h, Python def/class in .py)."""
    edges: List[Tuple[str, str, str, int]] = []
    ext = Path(rel_path).suffix.lower()
    if ext in (".c", ".h", ".hpp"):
        for m in re.finditer(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s/*]+)", text, flags=re.MULTILINE):
            edges.append((m.group(1), "defines", m.group(2), page_id))
    elif ext == ".py":
        for m in re.finditer(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", text, flags=re.MULTILINE):
            edges.append((Path(rel_path).name, "declares", m.group(1), page_id))
    return edges[:16]


@dataclass
class PageRecord:
    page_id: int
    page_epoch: int
    valid_epoch: int
    tenant_id: int
    text_off: int
    text_bytes: int
    line_start: int
    line_end: int
    credit_re: float
    credit_im: float
    credit_score: float
    page_sha256: bytes
    phase_q15: Tuple[int, ...]
    rel_path: str


@dataclass
class EdgeRecord:
    page_id: int
    epoch: int
    bound_q15: Tuple[int, ...]
    subj: str
    rel: str
    obj: str


class HoloDriveV4:
    """Model-Independent ".holo" v4 Cognitive Drive with lazy mmap & Complex-Phase Torus index."""

    def __init__(
        self,
        plugin: TorusV4Plugin,
        path: Path,
        tenant_id: int,
        drive_epoch: int,
        merkle_root: bytes,
        pages: List[PageRecord],
        edges: List[EdgeRecord],
        episodes: List[Dict[str, Any]],
        model_slots: Dict[Tuple[str, str], bytes],
        pages_data_off: int,
        master_nonce: bytes,
        mm: Optional[mmap.mmap] = None,
        fp: Optional[Any] = None,
        in_memory_texts: Optional[List[bytes]] = None,
    ) -> None:
        self.plugin = plugin
        self.path = path
        self.tenant_id = tenant_id
        self.drive_epoch = drive_epoch
        self.merkle_root = merkle_root
        self.pages = pages
        self.edges = edges
        self.episodes = episodes
        self.model_slots = model_slots
        self.pages_data_off = pages_data_off
        self.master_nonce = master_nonce
        self._mm = mm
        self._fp = fp
        self._texts = in_memory_texts
        self._query_cache: Optional[Dict[str, Any]] = None
        self.cap_token = plugin.mint_cap(tenant_id, drive_epoch, merkle_root, master_nonce)

    def _invalidate_query_cache(self) -> None:
        self._query_cache = None

    def _ensure_query_cache(self) -> Dict[str, Any]:
        """Build & cache C-contiguous ctypes buffers once per epoch (10x+ faster HoloDriveV4.query!)."""
        n = len(self.pages)
        if self._query_cache is not None and self._query_cache["n"] == n and self._query_cache["epoch"] == self.drive_epoch:
            return self._query_cache
        flat_h = array.array("h")
        p_epochs = (ctypes.c_uint32 * n)()
        v_epochs = (ctypes.c_uint32 * n)()
        offs = (ctypes.c_uint64 * n)()
        lens = (ctypes.c_uint32 * n)()
        raw_chunks: List[bytes] = []
        valid_ids: List[int] = []
        inv_index: Dict[int, List[int]] = {}
        tok_buf = (ctypes.c_uint64 * 1024)()
        cursor = 0
        for i, rec in enumerate(self.pages):
            flat_h.extend(rec.phase_q15)
            p_epochs[i] = rec.page_epoch
            v_epochs[i] = rec.valid_epoch
            raw = self._raw_page_bytes(i)
            raw_chunks.append(raw)
            offs[i] = cursor
            lens[i] = len(raw)
            cursor += len(raw)
            if rec.page_epoch >= rec.valid_epoch:
                valid_ids.append(i)
                if raw:
                    nt = int(self.plugin.lib.hfs4_tokenize_hashes(raw, len(raw), tok_buf, 1024))
                    seen_p = set()
                    for ti in range(nt):
                        h = int(tok_buf[ti])
                        if h not in seen_p:
                            seen_p.add(h)
                            lst = inv_index.get(h)
                            if lst is None:
                                inv_index[h] = [i]
                            else:
                                lst.append(i)
        phases_flat = (ctypes.c_int16 * (n * HFS4_TORUS_DIM)).from_buffer(flat_h)
        concat_blob = b"".join(raw_chunks)
        # Pre-index defining edges by lowercase subject for O(1) lookup per query
        def_edges: List[Tuple[str, int]] = [
            (e.subj.lower(), e.page_id)
            for e in self.edges
            if e.rel in ("defines", "declares") and len(e.subj) >= 4
        ]
        self._query_cache = {
            "n": n,
            "epoch": self.drive_epoch,
            "flat_h_owner": flat_h,
            "phases_flat": phases_flat,
            "p_epochs": p_epochs,
            "v_epochs": v_epochs,
            "offs": offs,
            "lens": lens,
            "concat_blob": concat_blob,
            "credits_buf": (ctypes.c_float * n)(),
            "def_edges": def_edges,
            "valid_ids": valid_ids,
            "inv_index": inv_index,
        }
        return self._query_cache

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "HoloDriveV4":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _raw_page_bytes(self, pg: int) -> bytes:
        rec = self.pages[pg]
        if self._mm is not None:
            s = self.pages_data_off + rec.text_off
            return self._mm[s : s + rec.text_bytes]
        assert self._texts is not None
        return self._texts[pg]

    def read_page(self, pg: int, req_tid: Optional[int] = None, cap_token: Optional[bytes] = None) -> str:
        """Read & verify one page lazily from mmap (enforcing tenant cap, epoch guard & SHA-256!)."""
        tid = self.tenant_id if req_tid is None else req_tid
        cap = self.cap_token if cap_token is None else cap_token
        rc_cap = self.plugin.verify_cap(tid, self.tenant_id, self.drive_epoch, self.drive_epoch, self.merkle_root, self.master_nonce, cap)
        if rc_cap != HFS4_OK:
            raise PermissionError(f"HFS4 capability denied rc={rc_cap}")
        rec = self.pages[pg]
        if rec.page_epoch < rec.valid_epoch:
            raise PermissionError(f"HFS4 stale page epoch rc={HFS4_STALE_EPOCH_BLOCKED}")
        raw = self._raw_page_bytes(pg)
        if self.plugin.verify_page_bytes(raw, rec.page_sha256) != HFS4_OK:
            raise ValueError(f"HFS4 1-bit tamper detected on page {pg} rc={HFS4_TAMPER_DETECTED}")
        return raw.decode("utf-8", errors="ignore")

    def full_audit(self) -> Tuple[bool, int]:
        """Verify Merkle root AND every page's SHA-256 digest."""
        leaves = [p.page_sha256 for p in self.pages]
        if self.plugin.merkle_root(leaves) != self.merkle_root:
            return False, HFS4_TAMPER_DETECTED
        for pg, rec in enumerate(self.pages):
            if self.plugin.verify_page_bytes(self._raw_page_bytes(pg), rec.page_sha256) != HFS4_OK:
                return False, HFS4_TAMPER_DETECTED
        return True, HFS4_OK

    def check_capability(self, req_tid: int, cap_token: bytes, req_epoch: Optional[int] = None) -> int:
        ep = self.drive_epoch if req_epoch is None else req_epoch
        return self.plugin.verify_cap(req_tid, self.tenant_id, ep, self.drive_epoch, self.merkle_root, self.master_nonce, cap_token)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        mode: str = "hybrid",
        req_tid: Optional[int] = None,
        cap_token: Optional[bytes] = None,
    ) -> List[Dict[str, Any]]:
        tid = self.tenant_id if req_tid is None else req_tid
        cap = self.cap_token if cap_token is None else cap_token
        rc_cap = self.check_capability(tid, cap)
        if rc_cap != HFS4_OK:
            raise PermissionError(f"HFS4 query blocked rc={rc_cap}")

        n = len(self.pages)
        if n == 0:
            return []
        mode_i = {"hybrid": 0, "torus": 1, "idf": 2}[mode]
        qc = self._ensure_query_cache()
        credits = qc["credits_buf"]

        q_lower = query_text.lower()
        def_intent = any(w in q_lower for w in ("defin", "declar", "value", "constant", "header", "macro", "class", "function"))
        def_bonus_pgs = set()
        if def_intent:
            for subj_low, pid in qc["def_edges"]:
                if subj_low in q_lower:
                    def_bonus_pgs.add(pid)

        for i, rec in enumerate(self.pages):
            credits[i] = rec.credit_score + (0.65 if i in def_bonus_pgs else 0.0)

        q_raw = query_text.encode("utf-8", errors="ignore")
        k_use = min(top_k, n)
        valid_ids: List[int] = qc["valid_ids"]
        if not valid_ids:
            return []

        # Fast C11 LUT batch torus similarity (single ctypes call across all pages)
        if mode_i != 2:
            q_phase = self.plugin.encode_text(query_text)
            t_scores = self.plugin.batch_similarity(q_phase, qc["phases_flat"], n)
        else:
            t_scores = [0.0] * n

        # Fast inverted-index exact IDF matching C11 hfs4_query_pages bit-for-bit!
        idf_acc: Dict[int, float] = {}
        max_idf = 1e-6
        if mode_i != 1:
            raw_qtoks = self.plugin.tokenize_hashes(q_raw, 48)
            q_toks: List[int] = []
            seen_q = set()
            for h in raw_qtoks:
                if h not in seen_q:
                    seen_q.add(h)
                    q_toks.append(h)
            inv_index: Dict[int, List[int]] = qc["inv_index"]
            missing_w = math.log((float(n) + 1.5) / 0.5)
            for h in q_toks:
                postings = inv_index.get(h)
                if postings:
                    w = math.log((float(n) + 1.5) / (float(len(postings)) + 0.5))
                    max_idf += w
                    for pid in postings:
                        idf_acc[pid] = idf_acc.get(pid, 0.0) + w
                else:
                    max_idf += missing_w

        inv_max_idf = 1.0 / max_idf
        scored: List[Tuple[float, int, float, float, float]] = []
        pages = self.pages
        for pg in valid_ids:
            t_sc = t_scores[pg]
            i_norm = idf_acc.get(pg, 0.0) * inv_max_idf if mode_i != 1 else 0.0
            c_sc = pages[pg].credit_score + (0.65 if pg in def_bonus_pgs else 0.0)
            if mode_i == 1:
                tot = t_sc + 0.18 * c_sc
            elif mode_i == 2:
                tot = i_norm
            else:
                tot = 0.45 * t_sc + 0.85 * i_norm + 0.18 * c_sc
            scored.append((tot, -pg, t_sc, i_norm, c_sc))

        top_hits = heapq.nlargest(min(k_use, len(scored)), scored)
        results: List[Dict[str, Any]] = []
        for tot, neg_pg, t_sc, i_norm, c_sc in top_hits:
            pg = -neg_pg
            txt = self.read_page(pg, req_tid=tid, cap_token=cap)
            rec = self.pages[pg]
            results.append({
                "page_id": pg,
                "rel_path": rec.rel_path,
                "lines": [rec.line_start, rec.line_end],
                "epoch": rec.page_epoch,
                "total_score": round(float(tot), 5),
                "torus_score": round(float(t_sc), 5),
                "idf_score": round(float(i_norm), 5),
                "credit_score": round(float(c_sc), 5),
                "text": txt,
            })
        return results

    def query_c_direct(
        self,
        query_text: str,
        top_k: int = 5,
        mode: str = "hybrid",
        req_tid: Optional[int] = None,
        cap_token: Optional[bytes] = None,
    ) -> List[Dict[str, Any]]:
        """Direct full-scan C11 hfs4_query_pages path (reference verifier & benchmark baseline)."""
        tid = self.tenant_id if req_tid is None else req_tid
        cap = self.cap_token if cap_token is None else cap_token
        rc_cap = self.check_capability(tid, cap)
        if rc_cap != HFS4_OK:
            raise PermissionError(f"HFS4 query blocked rc={rc_cap}")
        n = len(self.pages)
        if n == 0:
            return []
        mode_i = {"hybrid": 0, "torus": 1, "idf": 2}[mode]
        qc = self._ensure_query_cache()
        credits = qc["credits_buf"]
        q_lower = query_text.lower()
        def_intent = any(w in q_lower for w in ("defin", "declar", "value", "constant", "header", "macro", "class", "function"))
        def_bonus_pgs = set()
        if def_intent:
            for subj_low, pid in qc["def_edges"]:
                if subj_low in q_lower:
                    def_bonus_pgs.add(pid)
        for i, rec in enumerate(self.pages):
            credits[i] = rec.credit_score + (0.65 if i in def_bonus_pgs else 0.0)
        q_raw = query_text.encode("utf-8", errors="ignore")
        k_use = min(top_k, n)
        hits_arr = (Hfs4ScoreHit * k_use)()
        n_out = ctypes.c_uint32(0)
        rc = self.plugin.lib.hfs4_query_pages(
            q_raw, len(q_raw), qc["phases_flat"], credits, qc["p_epochs"], qc["v_epochs"],
            qc["concat_blob"], qc["offs"], qc["lens"], n, mode_i, k_use, hits_arr, ctypes.byref(n_out),
        )
        if rc != HFS4_OK:
            raise RuntimeError(f"hfs4_query_pages failed rc={rc}")
        results: List[Dict[str, Any]] = []
        for idx in range(int(n_out.value)):
            h = hits_arr[idx]
            pg = int(h.page_id)
            txt = self.read_page(pg, req_tid=tid, cap_token=cap)
            rec = self.pages[pg]
            results.append({
                "page_id": pg,
                "rel_path": rec.rel_path,
                "lines": [rec.line_start, rec.line_end],
                "epoch": rec.page_epoch,
                "total_score": round(float(h.total_score), 5),
                "torus_score": round(float(h.torus_score), 5),
                "idf_score": round(float(h.idf_score), 5),
                "credit_score": round(float(h.credit_score), 5),
                "text": txt,
            })
        return results

    def add_relational_edge(self, subj: str, rel: str, obj: str, page_id: int) -> None:
        bound = self.plugin.bind_edge(subj, rel, obj)
        self.edges.append(EdgeRecord(page_id=page_id, epoch=self.drive_epoch, bound_q15=bound, subj=subj, rel=rel, obj=obj))

    def unbind_hop(self, subj: str, rel: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Complex-Phase Torus associative hop: unbind (subj, rel) across bound edges on T^128."""
        scored: List[Tuple[float, EdgeRecord]] = []
        for e in self.edges:
            rec_obj = self.plugin.unbind_object(e.bound_q15, subj, rel)
            cand_obj = self.plugin.encode_text(e.obj)
            sim = self.plugin.similarity(rec_obj, cand_obj)
            scored.append((sim, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        for sim, e in scored[:top_k]:
            out.append({"subj": e.subj, "rel": e.rel, "obj": e.obj, "page_id": e.page_id, "torus_sim": round(sim, 5)})
        return out

    def record_phase_feedback(self, page_id: int, verified_win: bool, step: float = 0.85) -> float:
        rec = self.pages[page_id]
        re_v, im_v, sc_v = self.plugin.update_credit(rec.credit_re, rec.credit_im, rec.credit_score, verified_win, step)
        rec.credit_re, rec.credit_im, rec.credit_score = re_v, im_v, sc_v
        return sc_v

    def append_verified_episode(self, episode: Dict[str, Any]) -> None:
        if not episode.get("verified", False):
            raise ValueError("Refusing to log unverified episode into .holo v4 verified ledger")
        ep = dict(episode)
        ep.setdefault("drive_epoch", self.drive_epoch)
        self.episodes.append(ep)

    def put_model_slot(self, model_id: str, kind: str, payload: bytes) -> None:
        self.model_slots[(model_id[:31], kind[:31])] = bytes(payload)

    def get_model_slot(self, model_id: str, kind: str) -> Optional[bytes]:
        return self.model_slots.get((model_id[:31], kind[:31]))

    def _materialize_texts(self) -> List[bytes]:
        if self._texts is not None:
            return list(self._texts)
        return [self._raw_page_bytes(i) for i in range(len(self.pages))]

    def patch_file(self, rel_path: str, new_text: str) -> Dict[str, Any]:
        """Live file-header-aware cold patch: replaces only pages of rel_path & bumps epochs."""
        t0 = time.perf_counter()
        texts = self._materialize_texts()
        old_indices = [i for i, p in enumerate(self.pages) if p.rel_path == rel_path]
        chunks = chunk_file_with_headers(rel_path, new_text)
        self.drive_epoch += 1
        new_ep = self.drive_epoch

        # Update existing slots in-place; mark leftover old slots stale via Anti-Ghost valid_epoch!
        patched_ids: List[int] = []
        stale_ids: List[int] = []
        for idx, (ls, le, body) in enumerate(chunks):
            raw = body.encode("utf-8", errors="ignore")
            sha = self.plugin.sha256(raw)
            ph = self.plugin.encode_text(body)
            if idx < len(old_indices):
                pg = old_indices[idx]
                rec = self.pages[pg]
                rec.page_epoch = new_ep
                rec.valid_epoch = new_ep
                rec.line_start = ls
                rec.line_end = le
                rec.text_bytes = len(raw)
                rec.page_sha256 = sha
                rec.phase_q15 = ph
                texts[pg] = raw
                patched_ids.append(pg)
            else:
                pg = len(self.pages)
                self.pages.append(PageRecord(
                    page_id=pg, page_epoch=new_ep, valid_epoch=new_ep, tenant_id=self.tenant_id,
                    text_off=0, text_bytes=len(raw), line_start=ls, line_end=le,
                    credit_re=0.0, credit_im=0.0, credit_score=0.0,
                    page_sha256=sha, phase_q15=ph, rel_path=rel_path,
                ))
                texts.append(raw)
                patched_ids.append(pg)

        for extra_pg in old_indices[len(chunks) :]:
            self.pages[extra_pg].valid_epoch = new_ep + 1  # Strictly blocks stale superseded page!
            stale_ids.append(extra_pg)

        # Refresh auto-edges for this file
        self.edges = [e for e in self.edges if e.page_id not in set(old_indices)]
        for pg in patched_ids:
            for s, r, o, pid in extract_auto_edges(rel_path, texts[pg].decode("utf-8", errors="ignore"), pg):
                self.add_relational_edge(s, r, o, pid)

        self._texts = texts
        self._invalidate_query_cache()
        self.save()
        return {
            "rel_path": rel_path,
            "new_drive_epoch": self.drive_epoch,
            "patched_pages": patched_ids,
            "stale_blocked_pages": stale_ids,
            "patch_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def save(self, out_path: Optional[Path] = None) -> Dict[str, Any]:
        """Atomically write the single binary 'HFS4' .holo v4 file (zero sidecar .bin files)."""
        t0 = time.perf_counter()
        target = self.path if out_path is None else out_path
        texts = self._materialize_texts()
        self._invalidate_query_cache()
        self.close()

        # Recompute offsets and binary Merkle root
        cursor = 0
        leaves: List[bytes] = []
        for i, rec in enumerate(self.pages):
            rec.text_off = cursor
            rec.text_bytes = len(texts[i])
            cursor += rec.text_bytes
            leaves.append(rec.page_sha256)
        self.merkle_root = self.plugin.merkle_root(leaves)
        self.cap_token = self.plugin.mint_cap(self.tenant_id, self.drive_epoch, self.merkle_root, self.master_nonce)

        pages_meta_off = HDR_SIZE
        pages_meta_blob = b"".join(
            struct.pack(
                PAGE_FMT,
                rec.page_id, rec.page_epoch, rec.valid_epoch, rec.tenant_id,
                rec.text_off, rec.text_bytes, rec.line_start, rec.line_end,
                rec.credit_re, rec.credit_im, rec.credit_score,
                rec.page_sha256, *rec.phase_q15, _pad_bytes(rec.rel_path, 128),
            )
            for rec in self.pages
        )
        pages_data_off = pages_meta_off + len(pages_meta_blob)
        pages_data_blob = b"".join(texts)

        edges_off = pages_data_off + len(pages_data_blob)
        edges_blob = b"".join(
            struct.pack(
                EDGE_FMT, e.page_id, e.epoch, *e.bound_q15,
                _pad_bytes(e.subj, 48), _pad_bytes(e.rel, 32), _pad_bytes(e.obj, 48),
            )
            for e in self.edges
        )

        episodes_off = edges_off + len(edges_blob)
        episodes_blob = ("\n".join(json.dumps(ep, sort_keys=True) for ep in self.episodes) + ("\n" if self.episodes else "")).encode("utf-8")

        slots_off = episodes_off + len(episodes_blob)
        slot_chunks: List[bytes] = []
        for (mid, kind), blob in sorted(self.model_slots.items()):
            s_sha = self.plugin.sha256(blob)
            slot_chunks.append(struct.pack(SLOT_HDR_FMT, _pad_bytes(mid, 32), _pad_bytes(kind, 32), len(blob), s_sha))
            slot_chunks.append(blob)
        slots_blob = b"".join(slot_chunks)

        total_bytes = slots_off + len(slots_blob)
        hdr = struct.pack(
            HDR_FMT,
            int.from_bytes(HFS4_MAGIC, "little"), HFS4_VERSION,
            self.tenant_id, self.drive_epoch, len(self.pages), HFS4_TORUS_DIM,
            len(self.edges), len(self.episodes), len(self.model_slots), 0,
            pages_meta_off, pages_data_off, edges_off, episodes_off, len(episodes_blob),
            slots_off, total_bytes, self.merkle_root, HFS4_BRIDGE_TAG,
        )

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("wb") as fp:
            fp.write(hdr)
            fp.write(pages_meta_blob)
            fp.write(pages_data_blob)
            fp.write(edges_blob)
            fp.write(episodes_blob)
            fp.write(slots_blob)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, target)
        self.path = target
        self.pages_data_off = pages_data_off

        # Re-open lazily via mmap so RAM stays low!
        fp = target.open("rb")
        self._fp = fp
        self._mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        self._texts = None
        return {
            "path": str(target),
            "bytes": total_bytes,
            "n_pages": len(self.pages),
            "n_edges": len(self.edges),
            "merkle_root": self.merkle_root.hex(),
            "save_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    @classmethod
    def from_directory(
        cls,
        root_dir: Path,
        out_path: Path,
        tenant_id: int = 1,
        master_nonce: Optional[bytes] = None,
        plugin: Optional[TorusV4Plugin] = None,
        max_files: int = 256,
    ) -> Tuple["HoloDriveV4", Dict[str, Any]]:
        t0 = time.perf_counter()
        pl = plugin if plugin is not None else TorusV4Plugin(build_torus_v4_plugin())
        nonce = secrets.token_bytes(16) if master_nonce is None else master_nonce
        pages: List[PageRecord] = []
        texts: List[bytes] = []
        edges: List[EdgeRecord] = []

        files: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(root_dir):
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
            rel = str(fp.relative_to(root_dir)).replace("\\", "/")
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for ls, le, body in chunk_file_with_headers(rel, txt):
                pg = len(pages)
                raw = body.encode("utf-8", errors="ignore")
                sha = pl.sha256(raw)
                ph = pl.encode_text(body)
                pages.append(PageRecord(
                    page_id=pg, page_epoch=1, valid_epoch=1, tenant_id=tenant_id,
                    text_off=0, text_bytes=len(raw), line_start=ls, line_end=le,
                    credit_re=0.0, credit_im=0.0, credit_score=0.0,
                    page_sha256=sha, phase_q15=ph, rel_path=rel,
                ))
                texts.append(raw)
                for s, r, o, pid in extract_auto_edges(rel, body, pg):
                    edges.append(EdgeRecord(page_id=pid, epoch=1, bound_q15=pl.bind_edge(s, r, o), subj=s, rel=r, obj=o))

        root = pl.merkle_root([p.page_sha256 for p in pages])
        drv = cls(
            plugin=pl, path=out_path, tenant_id=tenant_id, drive_epoch=1, merkle_root=root,
            pages=pages, edges=edges, episodes=[], model_slots={}, pages_data_off=0,
            master_nonce=nonce, in_memory_texts=texts,
        )
        sv = drv.save(out_path)
        sv["files_ingested"] = len(files)
        sv["total_ingest_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return drv, sv

    @classmethod
    def mount(
        cls,
        path: Path,
        master_nonce: Optional[bytes] = None,
        plugin: Optional[TorusV4Plugin] = None,
        full_audit: bool = False,
    ) -> Tuple["HoloDriveV4", Dict[str, Any]]:
        """Lazy mmap mount (<50 ms even on large repos) with Merkle root check & optional full audit."""
        t0 = time.perf_counter()
        pl = plugin if plugin is not None else TorusV4Plugin(build_torus_v4_plugin())
        nonce = secrets.token_bytes(16) if master_nonce is None else master_nonce
        fp = path.open("rb")
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if len(mm) < HDR_SIZE:
                raise ValueError(f"HFS4 file truncated rc={HFS4_TAMPER_DETECTED}")
            u = struct.unpack(HDR_FMT, mm[:HDR_SIZE])
            magic_u, ver, tid, epoch, n_pages, tdim, n_edges, n_ep, n_slots, _flags = u[:10]
            p_meta_off, p_data_off, e_off, ep_off, ep_bytes, sl_off, tot_b = u[10:17]
            m_root, btag = u[17], u[18]
            if (
                magic_u != int.from_bytes(HFS4_MAGIC, "little")
                or ver != HFS4_VERSION
                or tdim != HFS4_TORUS_DIM
                or tot_b != len(mm)
                or btag != HFS4_BRIDGE_TAG
            ):
                raise ValueError(f"HFS4 header tamper/mismatch rc={HFS4_TAMPER_DETECTED}")

            pages: List[PageRecord] = []
            leaves: List[bytes] = []
            cur = p_meta_off
            for _ in range(n_pages):
                pu = struct.unpack(PAGE_FMT, mm[cur : cur + PAGE_SIZE])
                cur += PAGE_SIZE
                sha = pu[11]
                ph = tuple(int(x) for x in pu[12 : 12 + HFS4_TORUS_DIM])
                rpath = _unpad_bytes(pu[12 + HFS4_TORUS_DIM])
                pages.append(PageRecord(
                    page_id=pu[0], page_epoch=pu[1], valid_epoch=pu[2], tenant_id=pu[3],
                    text_off=pu[4], text_bytes=pu[5], line_start=pu[6], line_end=pu[7],
                    credit_re=pu[8], credit_im=pu[9], credit_score=pu[10],
                    page_sha256=sha, phase_q15=ph, rel_path=rpath,
                ))
                leaves.append(sha)

            if pl.merkle_root(leaves) != m_root:
                raise ValueError(f"HFS4 Merkle root tamper detected rc={HFS4_TAMPER_DETECTED}")

            edges: List[EdgeRecord] = []
            ecur = e_off
            for _ in range(n_edges):
                eu = struct.unpack(EDGE_FMT, mm[ecur : ecur + EDGE_SIZE])
                ecur += EDGE_SIZE
                edges.append(EdgeRecord(
                    page_id=eu[0], epoch=eu[1], bound_q15=tuple(int(x) for x in eu[2 : 2 + HFS4_TORUS_DIM]),
                    subj=_unpad_bytes(eu[2 + HFS4_TORUS_DIM]),
                    rel=_unpad_bytes(eu[3 + HFS4_TORUS_DIM]),
                    obj=_unpad_bytes(eu[4 + HFS4_TORUS_DIM]),
                ))

            episodes: List[Dict[str, Any]] = []
            if ep_bytes > 0:
                ep_txt = mm[ep_off : ep_off + ep_bytes].decode("utf-8", errors="ignore")
                for ln in ep_txt.splitlines():
                    if ln.strip():
                        episodes.append(json.loads(ln))

            slots: Dict[Tuple[str, str], bytes] = {}
            scur = sl_off
            for _ in range(n_slots):
                mid_b, knd_b, sb, s_sha = struct.unpack(SLOT_HDR_FMT, mm[scur : scur + SLOT_HDR_SIZE])
                scur += SLOT_HDR_SIZE
                blob = mm[scur : scur + sb]
                scur += sb
                if pl.verify_page_bytes(blob, s_sha) != HFS4_OK:
                    raise ValueError(f"HFS4 model slot tamper detected rc={HFS4_TAMPER_DETECTED}")
                slots[(_unpad_bytes(mid_b), _unpad_bytes(knd_b))] = blob

            drv = cls(
                plugin=pl, path=path, tenant_id=tid, drive_epoch=epoch, merkle_root=m_root,
                pages=pages, edges=edges, episodes=episodes, model_slots=slots,
                pages_data_off=p_data_off, master_nonce=nonce, mm=mm, fp=fp,
            )
            if full_audit:
                ok, rc = drv.full_audit()
                if not ok:
                    raise ValueError(f"HFS4 full audit tamper detected rc={rc}")
            info = {
                "path": str(path),
                "bytes": len(mm),
                "tenant_id": tid,
                "drive_epoch": epoch,
                "n_pages": n_pages,
                "n_edges": n_edges,
                "n_episodes": len(episodes),
                "n_model_slots": len(slots),
                "merkle_root": m_root.hex(),
                "mount_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "lazy_mmap": True,
                "full_audit": full_audit,
            }
            return drv, info
        except Exception:
            mm.close()
            fp.close()
            raise
