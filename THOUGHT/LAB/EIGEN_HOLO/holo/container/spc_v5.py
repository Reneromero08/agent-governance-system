"""spc_v5.py - Phase 7: Native Semantic Pointer Compression (H(X) -> H(X|S)) inside HFS5.

Implements the Lab's formal conditional compression protocol (`PAPER_SPC.md` and
`FORMULA/_lib/spc/canon_symbol/`) directly on top of HFS5's Merkle-sealed
`super_root_sha256` codebook:
  - Turns marginal Shannon entropy H(X) into conditional entropy H(X|S) = H(X) - I(X;S)
    when sender and receiver share a cryptographically synchronized HFS5 codebook S.
  - Fail-closed codebook handshake (`E_CODEBOOK_MISMATCH`, rc=-12) prevents silent drift.
  - Deterministic `@H:<sha12>`, symbolic, and composite pointer grammar with chained
    cryptographic `TokenReceipt`s (ECR = 1.0, CDR, H(X), H(X|S), I(X;S), sigma^Df).
  - Extends H(X|S) beyond text to **Conditional Weight Delta Cartridges**
    (`pack_conditional_weight_delta` / `reconstruct_conditional_weight_delta`) and
    **Conditional Holographic Plates** (`pack_conditional_holo_plate`), transmitting
    unchanged tensors/tiles as 16-byte `@H:` pointers and changed weights as sparse or
    Zstd-compressed bitwise-XOR exact residuals (0-ULP, ECR = 1.0).
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .holo_v5 import HoloDriveV5
from .records_v5 import HoloIntegrityError
from .spec_v5 import (
    ALIGN_4K,
    ALIGN_64,
    BLOCK_CODEC_ZSTD,
    HFS5_TAMPER_DETECTED,
    canonical_json_bytes,
    resolve_compress_codec,
    sha256_hex,
)

SPC_SLOT_GROUP = "__hfs5_spc__"
_HASH_PTR_RE = re.compile(r"^@H:([0-9a-f]{12,64})(?:#([0-9]+))?$")
_COMP_PTR_RE = re.compile(r"^([A-Za-z0-9_@:-]+)([.:*!?&|])(.+)$")


class SpcCodebookMismatchError(HoloIntegrityError):
    """Fail-closed E_CODEBOOK_MISMATCH when sender/receiver HFS5 codebooks diverge."""

    def __init__(self, message: str) -> None:
        super().__init__(f"E_CODEBOOK_MISMATCH: {message}", rc=HFS5_TAMPER_DETECTED)


# ---------------------------------------------------------------------------
# 1. Pointer Grammar & Token Estimation Helpers
# ---------------------------------------------------------------------------

def parse_spc_pointer(ptr: str) -> Dict[str, Any]:
    """Parse an SPC pointer (`@H:<sha12>`, composite `base.op.qual`, or symbolic alias)."""
    s = str(ptr).strip()
    if not s:
        raise ValueError("Empty SPC pointer")
    m = _HASH_PTR_RE.match(s)
    if m:
        return {
            "kind": "HASH_PTR",
            "raw": s,
            "sha_prefix": m.group(1),
            "disambig": int(m.group(2)) if m.group(2) else None,
        }
    mc = _COMP_PTR_RE.match(s)
    if mc:
        return {
            "kind": "COMPOSITE_PTR",
            "raw": s,
            "base": mc.group(1),
            "operator": mc.group(2),
            "qualifier": mc.group(3),
        }
    return {"kind": "SYMBOL_PTR", "raw": s, "symbol": s}


def _estimate_tokens(text: str) -> int:
    """Deterministic zero-dependency token count proxy (~4 chars/token or word count)."""
    if not text:
        return 0
    words = len(re.findall(r"[A-Za-z0-9_@:#.-]+|[^\sA-Za-z0-9_]", text))
    return max(1, words)


def mint_token_receipt(
    operation: str,
    bytes_in: int,
    bytes_out: int,
    tokens_in: int,
    tokens_out: int,
    codebook_sha256: str,
    concept_units: Optional[int] = None,
    ecr: float = 1.0,
    parent_receipt_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """Emit a deterministic, hash-chained SPC TokenReceipt (`PAPER_SPC.md` section 2.2)."""
    is_decode = str(operation).endswith("decode") or str(operation).endswith("reconstruct")
    h_x_b = int(bytes_out) if is_decode else int(bytes_in)
    h_xs_b = int(bytes_in) if is_decode else int(bytes_out)
    i_xs_b = max(0, h_x_b - h_xs_b)
    h_x_t = int(tokens_out) if is_decode else int(tokens_in)
    h_xs_t = int(tokens_in) if is_decode else int(tokens_out)
    t_saved = max(0, h_x_t - h_xs_t)
    savings_pct = round(100.0 * (float(h_x_b - h_xs_b) / float(max(1, h_x_b))), 4)
    ratio = round(float(h_x_b) / float(max(1, h_xs_b)), 4)

    cu = int(concept_units) if concept_units is not None else max(1, h_xs_t)
    cdr = round(float(cu) / float(max(1, h_xs_t)), 4)
    # PAPER_SPC section 2.4: sigma = H(X)/N (scale factor >= 1), Df = log(N)/log(sigma) => sigma^Df = N
    sigma = float(max(1, h_x_t)) / float(max(1, cu))
    df = (math.log(float(cu)) / math.log(sigma)) if (cu > 1 and sigma > 1.0 + 1e-9) else 1.0

    body: Dict[str, Any] = {
        "schema": "hfs5.spc.token_receipt.v1",
        "operation": str(operation),
        "codebook_sha256": str(codebook_sha256),
        "parent_receipt_hash": parent_receipt_hash or ("0" * 64),
        "H_X_bytes": h_x_b,
        "H_X_given_S_bytes": h_xs_b,
        "I_XS_bytes": i_xs_b,
        "H_X_tokens": h_x_t,
        "H_X_given_S_tokens": h_xs_t,
        "tokens_saved": t_saved,
        "byte_compression_ratio": ratio,
        "byte_savings_pct": savings_pct,
        "ECR": round(float(ecr), 6),
        "concept_units": cu,
        "CDR": cdr,
        "sigma": round(sigma, 6),
        "Df": round(df, 6),
    }
    body["receipt_hash"] = sha256_hex(canonical_json_bytes(body))
    return body


# ---------------------------------------------------------------------------
# 2. HFS5 Synchronized Codebook & Fail-Closed Handshake
# ---------------------------------------------------------------------------

def build_spc_codebook(
    drv: HoloDriveV5,
    aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Index all pages, geometries, tensors, and slots in `drv` as `@H:<sha12>` SPC symbols."""
    symbols: Dict[str, Dict[str, Any]] = {}
    by_target: Dict[Tuple[str, str], str] = {}

    def _alloc_sym(sha_hex: str, kind: str, target_key: str, raw_len: int) -> str:
        base = f"@H:{sha_hex[:12]}"
        sym = base
        idx = 2
        while sym in symbols and (
            symbols[sym]["kind"] != kind or symbols[sym]["key"] != target_key
        ):
            sym = f"{base}#{idx}"
            idx += 1
        symbols[sym] = {
            "symbol": sym,
            "kind": kind,
            "key": target_key,
            "sha256": sha_hex,
            "raw_bytes": int(raw_len),
        }
        by_target[(kind, target_key)] = sym
        return sym

    total_raw_bytes = 0
    for p in drv.pages:
        if p.page_epoch < p.valid_epoch:
            continue
        _alloc_sym(p.text_ref.sha256, "page", f"{p.page_id}:{p.rel_path}", p.text_ref.raw_len)
        total_raw_bytes += int(p.text_ref.raw_len)

    for gid, gd in sorted(drv.geometries.items()):
        _alloc_sym(gd.block_ref.sha256, "geometry", gid, gd.block_ref.raw_len)
        total_raw_bytes += int(gd.block_ref.raw_len)

    for tname, td in sorted(drv.tensors.items()):
        if tname.startswith("__sys_index::"):
            continue
        _alloc_sym(td.block_ref.sha256, "tensor", tname, td.nbytes)
        total_raw_bytes += int(td.nbytes)

    for (mid, skind), sd in sorted(drv.slots.items()):
        if mid == SPC_SLOT_GROUP:
            continue
        _alloc_sym(sd.block_ref.sha256, "slot", f"{mid}::{skind}", sd.block_ref.raw_len)
        total_raw_bytes += int(sd.block_ref.raw_len)

    alias_map: Dict[str, str] = {}
    if aliases:
        for al, target_sym in sorted(aliases.items()):
            if target_sym not in symbols:
                raise KeyError(f"Alias '{al}' points to unknown symbol '{target_sym}'")
            alias_map[str(al)] = str(target_sym)

    cb_core = {
        "schema": "hfs5.spc.codebook.v1",
        "n_symbols": len(symbols),
        "total_addressed_raw_bytes": total_raw_bytes,
        "symbols": symbols,
        "aliases": alias_map,
    }
    cb_bytes = canonical_json_bytes(cb_core)
    cb_sha = sha256_hex(cb_bytes)
    cb_full = dict(cb_core)
    cb_full["codebook_sha256"] = cb_sha
    drv.put_slot(SPC_SLOT_GROUP, "codebook_json", canonical_json_bytes(cb_full), compress=True)
    return cb_full


def load_spc_codebook(drv: HoloDriveV5) -> Dict[str, Any]:
    raw = drv.get_slot(SPC_SLOT_GROUP, "codebook_json")
    if raw is None:
        raise SpcCodebookMismatchError("Drive contains no SPC codebook; call build_spc_codebook(drv) and commit()")
    cb = json.loads(raw.decode("ascii"))
    # Self-verify codebook_sha256 integrity
    core = {k: cb[k] for k in ("schema", "n_symbols", "total_addressed_raw_bytes", "symbols", "aliases")}
    if sha256_hex(canonical_json_bytes(core)) != cb.get("codebook_sha256"):
        raise SpcCodebookMismatchError("Embedded codebook_sha256 verification failed")
    return cb


def verify_spc_handshake(
    drv: HoloDriveV5,
    expected_codebook_sha256: str,
    expected_super_root_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed SPC codebook sync handshake (`E_CODEBOOK_MISMATCH` on any drift)."""
    cb = load_spc_codebook(drv)
    actual_cb = str(cb["codebook_sha256"])
    if actual_cb != str(expected_codebook_sha256):
        raise SpcCodebookMismatchError(
            f"codebook_sha256 mismatch: expected={expected_codebook_sha256[:16]} actual={actual_cb[:16]}"
        )
    actual_sr = drv.super_root.hex()
    if expected_super_root_sha256 is not None and actual_sr != str(expected_super_root_sha256):
        raise SpcCodebookMismatchError(
            f"super_root_sha256 mismatch: expected={expected_super_root_sha256[:16]} actual={actual_sr[:16]}"
        )
    return {
        "ok": True,
        "codebook_sha256": actual_cb,
        "super_root_sha256": actual_sr,
        "n_symbols": cb["n_symbols"],
    }


def spc_resolve_symbol(drv: HoloDriveV5, pointer: str, verify: bool = True) -> Tuple[bytes, Dict[str, Any]]:
    """Resolve an `@H:<sha12>` or alias pointer directly to exact verified bytes from `drv`."""
    cb = load_spc_codebook(drv)
    sym = str(pointer).strip()
    if sym in cb["aliases"]:
        sym = cb["aliases"][sym]
    if sym not in cb["symbols"]:
        raise KeyError(f"SPC pointer not found in codebook: {pointer}")
    entry = cb["symbols"][sym]
    kind = entry["kind"]
    key = entry["key"]

    if kind == "page":
        pid = int(key.split(":", 1)[0])
        raw = drv.read_page(pid).encode("utf-8")
    elif kind == "geometry":
        raw = drv._read_ref_bytes(drv.geometries[key].block_ref)
    elif kind == "tensor":
        arr = drv.get_tensor_numpy(key, verify=verify, zero_copy=True)
        raw = arr.tobytes(order="C")
    elif kind == "slot":
        mid, skind = key.split("::", 1)
        sraw = drv.get_slot(mid, skind)
        if sraw is None:
            raise KeyError(f"Missing slot for symbol {sym}: {key}")
        raw = sraw
    else:
        raise ValueError(f"Unsupported SPC symbol kind: {kind}")

    if verify and sha256_hex(raw) != entry["sha256"]:
        raise HoloIntegrityError(f"SPC resolved content SHA-256 mismatch for {sym}", rc=HFS5_TAMPER_DETECTED)
    return raw, entry


def spc_encode_pointers(
    drv: HoloDriveV5,
    symbols: Sequence[str],
    parent_receipt_hash: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Encode a list of codebook symbols into a compact H(X|S) packet + TokenReceipt."""
    cb = load_spc_codebook(drv)
    resolved_syms: List[str] = []
    full_bytes = 0
    full_tokens = 0
    for s in symbols:
        raw, entry = spc_resolve_symbol(drv, s, verify=True)
        resolved_syms.append(str(s))
        full_bytes += len(raw)
        if entry["kind"] in ("page", "geometry"):
            full_tokens += _estimate_tokens(raw.decode("utf-8", errors="ignore"))
        else:
            full_tokens += max(1, len(raw) // 4)

    packet = {
        "schema": "hfs5.spc.packet.v1",
        "codebook_sha256": cb["codebook_sha256"],
        "super_root_sha256": drv.super_root.hex(),
        "pointers": resolved_syms,
    }
    pkt_bytes = canonical_json_bytes(packet)
    ptr_tokens = len(resolved_syms)
    receipt = mint_token_receipt(
        operation="spc_encode",
        bytes_in=full_bytes,
        bytes_out=len(pkt_bytes),
        tokens_in=full_tokens,
        tokens_out=ptr_tokens,
        codebook_sha256=cb["codebook_sha256"],
        concept_units=len(resolved_syms),
        ecr=1.0,
        parent_receipt_hash=parent_receipt_hash,
    )
    return packet, receipt


def spc_decode_packet(
    drv: HoloDriveV5,
    packet: Dict[str, Any],
    verify_super_root: bool = True,
    parent_receipt_hash: Optional[str] = None,
) -> Tuple[List[Tuple[str, bytes, Dict[str, Any]]], Dict[str, Any]]:
    """Verify codebook handshake (fail-closed) and expand an H(X|S) pointer packet with ECR=1.0."""
    verify_spc_handshake(
        drv,
        expected_codebook_sha256=str(packet["codebook_sha256"]),
        expected_super_root_sha256=str(packet["super_root_sha256"]) if verify_super_root else None,
    )
    out: List[Tuple[str, bytes, Dict[str, Any]]] = []
    full_bytes = 0
    full_tokens = 0
    for s in packet["pointers"]:
        raw, entry = spc_resolve_symbol(drv, s, verify=True)
        out.append((str(s), raw, entry))
        full_bytes += len(raw)
        if entry["kind"] in ("page", "geometry"):
            full_tokens += _estimate_tokens(raw.decode("utf-8", errors="ignore"))
        else:
            full_tokens += max(1, len(raw) // 4)

    pkt_len = len(canonical_json_bytes(packet))
    receipt = mint_token_receipt(
        operation="spc_decode",
        bytes_in=pkt_len,
        bytes_out=full_bytes,
        tokens_in=len(packet["pointers"]),
        tokens_out=full_tokens,
        codebook_sha256=str(packet["codebook_sha256"]),
        concept_units=len(packet["pointers"]),
        ecr=1.0,
        parent_receipt_hash=parent_receipt_hash,
    )
    return out, receipt


# ---------------------------------------------------------------------------
# 3. Conditional Weight Delta Cartridges: H(W_new | W_base) -> Sparse/XOR Exact!
# ---------------------------------------------------------------------------

def pack_conditional_weight_delta(
    base_holo_path: Path,
    target_holo_path: Path,
    out_delta_holo: Path,
    sparse_threshold: float = 0.15,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Compress target model drive X conditioned on shared base drive S (H(X|S), ECR=1.0).

    - Unchanged tensors -> 16-byte `@H:<sha12>` symbolic pointer (0 weight bytes stored!)
    - Lightly modified tensors (< `sparse_threshold` fraction changed) -> Zstd-compressed
      sparse `(uint32 indices, raw value bytes)` exact delta!
    - Densely modified tensors -> Zstd-compressed bitwise-XOR exact residual (0-ULP)!
    - New tensors -> Zstd-compressed full payload.
    """
    t0 = time.perf_counter()
    p_base, p_tgt, p_out = Path(base_holo_path), Path(target_holo_path), Path(out_delta_holo)
    d_base, info_base = HoloDriveV5.mount(p_base, full_audit=True)
    try:
        d_tgt, info_tgt = HoloDriveV5.mount(p_tgt, full_audit=True)
    except Exception:
        d_base.close()
        raise

    try:
        use_codec = resolve_compress_codec(codec)
        d_out = HoloDriveV5.create(
            p_out,
            tenant_id=d_tgt.tenant_id,
            branch="conditional_delta",
            note="conditional H(X|S) weight delta init",
            compress_codec=use_codec,
        )
        try:
            entries: List[Dict[str, Any]] = []
            n_pointer = 0
            n_sparse = 0
            n_xor = 0
            n_full = 0
            raw_target_bytes = 0

            for tname in sorted(d_tgt.tensors.keys()):
                if tname.startswith("__sys_index::"):
                    continue
                td_t = d_tgt.tensors[tname]
                raw_target_bytes += int(td_t.nbytes)
                td_b = d_base.tensors.get(tname)

                if (
                    td_b is not None
                    and td_b.block_ref.sha256 == td_t.block_ref.sha256
                    and td_b.shape == td_t.shape
                    and td_b.dtype == td_t.dtype
                ):
                    n_pointer += 1
                    entries.append({
                        "name": tname,
                        "group": td_t.group,
                        "mode": "spc_pointer",
                        "symbol": f"@H:{td_b.block_ref.sha256[:12]}",
                        "sha256": td_t.block_ref.sha256,
                        "dtype": td_t.dtype,
                        "shape": list(td_t.shape),
                        "alignment": td_t.block_ref.alignment,
                    })
                    continue

                arr_t = d_tgt.get_tensor_numpy(tname, verify=True, zero_copy=False)
                if td_b is not None and td_b.shape == td_t.shape and td_b.dtype == td_t.dtype:
                    arr_b = d_base.get_tensor_numpy(tname, verify=True, zero_copy=False)
                    flat_t = np.ascontiguousarray(arr_t).ravel()
                    flat_b = np.ascontiguousarray(arr_b).ravel()
                    # Exact bitwise comparison (handles NaN / -0.0 cleanly!)
                    raw_t_u8 = np.frombuffer(flat_t.tobytes(order="C"), dtype=np.uint8)
                    raw_b_u8 = np.frombuffer(flat_b.tobytes(order="C"), dtype=np.uint8)
                    itemsize = flat_t.dtype.itemsize
                    elem_diff = np.any(
                        (raw_t_u8.reshape(-1, itemsize) != raw_b_u8.reshape(-1, itemsize)),
                        axis=1,
                    )
                    changed_idx = np.nonzero(elem_diff)[0].astype(np.uint32)
                    frac_changed = float(changed_idx.size) / float(max(1, flat_t.size))

                    if frac_changed <= float(sparse_threshold):
                        n_sparse += 1
                        changed_vals = np.ascontiguousarray(flat_t[changed_idx])
                        d_out.put_tensor(f"cond::{tname}::idx", changed_idx, group="cond_delta", compress=True, alignment=ALIGN_64)
                        d_out.put_tensor(f"cond::{tname}::val", changed_vals, group="cond_delta", compress=True, alignment=ALIGN_64)
                        entries.append({
                            "name": tname,
                            "group": td_t.group,
                            "mode": "sparse_delta",
                            "changed_elements": int(changed_idx.size),
                            "total_elements": int(flat_t.size),
                            "changed_pct": round(frac_changed * 100.0, 4),
                            "sha256": td_t.block_ref.sha256,
                            "dtype": td_t.dtype,
                            "shape": list(td_t.shape),
                            "alignment": td_t.block_ref.alignment,
                        })
                    else:
                        n_xor += 1
                        xor_u8 = np.bitwise_xor(raw_t_u8, raw_b_u8)
                        d_out.put_tensor(f"cond::{tname}::xor", xor_u8, group="cond_delta", compress=True, alignment=ALIGN_64)
                        entries.append({
                            "name": tname,
                            "group": td_t.group,
                            "mode": "xor_delta",
                            "changed_pct": round(frac_changed * 100.0, 4),
                            "sha256": td_t.block_ref.sha256,
                            "dtype": td_t.dtype,
                            "shape": list(td_t.shape),
                            "alignment": td_t.block_ref.alignment,
                        })
                else:
                    n_full += 1
                    d_out.put_tensor(f"cond::{tname}::full", arr_t, group="cond_delta", compress=True, alignment=ALIGN_64)
                    entries.append({
                        "name": tname,
                        "group": td_t.group,
                        "mode": "full",
                        "sha256": td_t.block_ref.sha256,
                        "dtype": td_t.dtype,
                        "shape": list(td_t.shape),
                        "alignment": td_t.block_ref.alignment,
                    })

            manifest = {
                "schema": "hfs5.spc.conditional_weight_delta.v1",
                "base_super_root_sha256": info_base["super_root_sha256"],
                "target_super_root_sha256": info_tgt["super_root_sha256"],
                "n_pointer": n_pointer,
                "n_sparse": n_sparse,
                "n_xor": n_xor,
                "n_full": n_full,
                "entries": entries,
            }
            d_out.put_slot(SPC_SLOT_GROUP, "cond_weight_manifest", canonical_json_bytes(manifest), compress=True)
            d_out.append_verified_episode({
                "verified": True,
                "event": "pack_conditional_weight_delta",
                "base_super_root_sha256": info_base["super_root_sha256"],
                "target_super_root_sha256": info_tgt["super_root_sha256"],
                "n_pointer": n_pointer,
                "n_sparse": n_sparse,
                "n_xor": n_xor,
                "n_full": n_full,
            })
            cinfo = d_out.commit(note="pack conditional H(W_new|W_base) delta")
        finally:
            d_out.close()

        delta_file_bytes = p_out.stat().st_size
        target_file_bytes = p_tgt.stat().st_size
        receipt = mint_token_receipt(
            operation="conditional_weight_pack",
            bytes_in=target_file_bytes,
            bytes_out=delta_file_bytes,
            tokens_in=max(1, target_file_bytes // 4),
            tokens_out=max(1, delta_file_bytes // 4),
            codebook_sha256=info_base["super_root_sha256"],
            concept_units=len(entries),
            ecr=1.0,
        )
        return {
            "ok": True,
            "out_delta_holo": str(p_out),
            "base_super_root_sha256": info_base["super_root_sha256"],
            "target_super_root_sha256": info_tgt["super_root_sha256"],
            "delta_super_root_sha256": cinfo["super_root_sha256"],
            "H_X_target_bytes": target_file_bytes,
            "H_X_given_S_delta_bytes": delta_file_bytes,
            "I_XS_shared_bytes": max(0, target_file_bytes - delta_file_bytes),
            "conditional_ratio": round(target_file_bytes / max(1, delta_file_bytes), 4),
            "savings_pct": round((1.0 - delta_file_bytes / max(1, target_file_bytes)) * 100.0, 2),
            "counts": {"pointer": n_pointer, "sparse": n_sparse, "xor": n_xor, "full": n_full},
            "receipt": receipt,
            "pack_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        d_base.close()
        d_tgt.close()


def reconstruct_conditional_weight_delta(
    base_holo_path: Path,
    delta_holo_path: Path,
    out_reconstructed_holo: Path,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Reconstruct exact target weights (ECR=1.0, 0-ULP) from base S + conditional delta X|S."""
    t0 = time.perf_counter()
    p_base, p_delta, p_out = Path(base_holo_path), Path(delta_holo_path), Path(out_reconstructed_holo)
    d_base, info_base = HoloDriveV5.mount(p_base, full_audit=True)
    try:
        d_delta, _ = HoloDriveV5.mount(p_delta, full_audit=True)
    except Exception:
        d_base.close()
        raise

    try:
        m_raw = d_delta.get_slot(SPC_SLOT_GROUP, "cond_weight_manifest")
        if m_raw is None:
            raise SpcCodebookMismatchError("Delta drive missing cond_weight_manifest slot")
        man = json.loads(m_raw.decode("ascii"))
        if info_base["super_root_sha256"] != man["base_super_root_sha256"]:
            raise SpcCodebookMismatchError(
                f"Base model super_root mismatch: expected={man['base_super_root_sha256'][:16]} "
                f"actual={info_base['super_root_sha256'][:16]}"
            )

        d_out = HoloDriveV5.create(
            p_out,
            tenant_id=d_base.tenant_id,
            branch="reconstructed_from_conditional",
            note="reconstruct exact target from H(W_new|W_base)",
            compress_codec=resolve_compress_codec(codec),
        )
        try:
            verified_tensors = 0
            for e in man["entries"]:
                tname = e["name"]
                mode = e["mode"]
                dt = np.dtype(e["dtype"])
                shape = tuple(int(x) for x in e["shape"])
                align = int(e.get("alignment", ALIGN_4K))

                if mode == "spc_pointer":
                    arr = d_base.get_tensor_numpy(tname, verify=True, zero_copy=False)
                elif mode == "sparse_delta":
                    arr = d_base.get_tensor_numpy(tname, verify=True, zero_copy=False).copy().ravel()
                    idx = d_delta.get_tensor_numpy(f"cond::{tname}::idx", verify=True, zero_copy=False)
                    val = d_delta.get_tensor_numpy(f"cond::{tname}::val", verify=True, zero_copy=False)
                    arr[idx] = val
                    arr = arr.reshape(shape)
                elif mode == "xor_delta":
                    arr_b = d_base.get_tensor_numpy(tname, verify=True, zero_copy=False)
                    xor_u8 = d_delta.get_tensor_numpy(f"cond::{tname}::xor", verify=True, zero_copy=False)
                    b_u8 = np.frombuffer(np.ascontiguousarray(arr_b).tobytes(order="C"), dtype=np.uint8)
                    rec_u8 = np.bitwise_xor(b_u8, xor_u8)
                    arr = np.frombuffer(rec_u8.tobytes(), dtype=dt).reshape(shape).copy()
                elif mode == "full":
                    arr = d_delta.get_tensor_numpy(f"cond::{tname}::full", verify=True, zero_copy=False)
                else:
                    raise ValueError(f"Unknown conditional weight mode: {mode}")

                # Fail-closed exact SHA-256 check on every reconstructed tensor (ECR = 1.0!)
                actual_sha = sha256_hex(np.ascontiguousarray(arr).tobytes(order="C"))
                if actual_sha != e["sha256"]:
                    raise HoloIntegrityError(
                        f"Conditional reconstruction SHA-256 mismatch on '{tname}'", rc=HFS5_TAMPER_DETECTED
                    )
                d_out.put_tensor(tname, arr, group=e["group"], compress=False, alignment=align)
                verified_tensors += 1

            cinfo = d_out.commit(note=f"reconstructed {verified_tensors} exact tensors from conditional delta")
        finally:
            d_out.close()
        return {
            "ok": True,
            "ECR": 1.0,
            "verified_exact_tensors": verified_tensors,
            "out_path": str(p_out),
            "super_root_sha256": cinfo["super_root_sha256"],
            "reconstruct_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        d_base.close()
        d_delta.close()


# ---------------------------------------------------------------------------
# 4. Conditional Holographic Plate Compression: H(Plate_X | Plate_S)
# ---------------------------------------------------------------------------

def pack_conditional_holo_plate(
    drv: HoloDriveV5,
    name: str,
    ref_plate_name: str,
    target_signal: np.ndarray,
    diffuser_seed: int = 20261224,
) -> Dict[str, Any]:
    """Store a complex holographic plate conditioned on an existing reference plate S in `drv`."""
    from .optics_v5 import _diffuser_phase

    ref_group = f"holo_plate::{ref_plate_name}"
    ref_raw = drv.get_slot(ref_group, "codec_meta")
    if ref_raw is None:
        raise KeyError(f"Reference holographic plate '{ref_plate_name}' not found")
    ref_meta = json.loads(ref_raw.decode("ascii"))
    ref_plate = drv.get_tensor_numpy(f"{ref_group}::plate", verify=True, zero_copy=True)
    ref_shape = tuple(int(x) for x in ref_meta["shape"])
    arr = np.asarray(target_signal)
    if arr.shape != ref_shape:
        raise ValueError(f"Target shape {arr.shape} != reference plate shape {ref_shape}")

    diff = _diffuser_phase(ref_shape, int(ref_meta["diffuser_seed"]))
    sig_c = arr.astype(np.complex64, copy=False)
    tgt_plate = (
        np.fft.fft2(sig_c * diff, norm="ortho") if sig_c.ndim == 2 else np.fft.fft(sig_c * diff, norm="ortho")
    ).astype(np.complex64)

    # Bitwise XOR over raw complex64 bytes guarantees 0-ULP exact conditional plate recovery!
    t_u8 = np.frombuffer(np.ascontiguousarray(tgt_plate).tobytes(order="C"), dtype=np.uint8)
    r_u8 = np.frombuffer(np.ascontiguousarray(ref_plate).tobytes(order="C"), dtype=np.uint8)
    delta_xor = np.bitwise_xor(t_u8, r_u8)

    group = f"holo_cond_plate::{name}"
    desc = drv.put_tensor(f"{group}::delta_xor", delta_xor, group=group, compress=True, alignment=ALIGN_64)
    meta = {
        "codec": "holo_conditional_plate_v7",
        "name": str(name),
        "ref_plate_name": str(ref_plate_name),
        "ref_plate_sha256": drv.tensors[f"{ref_group}::plate"].block_ref.sha256,
        "target_plate_sha256": sha256_hex(t_u8.tobytes()),
        "shape": list(ref_shape),
        "is_complex": bool(np.iscomplexobj(arr)),
        "diffuser_seed": int(ref_meta["diffuser_seed"]),
        "raw_plate_bytes": int(t_u8.size),
        "stored_delta_bytes": int(desc.block_ref.stored_len),
    }
    drv.put_slot(group, "codec_meta", canonical_json_bytes(meta), compress=True)
    return meta


def illuminate_conditional_holo_plate(
    drv: HoloDriveV5,
    name: str,
    aperture_fraction: float = 1.0,
    verify: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reconstruct and illuminate a conditional holographic plate from reference S + delta X|S."""
    from .optics_v5 import _diffuser_phase

    group = f"holo_cond_plate::{name}"
    m_raw = drv.get_slot(group, "codec_meta")
    if m_raw is None:
        raise KeyError(f"Conditional holographic plate '{name}' not found")
    meta = json.loads(m_raw.decode("ascii"))
    ref_group = f"holo_plate::{meta['ref_plate_name']}"
    ref_plate = drv.get_tensor_numpy(f"{ref_group}::plate", verify=verify, zero_copy=True)
    if drv.tensors[f"{ref_group}::plate"].block_ref.sha256 != meta["ref_plate_sha256"]:
        raise SpcCodebookMismatchError(f"Reference plate '{meta['ref_plate_name']}' SHA changed")

    delta_xor = drv.get_tensor_numpy(f"{group}::delta_xor", verify=verify, zero_copy=False)
    r_u8 = np.frombuffer(np.ascontiguousarray(ref_plate).tobytes(order="C"), dtype=np.uint8)
    rec_u8 = np.bitwise_xor(r_u8, delta_xor)
    if verify and sha256_hex(rec_u8.tobytes()) != meta["target_plate_sha256"]:
        raise HoloIntegrityError(f"Conditional plate '{name}' SHA-256 mismatch", rc=HFS5_TAMPER_DETECTED)

    shape = tuple(int(x) for x in meta["shape"])
    plate = np.frombuffer(rec_u8.tobytes(), dtype=np.complex64).reshape(shape).copy()
    frac = float(max(0.05, min(1.0, aperture_fraction)))
    if frac < 0.999999:
        flat = plate.ravel()
        keep = max(1, int(round(frac * flat.size)))
        masked = np.zeros_like(flat)
        masked[:keep] = flat[:keep] * np.complex64(float(flat.size) / float(keep))
        plate = masked.reshape(shape)

    diff = _diffuser_phase(shape, int(meta["diffuser_seed"]))
    rec_c = (np.fft.ifft2(plate, norm="ortho") if len(shape) == 2 else np.fft.ifft(plate, norm="ortho")) * np.conj(diff)
    rec = rec_c.astype(np.complex64) if meta["is_complex"] else np.real(rec_c).astype(np.float32)
    return rec, {
        "name": name,
        "ref_plate_name": meta["ref_plate_name"],
        "aperture_fraction": round(frac, 4),
        "exact_plate_sha_match": True,
    }


# ---------------------------------------------------------------------------
# 5. Phase 8 Pillar 3A: Live Multi-Agent Merkle-Diff SPC Auto-Sync
# ---------------------------------------------------------------------------

def spc_diff_codebooks(
    src_codebook: Dict[str, Any],
    dst_codebook: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare two SPC codebooks and compute the exact missing Merkle subset for auto-sync."""
    src_set = {
        (v["kind"], v["key"], v["sha256"]): sym
        for sym, v in src_codebook.get("symbols", {}).items()
    }
    dst_set = {
        (v["kind"], v["key"], v["sha256"]): sym
        for sym, v in dst_codebook.get("symbols", {}).items()
    }
    missing_in_dst = [src_set[k] for k in sorted(src_set.keys()) if k not in dst_set]
    missing_in_src = [dst_set[k] for k in sorted(dst_set.keys()) if k not in src_set]
    shared = [src_set[k] for k in sorted(src_set.keys()) if k in dst_set]
    return {
        "in_sync": (len(missing_in_dst) == 0 and len(missing_in_src) == 0),
        "src_codebook_sha256": src_codebook.get("codebook_sha256", ""),
        "dst_codebook_sha256": dst_codebook.get("codebook_sha256", ""),
        "n_shared": len(shared),
        "n_missing_in_dst": len(missing_in_dst),
        "n_missing_in_src": len(missing_in_src),
        "missing_in_dst": missing_in_dst,
        "missing_in_src": missing_in_src,
    }


def spc_build_sync_patch(
    src_drv: HoloDriveV5,
    dst_codebook: Dict[str, Any],
    out_patch_holo: Path,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Pack ONLY the missing SPC symbols (src \\ dst) into a minimal Merkle-sealed Zstd sync patch."""
    t0 = time.perf_counter()
    src_cb = load_spc_codebook(src_drv)
    diff = spc_diff_codebooks(src_cb, dst_codebook)

    p_out = Path(out_patch_holo).resolve()
    p_out.parent.mkdir(parents=True, exist_ok=True)
    patch_drv = HoloDriveV5.create(
        p_out,
        tenant_id=src_drv.tenant_id,
        branch="spc_sync_patch",
        note="SPC Merkle-diff sync patch",
        compress_codec=resolve_compress_codec(codec),
    )
    try:
        items: List[Dict[str, Any]] = []
        raw_patch_bytes = 0
        for sym in diff["missing_in_dst"]:
            entry = src_cb["symbols"][sym]
            kind = entry["kind"]
            key = entry["key"]
            if kind == "page":
                pid = int(key.split(":", 1)[0])
                rec = src_drv.pages[pid]
                txt = src_drv.read_page(pid)
                raw_b = txt.encode("utf-8")
                patch_drv.add_page(
                    rec.rel_path,
                    txt,
                    line_start=rec.line_start,
                    line_end=rec.line_end,
                    torus_dim=rec.phase_dim,
                    credit_re=rec.credit_re,
                    credit_im=rec.credit_im,
                )
                raw_patch_bytes += len(raw_b)
                items.append({"kind": "page", "rel_path": rec.rel_path, "sha256": entry["sha256"]})
            elif kind == "geometry":
                gdesc = src_drv.geometries[key]
                raw_b = src_drv._read_ref_bytes(gdesc.block_ref)
                patch_drv.add_geometry(key, json.loads(raw_b.decode("utf-8")), raw_bytes=raw_b)
                raw_patch_bytes += len(raw_b)
                items.append({"kind": "geometry", "geo_id": key, "sha256": entry["sha256"]})
            elif kind == "tensor":
                tdesc = src_drv.tensors[key]
                arr = src_drv.get_tensor_numpy(key, verify=True, zero_copy=False)
                patch_drv.put_tensor(
                    key,
                    arr,
                    group=tdesc.group,
                    compress=True,
                    alignment=ALIGN_64,
                    meta=dict(tdesc.meta),
                )
                raw_patch_bytes += int(tdesc.nbytes)
                items.append({
                    "kind": "tensor",
                    "name": key,
                    "group": tdesc.group,
                    "orig_alignment": tdesc.block_ref.alignment,
                    "orig_codec": tdesc.block_ref.codec,
                    "sha256": entry["sha256"],
                })
            elif kind == "slot":
                mid, skind = key.split("::", 1)
                raw_b = src_drv.get_slot(mid, skind)
                if raw_b is not None:
                    patch_drv.put_slot(mid, skind, raw_b, compress=True)
                    raw_patch_bytes += len(raw_b)
                    items.append({"kind": "slot", "model_id": mid, "slot_kind": skind, "sha256": entry["sha256"]})

        manifest = {
            "schema": "hfs5.spc.sync_patch.v1",
            "src_codebook_sha256": src_cb["codebook_sha256"],
            "dst_base_codebook_sha256": dst_codebook.get("codebook_sha256", ""),
            "n_items": len(items),
            "items": items,
        }
        patch_drv.put_slot(SPC_SLOT_GROUP, "sync_patch_manifest", canonical_json_bytes(manifest), compress=True)
        cinfo = patch_drv.commit(note=f"SPC sync patch ({len(items)} items)")
    finally:
        patch_drv.close()

    return {
        "ok": True,
        "patch_path": str(p_out),
        "patch_file_bytes": int(p_out.stat().st_size),
        "raw_missing_bytes": raw_patch_bytes,
        "n_items": len(items),
        "n_shared_skipped": diff["n_shared"],
        "patch_super_root_sha256": cinfo["super_root_sha256"],
        "sync_build_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def spc_apply_sync_patch(
    dst_drv: HoloDriveV5,
    patch_holo_path: Path,
) -> Dict[str, Any]:
    """Verify and apply an SPC Merkle-diff sync patch to `dst_drv`, then rebuild its codebook."""
    t0 = time.perf_counter()
    p_patch = Path(patch_holo_path).resolve()
    pdrv, _ = HoloDriveV5.mount(p_patch, full_audit=True)
    try:
        m_raw = pdrv.get_slot(SPC_SLOT_GROUP, "sync_patch_manifest")
        if m_raw is None:
            raise SpcCodebookMismatchError("Patch drive missing sync_patch_manifest")
        man = json.loads(m_raw.decode("ascii"))
        applied = {"page": 0, "geometry": 0, "tensor": 0, "slot": 0}

        # Map pages by (rel_path, sha256)
        patch_pages = {(pg.rel_path, pg.text_ref.sha256): pg for pg in pdrv.pages}
        for item in man["items"]:
            kind = item["kind"]
            exp_sha = item["sha256"]
            if kind == "page":
                pg = patch_pages[(item["rel_path"], exp_sha)]
                txt = pdrv.read_page(pg.page_id)
                if sha256_hex(txt.encode("utf-8")) != exp_sha:
                    raise HoloIntegrityError("Sync patch page SHA mismatch", rc=HFS5_TAMPER_DETECTED)
                dst_drv.add_page(
                    pg.rel_path,
                    txt,
                    line_start=pg.line_start,
                    line_end=pg.line_end,
                    torus_dim=pg.phase_dim,
                    credit_re=pg.credit_re,
                    credit_im=pg.credit_im,
                )
                applied["page"] += 1
            elif kind == "geometry":
                gid = item["geo_id"]
                raw_b = pdrv._read_ref_bytes(pdrv.geometries[gid].block_ref)
                if sha256_hex(raw_b) != exp_sha:
                    raise HoloIntegrityError("Sync patch geometry SHA mismatch", rc=HFS5_TAMPER_DETECTED)
                dst_drv.add_geometry(gid, json.loads(raw_b.decode("utf-8")), raw_bytes=raw_b)
                applied["geometry"] += 1
            elif kind == "tensor":
                tname = item["name"]
                tdesc = pdrv.tensors[tname]
                arr = pdrv.get_tensor_numpy(tname, verify=True, zero_copy=False)
                if sha256_hex(np.ascontiguousarray(arr).tobytes(order="C")) != exp_sha:
                    raise HoloIntegrityError("Sync patch tensor SHA mismatch", rc=HFS5_TAMPER_DETECTED)
                dst_drv.put_tensor(
                    tname,
                    arr,
                    group=item["group"],
                    compress=(int(item.get("orig_codec", 0)) != 0),
                    alignment=int(item.get("orig_alignment", ALIGN_4K)),
                    meta=dict(tdesc.meta),
                )
                applied["tensor"] += 1
            elif kind == "slot":
                mid, skind = item["model_id"], item["slot_kind"]
                raw_b = pdrv.get_slot(mid, skind)
                if raw_b is None or sha256_hex(raw_b) != exp_sha:
                    raise HoloIntegrityError("Sync patch slot SHA mismatch", rc=HFS5_TAMPER_DETECTED)
                dst_drv.put_slot(mid, skind, raw_b, compress=True)
                applied["slot"] += 1

        new_cb = build_spc_codebook(dst_drv)
        cinfo = dst_drv.commit(note=f"apply SPC sync patch ({man['n_items']} items)")
        return {
            "ok": True,
            "applied": applied,
            "new_codebook_sha256": new_cb["codebook_sha256"],
            "new_super_root_sha256": cinfo["super_root_sha256"],
            "n_symbols": new_cb["n_symbols"],
            "apply_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        pdrv.close()


# ---------------------------------------------------------------------------
# 6. Phase 8 Pillar 3B: Conditional Paged KV-Cache Checkpoints H(KV_t | KV_anchor)
# ---------------------------------------------------------------------------

def put_conditional_kv_page(
    drv: HoloDriveV5,
    session_id: str,
    page_id: int,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    anchor_page_id: Optional[int] = None,
    sparse_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Store an attention (K, V) cache page in HFS5 conditioned on an anchor KV page (ECR = 1.0)."""
    k_arr = np.ascontiguousarray(k_cache)
    v_arr = np.ascontiguousarray(v_cache)
    group = f"kv_cache::{session_id}"
    prefix = f"{group}::p{int(page_id)}"
    k_sha = sha256_hex(k_arr.tobytes(order="C"))
    v_sha = sha256_hex(v_arr.tobytes(order="C"))
    raw_bytes = int(k_arr.nbytes + v_arr.nbytes)

    def _store_one(tag: str, arr: np.ndarray, anchor_arr: Optional[np.ndarray]) -> Tuple[str, int]:
        if anchor_arr is None or anchor_arr.shape != arr.shape or anchor_arr.dtype != arr.dtype:
            td = drv.put_tensor(f"{prefix}::{tag}::full", arr, group=group, compress=True, alignment=ALIGN_64)
            return "full", int(td.block_ref.stored_len)
        a_u8 = np.frombuffer(arr.tobytes(order="C"), dtype=np.uint8)
        b_u8 = np.frombuffer(np.ascontiguousarray(anchor_arr).tobytes(order="C"), dtype=np.uint8)
        if np.array_equal(a_u8, b_u8):
            return "spc_pointer", 0
        itemsize = arr.dtype.itemsize
        diff_mask = np.any(a_u8.reshape(-1, itemsize) != b_u8.reshape(-1, itemsize), axis=1)
        idx = np.nonzero(diff_mask)[0].astype(np.uint32)
        if float(idx.size) / float(max(1, arr.size)) <= float(sparse_threshold):
            vals = np.ascontiguousarray(arr.ravel()[idx])
            td_i = drv.put_tensor(f"{prefix}::{tag}::idx", idx, group=group, compress=True, alignment=ALIGN_64)
            td_v = drv.put_tensor(f"{prefix}::{tag}::val", vals, group=group, compress=True, alignment=ALIGN_64)
            return "sparse_delta", int(td_i.block_ref.stored_len + td_v.block_ref.stored_len)
        xor_u8 = np.bitwise_xor(a_u8, b_u8)
        td_x = drv.put_tensor(f"{prefix}::{tag}::xor", xor_u8, group=group, compress=True, alignment=ALIGN_64)
        return "xor_delta", int(td_x.block_ref.stored_len)

    anchor_k: Optional[np.ndarray] = None
    anchor_v: Optional[np.ndarray] = None
    if anchor_page_id is not None:
        anchor_k, anchor_v, _ = get_conditional_kv_page(drv, session_id, int(anchor_page_id), verify=True)

    k_mode, k_stored = _store_one("K", k_arr, anchor_k)
    v_mode, v_stored = _store_one("V", v_arr, anchor_v)
    stored_bytes = k_stored + v_stored

    meta = {
        "schema": "hfs5.kv_page.v1",
        "session_id": str(session_id),
        "page_id": int(page_id),
        "anchor_page_id": int(anchor_page_id) if anchor_page_id is not None else None,
        "K": {"mode": k_mode, "dtype": k_arr.dtype.str, "shape": list(k_arr.shape), "sha256": k_sha, "stored_bytes": k_stored},
        "V": {"mode": v_mode, "dtype": v_arr.dtype.str, "shape": list(v_arr.shape), "sha256": v_sha, "stored_bytes": v_stored},
        "raw_bytes": raw_bytes,
        "stored_bytes": stored_bytes,
        "conditional_ratio": round(float(raw_bytes) / float(max(1, stored_bytes)), 4),
    }
    drv.put_slot(group, f"p{int(page_id)}_meta", canonical_json_bytes(meta), compress=True)
    return meta


def get_conditional_kv_page(
    drv: HoloDriveV5,
    session_id: str,
    page_id: int,
    verify: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fault in and verify an exact (ECR=1.0) conditional KV-cache page from HFS5."""
    group = f"kv_cache::{session_id}"
    raw_m = drv.get_slot(group, f"p{int(page_id)}_meta")
    if raw_m is None:
        raise KeyError(f"KV-cache page {session_id}:{page_id} not found")
    meta = json.loads(raw_m.decode("ascii"))
    prefix = f"{group}::p{int(page_id)}"

    anchor_k: Optional[np.ndarray] = None
    anchor_v: Optional[np.ndarray] = None
    if meta["anchor_page_id"] is not None:
        anchor_k, anchor_v, _ = get_conditional_kv_page(drv, session_id, int(meta["anchor_page_id"]), verify=verify)

    def _load_one(tag: str, info: Dict[str, Any], anchor_arr: Optional[np.ndarray]) -> np.ndarray:
        mode = info["mode"]
        dt = np.dtype(info["dtype"])
        shape = tuple(int(x) for x in info["shape"])
        if mode == "full":
            arr = drv.get_tensor_numpy(f"{prefix}::{tag}::full", verify=verify, zero_copy=False)
        elif mode == "spc_pointer":
            if anchor_arr is None:
                raise HoloIntegrityError(f"KV page {page_id} missing anchor for spc_pointer")
            arr = anchor_arr.copy()
        elif mode == "sparse_delta":
            if anchor_arr is None:
                raise HoloIntegrityError(f"KV page {page_id} missing anchor for sparse_delta")
            flat = anchor_arr.copy().ravel()
            idx = drv.get_tensor_numpy(f"{prefix}::{tag}::idx", verify=verify, zero_copy=False)
            val = drv.get_tensor_numpy(f"{prefix}::{tag}::val", verify=verify, zero_copy=False)
            flat[idx] = val
            arr = flat.reshape(shape)
        elif mode == "xor_delta":
            if anchor_arr is None:
                raise HoloIntegrityError(f"KV page {page_id} missing anchor for xor_delta")
            b_u8 = np.frombuffer(np.ascontiguousarray(anchor_arr).tobytes(order="C"), dtype=np.uint8)
            xor_u8 = drv.get_tensor_numpy(f"{prefix}::{tag}::xor", verify=verify, zero_copy=False)
            rec_u8 = np.bitwise_xor(b_u8, xor_u8)
            arr = np.frombuffer(rec_u8.tobytes(), dtype=dt).reshape(shape).copy()
        else:
            raise ValueError(f"Unknown KV page mode: {mode}")

        if verify and sha256_hex(np.ascontiguousarray(arr).tobytes(order="C")) != info["sha256"]:
            raise HoloIntegrityError(f"KV-cache page {session_id}:{page_id}:{tag} SHA mismatch", rc=HFS5_TAMPER_DETECTED)
        return arr

    k_rec = _load_one("K", meta["K"], anchor_k)
    v_rec = _load_one("V", meta["V"], anchor_v)
    return k_rec, v_rec, meta
