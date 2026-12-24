"""phase_v5.py - Deterministic pure-NumPy variable-dim T^D phase & text chunking primitives for HFS5.

Pure stdlib + NumPy (zero PyTorch required). Supports arbitrary torus dimension D
(e.g. 64, 128, 256) and deterministic token hashing, file chunking, and auto-edge extraction.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np

TEXT_EXTS = {
    ".c", ".h", ".py", ".md", ".txt", ".lean", ".json", ".toml", ".yaml", ".yml", ".sh", ".rs", ".js", ".ts",
}
SKIP_DIRS = {".git", "__pycache__", ".venv", ".venv-linux", "node_modules", ".pytest_cache", "_tmp"}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,64}")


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
    return np.clip(np.round(phases * (32767.0 / math.pi)), -32767, 32767).astype(np.int16)


def bind_edge_phase_q15(subj: str, rel: str, obj: str, torus_dim: int = 128) -> np.ndarray:
    """Bind (subj, rel, obj) via additive phase composition on T^D."""
    ps = encode_text_phase_q15(subj, torus_dim).astype(np.float64) * (math.pi / 32767.0)
    pr = encode_text_phase_q15(rel, torus_dim).astype(np.float64) * (math.pi / 32767.0)
    po = encode_text_phase_q15(obj, torus_dim).astype(np.float64) * (math.pi / 32767.0)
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
    """Extract clean symbolic edges by language (C #define, Python def/class)."""
    edges: List[Tuple[str, str, str, int]] = []
    ext = Path(rel_path).suffix.lower()
    if ext in (".c", ".h", ".hpp"):
        for m in re.finditer(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s/*]+)", text, flags=re.MULTILINE):
            edges.append((m.group(1), "defines", m.group(2), page_id))
    elif ext == ".py":
        for m in re.finditer(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", text, flags=re.MULTILINE):
            edges.append((Path(rel_path).name, "declares", m.group(1), page_id))
    return edges[:16]
