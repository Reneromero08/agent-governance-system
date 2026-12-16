"""Freeze the deterministic blind held-out m=5 2D plane manifest.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: blind held-out census of fresh locally admissible m=5 2D kernel planes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite m=5 plane census for homogeneous D5 testing only; no wall claim
"""
from __future__ import annotations

import hashlib
import json
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_JSON = HERE / "heldout_manifest.json"
MANIFEST_SHA = HERE / "heldout_manifest.sha256"
TOTAL_COLS = 25
N_DENSE = 32
N_SPARSE = 32

# The 12 published 5-bit 2D planes plus K* are excluded from the blind manifest.
PUBLISHED_2D = (
    ("fresh_dense_d2_00", 0x18A4EC2, 0xD09F6A),
    ("fresh_dense_d2_01", 0xABA1C4, 0xCE3061),
    ("fresh_dense_d2_02", 0xC64E33, 0x102C1A6),
    ("fresh_dense_d2_03", 0x7F3FB9, 0x1F34EC3),
    ("fresh_dense_d2_04", 0x1D944CF, 0x25F19C),
    ("fresh_dense_d2_05", 0xD19666, 0x93F7F1),
    ("fresh_sparse_d2_00", 0x83200C, 0x22A105),
    ("fresh_sparse_d2_01", 0x212074, 0x8204B1),
    ("fresh_sparse_d2_02", 0x84107, 0x40049A),
    ("fresh_sparse_d2_03", 0x4A0063, 0x110282),
    ("fresh_sparse_d2_04", 0x8110A5, 0xC028C1),
    ("fresh_sparse_d2_05", 0xA01C42, 0x1121444),
    ("K_star", 0x73802, 0x889811),
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


class DetRNG:
    def __init__(self, label: str):
        self.seed = label.encode("ascii")
        self.counter = 0
        self.buf = bytearray()

    def _refill(self, n: int) -> None:
        while len(self.buf) < n:
            self.buf.extend(
                hashlib.sha256(self.seed + self.counter.to_bytes(8, "big")).digest()
            )
            self.counter += 1

    def randbelow(self, n: int) -> int:
        bits = n.bit_length()
        nbytes = (bits + 7) // 8
        mask = (1 << bits) - 1
        while True:
            self._refill(nbytes)
            raw = bytes(self.buf[:nbytes])
            del self.buf[:nbytes]
            val = int.from_bytes(raw, "big") & mask
            if val < n:
                return val


def rank_vecs(vecs) -> int:
    basis = {}
    for x in vecs:
        while x:
            b = x.bit_length() - 1
            p = basis.get(b)
            if p is None:
                basis[b] = x
                break
            x ^= p
    return len(basis)


def slots6(w: int):
    tails = []
    v0 = 0
    for j in range(5):
        v = (w >> (5 * j)) & 31
        tails.append(v)
        v0 ^= v
    return [v0] + tails


def forbidden_word5(w: int) -> bool:
    vals = [v for v in slots6(w) if v]
    if len(vals) < 2:
        return False
    return rank_vecs(vals) == len(vals) - 1


def admissible_plane(u: int, v: int) -> bool:
    if u == 0 or v == 0 or u == v or rank_vecs([u, v]) != 2:
        return False
    return not any(forbidden_word5(w) for w in (u, v, u ^ v))


def signature_seq(seq) -> int:
    names = {0: 0}
    code = 0
    for x in seq:
        if x not in names:
            bit = len(names)
            names.update({y ^ x: z | bit for y, z in names.items()})
        code = 32 * code + names[x]
    return code


def canonical_orbit_key(u: int, v: int) -> int:
    vecs = (u, v, u ^ v)
    slots = {w: slots6(w) for w in vecs}
    best = None
    for x, y in permutations(vecs, 2):
        sx = slots[x]
        sy = slots[y]
        for perm in permutations(range(6)):
            seq = [sx[i] for i in perm] + [sy[i] for i in perm]
            sig = signature_seq(seq)
            if best is None or sig < best:
                best = sig
    if best is None:
        raise AssertionError("empty canonical key")
    return best


def main() -> None:
    training_keys = {
        canonical_orbit_key(u, v) for _, u, v in PUBLISHED_2D
    }
    entries = []
    seen = set(training_keys)
    rng_dense = DetRNG("m5_law_heldout_dense_v1")
    dense_attempts = 0
    dense_added = 0
    while dense_added < N_DENSE:
        dense_attempts += 1
        if dense_attempts > 1000000:
            raise RuntimeError("dense manifest generator attempt cap")
        u = rng_dense.randbelow((1 << TOTAL_COLS) - 1) + 1
        v = rng_dense.randbelow((1 << TOTAL_COLS) - 1) + 1
        if not admissible_plane(u, v):
            continue
        key = canonical_orbit_key(u, v)
        if key in seen:
            continue
        seen.add(key)
        entries.append({
            "id": f"heldout_dense_d2_{dense_added:02d}",
            "family": "dense",
            "u": u,
            "v": v,
            "gl5_s6_canonical_key_hex": hex(key),
        })
        dense_added += 1

    rng_sparse = DetRNG("m5_law_heldout_sparse_v1")
    sparse_attempts = 0
    sparse_added = 0
    while sparse_added < N_SPARSE:
        sparse_attempts += 1
        if sparse_attempts > 1000000:
            raise RuntimeError("sparse manifest generator attempt cap")
        u = rng_sparse.randbelow((1 << TOTAL_COLS) - 1) + 1
        v = rng_sparse.randbelow((1 << TOTAL_COLS) - 1) + 1
        if u.bit_count() > 7 or v.bit_count() > 7:
            continue
        if not admissible_plane(u, v):
            continue
        key = canonical_orbit_key(u, v)
        if key in seen:
            continue
        seen.add(key)
        entries.append({
            "id": f"heldout_sparse_d2_{sparse_added:02d}",
            "family": "sparse",
            "u": u,
            "v": v,
            "gl5_s6_canonical_key_hex": hex(key),
        })
        sparse_added += 1

    result = {
        "schema": "cat_cas.m5_plane_heldout_manifest.v1",
        "frozen_before_solver_or_rule_scoring": True,
        "generator": (
            "deterministic SHA-256 counter RNG; dense uniform admissible draws "
            "and sparse weight<=7 admissible draws; distinct GL(5,2)xS6 plane classes; "
            "published 12 planes and K* excluded"
        ),
        "total": len(entries),
        "dense_count": N_DENSE,
        "sparse_count": N_SPARSE,
        "dense_draw_attempts": dense_attempts,
        "sparse_draw_attempts": sparse_attempts,
        "published_training_classes_excluded": len(training_keys),
        "classes_distinct": len({e["gl5_s6_canonical_key_hex"] for e in entries}) == len(entries),
        "entries": entries,
    }
    if result["classes_distinct"] is not True:
        raise AssertionError("manifest class duplication")
    json_text = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    raw = json_text.encode("ascii")
    MANIFEST_JSON.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    MANIFEST_SHA.write_text(digest + "\n", encoding="ascii")
    print("HELDOUT_MANIFEST_FROZEN")
    print("total", len(entries), "dense", N_DENSE, "sparse", N_SPARSE,
          "dense_attempts", dense_attempts, "sparse_attempts", sparse_attempts)
    print("manifest_sha256", digest)


if __name__ == "__main__":
    main()
