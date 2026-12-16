"""I1..I5 -> I6/I7 global-gluing strike on the peeled C-Wall 3 readout system.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: C-Wall 3 I1..I5 -> I6/I7 global dual-gluing census and motif compilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite peeled m=4 readout systems, finite m=5 homogeneous layer; no wall crossing
REPRO: python3 -B -W error active/c_wall_2_multitape/catalytic_2026/i6_gluing_strike.py
CONSTRUCTION INPUTS:
  - Verified anchors Ten.lean, A10_QUAD30_FLOOR, A11, s11_pure_i6_all9_zero_s11,
    B_4*, W_{4,11}, M5_S14_I7_COLS read read-only from peer CAT_CAS files.
  - Deterministic fresh gauge-fixed I5-free generator (s=10 symmetry orbit draws,
    s=11 fresh greedy zero-obstruction kernel draws) and exact C99 GF(2) solver.
  - Frozen train/held-out split manifest committed before dual-proof inspection.
VERIFICATION INPUTS:
  - Python exact verification of every SAT readout table (all 16*2^s states),
    every UNSAT dual proof (LHS xor = 0, RHS xor = 1), and every minimised core.
  - Sound Hamming-ball dual detectors with radii selected from train cores only;
    human-supplied homogeneous degree-m template evaluated without fitting;
    local-only, corrupted-proof and verifier-boundary negative controls;
    symmetry-lift checks and finite held-out precision/recall/false-kill scoring.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATCAS = HERE.parents[2]
LABROOT = HERE.parents[3]
PEER = HERE.parents[1] / "birth_of_a_compass"
TEN_LEAN = PEER / "self_expanding_compass" / "learning_from_contradictions" / "Ten.lean"
SCRATCH = CATCAS / "experiments" / "_scratch" / "i6_strike"
RESULT_JSON = HERE / "i6_gluing_results.json"
C_SOURCE = HERE / "i6_exact_solver.c"

# Anchor matrices copied verbatim from the audited peer anchors.
A10_QUAD30_FLOOR = [
    [1, 2, 4, 8],
    [16, 32, 64, 128],
    [532, 34, 304, 425],
    [661, 772, 69, 136],
]
A11_I6 = [
    [1, 2, 4, 8],
    [16, 32, 64, 128],
    [17, 34, 1146, 1525],
    [1835, 786, 68, 143],
]
PURE_I6 = [
    [1, 2, 4, 8],
    [16, 32, 64, 128],
    [1071, 1008, 926, 1086],
    [1360, 162, 363, 40],
]
B4_STAR = [
    [1, 2, 4, 8],
    [16, 32, 64, 128],
    [17, 910, 575, 1075],
    [638, 34, 1254, 822],
]
W4_11 = [
    [1, 2, 4, 8],
    [16, 32, 64, 128],
    [1595, 835, 267, 238],
    [255, 1119, 1490, 558],
]
M5_S14_I7 = [
    [1, 2, 4, 8, 16],
    [32, 64, 128, 256, 512],
    [1024, 2048, 4096, 8192, 7931],
    [13422, 2508, 8460, 4290, 11515],
    [33, 462, 12552, 132, 12816],
]
ANCHOR_KEYS = {
    "A10_QUAD30_FLOOR", "A11", "PURE_I6", "B4_STAR", "W4_11", "TEN"
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


PEER_SOURCE_ROWS = {
    "A10_QUAD30_FLOOR": ("neon_compass_aids/knowability_bridge/compass_holo_b5_qemu_stack.py", "A10_QUAD30_FLOOR", False),
    "A11": ("neon_compass_aids/knowability_bridge/compass_holo_b5_qemu_stack.py", "A11_I6_COUNTEREXAMPLE", False),
    "B4_STAR": ("neon_compass_aids/knowability_bridge/compass_holo_b5_qemu_stack.py", "B4_STAR_S11", False),
    "PURE_I6": ("neon_compass_aids/knowability_bridge/compass_wave36c1_cwall3_nonlinear_t4_strike.py", "s11_pure_i6", True),
    "W4_11": ("neon_compass_aids/knowability_bridge/compass_wave36c1_cwall3_nonlinear_t4_strike.py", "w4_11", True),
    "I7_M5_S14": ("neon_compass_aids/knowability_bridge/compass_wall3_all_m_and_i7.py", "M5_S14_I7_COLS", False),
}


def attach_peer_source_provenance(name: str, As, entry: dict) -> None:
    relpath, var_name, uses_a1_a2 = PEER_SOURCE_ROWS[name]
    path = PEER / relpath
    text = path.read_text(encoding="utf-8")
    match = re.search(r"\b" + re.escape(var_name) + r"\b[^\n=]*=\s*\[", text)
    if match is None:
        raise AssertionError("anchor assignment not found in peer source: " + name)
    start_br = match.end() - 1
    depth = 0
    end = None
    for pos in range(start_br, len(text)):
        if text[pos] == "[":
            depth += 1
        elif text[pos] == "]":
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
    if end is None:
        raise AssertionError("unbalanced anchor assignment block: " + name)
    block_norm = " ".join(text[match.start():end].split())
    norm = " ".join(text.split())
    rows = ["[" + ", ".join(str(x) for x in row) + "]" for row in As]
    required = rows[2:] if uses_a1_a2 else rows
    found = all(r in block_norm for r in required)
    if uses_a1_a2:
        found = found and "[A1, A2" in block_norm
        found = found and ("A1 = [1, 2, 4, 8]" in norm) and ("A2 = [16, 32, 64, 128]" in norm)
    if not found:
        raise AssertionError("anchor rows not found in peer source block: " + name)
    entry["peer_source_file"] = relpath
    entry["peer_source_sha256"] = sha256_bytes(path.read_bytes())
    entry["peer_source_rows_found"] = found


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("ascii"))


def ascii_only(path: Path) -> bool:
    raw = path.read_bytes()
    return all(b < 128 for b in raw)


class DetRNG:
    """Deterministic SHA-256 counter RNG; no dependence on Python random."""

    def __init__(self, label: str):
        self.seed = label.encode("ascii")
        self.counter = 0
        self.buffer = bytearray()

    def _refill(self, n: int) -> None:
        while len(self.buffer) < n:
            block = hashlib.sha256(
                self.seed + self.counter.to_bytes(8, "big")
            ).digest()
            self.counter += 1
            self.buffer.extend(block)

    def randbelow(self, n: int) -> int:
        if n <= 0:
            raise ValueError("randbelow requires n > 0")
        bits = n.bit_length()
        nbytes = (bits + 7) // 8
        mask = (1 << bits) - 1
        while True:
            self._refill(nbytes)
            raw = bytes(self.buffer[:nbytes])
            del self.buffer[:nbytes]
            val = int.from_bytes(raw, "big") & mask
            if val < n:
                return val

    def choice(self, seq):
        return seq[self.randbelow(len(seq))]

    def shuffle(self, seq) -> None:
        for i in range(len(seq) - 1, 0, -1):
            j = self.randbelow(i + 1)
            seq[i], seq[j] = seq[j], seq[i]


def apply_cols(cols, v: int) -> int:
    out = 0
    for j, c in enumerate(cols):
        if (v >> j) & 1:
            out ^= c
    return out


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


def rref_basis(vecs):
    basis = {}
    for x in vecs:
        while x:
            b = x.bit_length() - 1
            p = basis.get(b)
            if p is None:
                for k in list(basis.keys()):
                    if (basis[k] >> b) & 1:
                        basis[k] ^= x
                basis[b] = x
                break
            x ^= p
    return [basis[b] for b in sorted(basis.keys(), reverse=True)]


def nullspace_rows(rows, ncols: int):
    """Basis of {x in F_2^ncols : dot(row, x) = 0 for all row}."""
    piv = {}
    for row in rows:
        x = row
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = x
                break
            x ^= p
    rref = {}
    for b in sorted(piv.keys()):
        x = piv[b]
        for b2 in sorted(rref.keys()):
            if (x >> b2) & 1:
                x ^= rref[b2]
        rref[b] = x
    piv_set = set(rref.keys())
    free = [c for c in range(ncols) if c not in piv_set]
    out = []
    for fc in free:
        v = 1 << fc
        for b, row in rref.items():
            if (row >> fc) & 1:
                v |= 1 << b
        out.append(v)
    return out


def kernel_basis_from_tuple(As):
    cols = []
    for A in As:
        cols.extend(A)
    piv = {}
    ker = []
    for idx, val in enumerate(cols):
        comb = 1 << idx
        x = val
        while x:
            b = x.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = (x, comb)
                break
            px, pc = p
            x ^= px
            comb ^= pc
        else:
            ker.append(comb)
    return rref_basis(ker)


def parts_of_word(w: int, m: int = 4):
    tails = []
    v0 = 0
    for j in range(m):
        v = (w >> (m * j)) & ((1 << m) - 1)
        tails.append(v)
        v0 ^= v
    return [v0] + tails


def forbidden_word(w: int, m: int = 4) -> bool:
    vals = [v for v in parts_of_word(w, m) if v]
    if len(vals) < 2:
        return False
    return rank_vecs(vals) == len(vals) - 1


def build_forbidden_table(m: int = 4) -> bytearray:
    size = 1 << (m * m)
    table = bytearray(size)
    for w in range(1, size):
        if forbidden_word(w, m):
            table[w] = 1
    return table


FORBIDDEN = build_forbidden_table(4)


def kernel_word_summary(kernel_basis, forbidden_table, m: int = 4):
    words = [0]
    for v in kernel_basis:
        words = words + [x ^ v for x in words]
    by_support = Counter()
    total_forb = 0
    for w in words[1:]:
        if forbidden_table[w]:
            total_forb += 1
            by_support[len([v for v in parts_of_word(w, m) if v])] += 1
    return {
        "dim": len(kernel_basis),
        "nonzero_words": len(words) - 1,
        "forbidden_words": total_forb,
        "forbidden_by_support": {str(k): v for k, v in sorted(by_support.items())},
        "i5_free": total_forb == 0,
    }


def i5_free_tuple(As, m: int = 4, s: int = 11) -> bool:
    k = kernel_basis_from_tuple(As)
    return len(k) == m * m - s and kernel_word_summary(k, FORBIDDEN, m)["i5_free"]


def tuple_from_kernel(K, s: int):
    """Gauge-fix a 16-bit-word kernel K to A1=bits0..3, A2=bits4..7."""
    dual = nullspace_rows(K, 16)
    if len(dual) != s:
        raise ValueError("dual dimension mismatch")
    # solve rows with low8 restriction equal to 1<<i for i=0..7
    piv = {}
    for idx, d in enumerate(dual):
        v = d & 255
        comb = 1 << idx
        while v:
            b = v.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = (v, comb)
                break
            pv, pc = p
            v ^= pv
            comb ^= pc
    if len(piv) != 8:
        raise ValueError("low 8 rows not independent")

    def combine(mask: int) -> int:
        out = 0
        for i, d in enumerate(dual):
            if (mask >> i) & 1:
                out ^= d
        return out

    rows8 = []
    for i in range(8):
        v = 1 << i
        comb = 0
        while v:
            b = v.bit_length() - 1
            pv, pc = piv[b]
            v ^= pv
            comb ^= pc
        row = combine(comb)
        if (row & 255) != (1 << i):
            raise ValueError("row8 solve")
        rows8.append(row)
    # nullspace of the low8 map on the s dual coordinates
    low_rows = []
    for bit in range(8):
        rm = 0
        for i, d in enumerate(dual):
            if (d >> bit) & 1:
                rm |= 1 << i
        low_rows.append(rm)
    null_masks = nullspace_rows(low_rows, s)
    if len(null_masks) != s - 8:
        raise ValueError("bottom dimension")
    bottom = rref_basis([combine(mask) for mask in null_masks])
    if len(bottom) != s - 8:
        raise ValueError("bottom basis")
    rows = rows8 + bottom
    cols = []
    for c in range(16):
        v = 0
        for r, row in enumerate(rows):
            if (row >> c) & 1:
                v |= 1 << r
        cols.append(v)
    As = [cols[0:4], cols[4:8], cols[8:12], cols[12:16]]
    if As[0] != [1, 2, 4, 8] or As[1] != [16, 32, 64, 128]:
        raise ValueError("gauge fix failed")
    return As


def _act_gl4(v: int, cols) -> int:
    return apply_cols(cols, v)


def _pack_parts(parts) -> int:
    w = 0
    for j in range(4):
        w |= parts[j + 1] << (4 * j)
    return w


def _unpack_parts(w: int):
    tail = [(w >> (4 * j)) & 15 for j in range(4)]
    return [tail[0] ^ tail[1] ^ tail[2] ^ tail[3]] + tail


def transform_kernel_word(w: int, gl4_cols, perm) -> int:
    parts = _unpack_parts(w)
    parts = [_act_gl4(v, gl4_cols) for v in parts]
    q = [parts[perm[i]] for i in range(5)]
    return _pack_parts(q)


def random_gl4(rng: DetRNG):
    while True:
        cols = [rng.randbelow(15) + 1 for _ in range(4)]
        if rank_vecs(cols) == 4:
            return cols


def compile_solver() -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    exe = SCRATCH / "i6_exact_solver"
    subprocess.run(
        ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
         str(C_SOURCE), "-o", str(exe)],
        check=True,
        capture_output=True,
        text=True,
    )
    return exe


def run_c_solver(exe: Path, mode: str, s: int, As, R=None, proof=False, sol=False):
    args = [str(exe), mode]
    if mode == "ball":
        args.append(str(R))
    args.append(str(s))
    for A in As:
        for c in A:
            args.append(str(c))
    if proof:
        args.append("proof")
    if sol:
        args.append("sol")
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError("solver failed: " + proc.stderr)
    text = proc.stdout
    sat = None
    rank = None
    verified = False
    vars_n = None
    tables = None
    proof_points = None
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("SAT "):
            sat = True
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "rank":
                        rank = int(v)
                    elif k == "verified":
                        verified = (v == "1")
                    elif k == "vars":
                        vars_n = int(v)
        elif line.startswith("UNSAT "):
            sat = False
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "rank":
                        rank = int(v)
        elif line.startswith("PROOF "):
            n = int(line.split()[1])
            proof_points = []
            for _ in range(n):
                idx += 1
                parts = lines[idx].split()
                if parts[0] != "P":
                    raise ValueError("bad proof line")
                proof_points.append((int(parts[1]), int(parts[2])))
        elif line.startswith("TABLES "):
            tables = line.split()[1:]
        idx += 1
    if sat is None:
        raise RuntimeError("no solver result: " + text[:200])
    return {
        "sat": sat,
        "rank": rank,
        "verified": verified,
        "vars": vars_n,
        "tables": tables,
        "proof_points": proof_points,
    }


def mat_mul_cols(A, v: int) -> int:
    return apply_cols(A, v)


def verify_reduced_proof(As, s: int, pts, max_radius=None) -> bool:
    N = 1 << s
    shifts = [[mat_mul_cols(A, x) for x in range(16)] for A in As]
    var_parity = 0
    rhs = 0
    seen = set()
    for x, r in pts:
        if not (1 <= x <= 15 and 0 <= r < N):
            return False
        if (x, r) in seen:
            return False
        seen.add((x, r))
        if max_radius is not None and r.bit_count() > max_radius:
            return False
        for j in range(4):
            off = j * N
            var_parity ^= 1 << (off + r)
            var_parity ^= 1 << (off + (r ^ shifts[j][x]))
        if x == 15:
            rhs ^= 1
    return var_parity == 0 and rhs == 1


def table_hex_to_bits(h: str, N: int):
    raw = bytes.fromhex(h)
    if len(raw) != N // 8:
        raise ValueError("table length")
    out = [0] * N
    for b, byte in enumerate(raw):
        for bit in range(8):
            if (byte >> bit) & 1:
                out[b * 8 + bit] = 1
    return out


def verify_sat_tables(As, s: int, hex_tables) -> int:
    if hex_tables is None or len(hex_tables) != 4:
        return 10 ** 9
    N = 1 << s
    f = [table_hex_to_bits(h, N) for h in hex_tables]
    f0 = [f[0][r] ^ f[1][r] ^ f[2][r] ^ f[3][r] for r in range(N)]
    shifts = [[mat_mul_cols(A, x) for x in range(16)] for A in As]
    errors = 0
    for x in range(16):
        want = 1 if x == 15 else 0
        sh = [shifts[j][x] for j in range(4)]
        for r in range(N):
            acc = f0[r]
            for j in range(4):
                acc ^= f[j][r ^ sh[j]]
            if acc != want:
                errors += 1
    return errors


def proof_minimality(As, s: int, pts):
    N = 1 << s
    shifts = [[mat_mul_cols(A, x) for x in range(16)] for A in As]
    rows = []
    for x, r in pts:
        mask = 0
        for j in range(4):
            off = j * N
            mask ^= 1 << (off + r)
            mask ^= 1 << (off + (r ^ shifts[j][x]))
        rows.append(mask)
    rank = rank_vecs(rows)
    return {
        "size": len(rows),
        "rank": rank,
        "nullity": len(rows) - rank,
        "inclusion_minimal": len(rows) - rank == 1,
    }


def proof_digest(pts) -> str:
    text = "\n".join(f"{x} {r}" for x, r in sorted(pts)) + "\n"
    return sha256_text(text)


def audit_local_m4(As):
    """Local obstruction counters matching Wave 36C1's audit definitions."""
    L = [[mat_mul_cols(A, c) for c in range(16)] for A in As]
    counts = {
        "B1": 0, "A2": 0, "B2": 0, "A3": 0, "B3": 0,
        "A4": 0, "B4": 0, "C1_3eq": 0, "C2_pair22": 0,
    }
    for j in range(4):
        for c in range(1, 16):
            if L[j][c] == 0:
                counts["B1"] += 1
    for i in range(4):
        for j in range(i + 1, 4):
            for ci in range(1, 16):
                vi = L[i][ci]
                for cj in range(1, 16):
                    if vi == L[j][cj]:
                        if ci == cj:
                            counts["A2"] += 1
                        else:
                            counts["B2"] += 1
    for i, j, k in combinations(range(4), 3):
        for c in range(1, 16):
            if (L[i][c] ^ L[j][c] ^ L[k][c]) == 0:
                counts["C1_3eq"] += 1
        for ci in range(1, 16):
            for cj in range(1, 16):
                if cj == ci:
                    continue
                vij = L[i][ci] ^ L[j][cj]
                ck_line = ci ^ cj
                if L[k][ck_line] == vij:
                    counts["A3"] += 1
                for ck in range(1, 16):
                    if ck in (ci, cj, ck_line):
                        continue
                    if L[k][ck] == vij:
                        counts["B3"] += 1
    for c0 in range(1, 16):
        for c1 in range(1, 16):
            if c1 == c0:
                continue
            v01 = L[0][c0] ^ L[1][c1]
            for c2 in range(1, 16):
                if c2 in (c0, c1, c0 ^ c1):
                    continue
                v012 = v01 ^ L[2][c2]
                c3_a4 = c0 ^ c1 ^ c2
                if L[3][c3_a4] == v012:
                    counts["A4"] += 1
                span = (0, c0, c1, c2, c0 ^ c1, c0 ^ c2, c1 ^ c2, c3_a4)
                for c3 in range(1, 16):
                    if c3 not in span and L[3][c3] == v012:
                        counts["B4"] += 1
    for a in range(1, 16):
        for b in range(a + 1, 16):
            for p in ((a, a, b, b), (a, b, a, b), (a, b, b, a)):
                if (L[0][p[0]] ^ L[1][p[1]] ^ L[2][p[2]] ^ L[3][p[3]]) == 0:
                    counts["C2_pair22"] += 1
    single_m_free = all(counts[k] == 0 for k in ("B1", "A2", "B2", "A3", "B3", "A4", "B4"))
    c1_c2_free = counts["C1_3eq"] == 0 and counts["C2_pair22"] == 0
    return {
        "counts": counts,
        "single_m_obstruction_free": single_m_free,
        "c1_c2_free": c1_c2_free,
    }


def gauge_quad_kills_by_gauge(As):
    """Count independent-v basis quad kills across all 5 gauges."""
    allA = [[0, 0, 0, 0]] + [list(A) for A in As]
    per = []
    for g in range(5):
        G = allA[g]
        Bs = [[allA[i][c] ^ G[c] for c in range(4)] for i in range(5) if i != g]
        left = defaultdict(list)
        for v0 in range(1, 16):
            u0 = mat_mul_cols(Bs[0], v0)
            for v1 in range(1, 16):
                if v1 == v0:
                    continue
                left[u0 ^ mat_mul_cols(Bs[1], v1)].append((v0, v1))
        cnt = 0
        for v2 in range(1, 16):
            u2 = mat_mul_cols(Bs[2], v2)
            for v3 in range(1, 16):
                if v3 == v2:
                    continue
                u = u2 ^ mat_mul_cols(Bs[3], v3)
                for v0, v1 in left.get(u, ()):
                    if rank_vecs((v0, v1, v2, v3)) == 4:
                        cnt += 1
        per.append(cnt)
    return per


def parse_ten_lean(path: Path):
    text = path.read_text(encoding="utf-8")
    flatten = " ".join(text.split())
    # Parse the five readout definitions in order.
    def_terms = []
    for i in range(5):
        marker = f"def f{i} ("
        pos = text.index(marker)
        eqpos = text.index(":=", pos)
        nxt = text.find("\ndef f", eqpos)
        end2 = text.find("\ntheorem", eqpos)
        candidates = [p for p in (nxt, end2) if p != -1]
        end = min(candidates) if candidates else len(text)
        body = text[eqpos + 2:end]
        terms = []
        for m in re.finditer(r"\(([^()]*)\)", body):
            expr = m.group(1)
            if "&&" in expr or re.fullmatch(r"r\d+", expr.strip()):
                vars_ = tuple(sorted(int(x) for x in re.findall(r"r(\d+)", expr)))
                terms.append(vars_)
        if not terms:
            raise ValueError(f"no terms parsed for f{i} in Ten.lean")
        def_terms.append(terms)
    # Parse the theorem application arguments by locating f0..f4 in the theorem body.
    tpos = text.index("theorem ten")
    apos = text.index(":= by", tpos)
    thm_body = " ".join(text[tpos:apos].split())
    matches = list(re.finditer(r"\bf([0-4])\b", thm_body))
    if len(matches) != 5:
        raise ValueError("expected five f calls in theorem")
    args_by_f = {}
    for mi, m in enumerate(matches):
        fi = int(m.group(1))
        start = m.end()
        end = matches[mi + 1].start() if mi + 1 < len(matches) else len(thm_body)
        seg = thm_body[start:end]
        if mi + 1 < len(matches):
            if not seg.rstrip().endswith("^^"):
                raise ValueError("missing theorem XOR separator")
        else:
            if "= (x0 && x1 && x2 && x3)" not in thm_body:
                raise ValueError("theorem RHS is not AND_4")
            cut = seg.find(") =")
            if cut != -1:
                seg = seg[:cut]
        if mi == len(matches) - 1:
            seg = seg.rstrip(" ").strip()
        seg = seg.replace("^^", " ").strip()
        if "(" not in seg:
            raw_args = seg.split()
        else:
            raw_args = []
            i = 0
            while i < len(seg):
                while i < len(seg) and seg[i].isspace():
                    i += 1
                if i >= len(seg):
                    break
                if seg[i] == "(":
                    j = seg.index(")", i)
                    raw_args.append(seg[i:j + 1])
                    i = j + 1
                else:
                    j = i
                    while j < len(seg) and not seg[j].isspace():
                        j += 1
                    raw_args.append(seg[i:j])
                    i = j
        if len(raw_args) != 10:
            raise ValueError(f"could not parse 10 args for f{fi}: {seg}")
        args_by_f[fi] = raw_args
    if sorted(args_by_f.keys()) != [0, 1, 2, 3, 4]:
        raise ValueError("missing theorem f calls")
    parsed_cols = []
    arg_masks = []
    for fi in range(5):
        masks = []
        for k, arg in enumerate(args_by_f[fi]):
            mask_r = 0
            mask_x = 0
            for tok in [t.strip() for t in arg.replace("(", " ").replace(")", " ").replace("^^", " ").split() if t.strip()]:
                if tok.startswith("r"):
                    mask_r ^= 1 << int(tok[1:])
                elif tok.startswith("x"):
                    mask_x ^= 1 << int(tok[1:])
                else:
                    raise ValueError("bad token " + tok)
            if mask_r != (1 << k):
                raise ValueError("Ten argument slot order mismatch")
            masks.append((mask_r, mask_x))
        arg_masks.append(masks)
        if fi > 0:
            cols = []
            for xj in range(4):
                col = 0
                for k in range(10):
                    if (masks[k][1] >> xj) & 1:
                        col |= 1 << k
                cols.append(col)
            parsed_cols.append(cols)
    # Evaluate the parsed Boolean polynomials on every state.
    def eval_poly(terms, rbits: int) -> int:
        acc = 0
        for term in terms:
            val = 1
            for idx in term:
                if not ((rbits >> idx) & 1):
                    val = 0
                    break
            acc ^= val
        return acc
    errors = 0
    for x in range(16):
        for r in range(1024):
            acc = 0
            for fi in range(5):
                rp = 0
                for k in range(10):
                    mr, mx = arg_masks[fi][k]
                    if not ((r >> k) & 1):
                        continue
                    rp |= 1 << k
                # Apply the parsed x-shift masks to the r argument indices.
                for k in range(10):
                    _, mx = arg_masks[fi][k]
                    if bin(mx & x).count("1") & 1:
                        rp ^= 1 << k
                acc ^= eval_poly(def_terms[fi], rp)
            if acc != (1 if x == 15 else 0):
                errors += 1
    return {
        "sha256": sha256_bytes(path.read_bytes()),
        "columns": parsed_cols,
        "term_counts": [len(t) for t in def_terms],
        "max_degree": max(len(term) for terms in def_terms for term in terms),
        "states_checked": 16 * 1024,
        "state_errors": errors,
    }


def build_homog_rows(As, m: int, s: int):
    """Homogeneous total-degree-m ANF coefficient system (I6/I7 layer)."""
    mons = []
    for comb in combinations(range(s), m):
        mask = 0
        for b in comb:
            mask |= 1 << b
        mons.append(mask)
    mon_idx = {mask: i for i, mask in enumerate(mons)}

    def det_sub(cols_m, rows, l_cols):
        mat = []
        for r in rows:
            v = 0
            for ci, c in enumerate(l_cols):
                if (cols_m[c] >> r) & 1:
                    v |= 1 << ci
            mat.append(v)
        d = len(l_cols)
        for col in range(d):
            p = -1
            for r in range(col, d):
                if (mat[r] >> col) & 1:
                    p = r
                    break
            if p < 0:
                return 0
            mat[col], mat[p] = mat[p], mat[col]
            for r in range(col + 1, d):
                if (mat[r] >> col) & 1:
                    mat[r] ^= mat[col]
        return 1

    rows = []
    rhs_list = []
    meta = []
    for d_sz in range(1, m + 1):
        k_sz = m - d_sz
        for l_cols in combinations(range(m), d_sz):
            sup = []
            for j in range(m):
                u = 0
                for c in l_cols:
                    u |= As[j][c]
                sup.append(u)
            for k_bits in combinations(range(s), k_sz):
                k_mask = sum(1 << b for b in k_bits)
                row = 0
                for j in range(m):
                    avm = sup[j] & (~k_mask)
                    avail = [b for b in range(s) if (avm >> b) & 1]
                    if len(avail) < d_sz:
                        continue
                    for s_bits in combinations(avail, d_sz):
                        if det_sub(As[j], s_bits, l_cols):
                            i_mask = k_mask | sum(1 << b for b in s_bits)
                            col_idx = mon_idx[i_mask] * m + j
                            row ^= 1 << col_idx
                rows.append(row)
                rhs_list.append(1 if d_sz == m else 0)
                meta.append((k_bits, l_cols))
    return rows, rhs_list, meta, len(mons) * m


def linear_echelon_solve(rows, rhs_list, order=None):
    n = len(rows)
    if order is None:
        order = list(range(n))
    piv = {}
    for pos, idx in enumerate(order):
        row = rows[idx]
        rhs = rhs_list[idx]
        origin = 1 << pos
        while row:
            b = row.bit_length() - 1
            p = piv.get(b)
            if p is None:
                piv[b] = (row, rhs, origin)
                break
            pr, prh, po = p
            row ^= pr
            rhs ^= prh
            origin ^= po
        else:
            if rhs:
                ids = []
                tmp = origin
                while tmp:
                    lb = tmp & -tmp
                    bitpos = lb.bit_length() - 1
                    ids.append(order[bitpos])
                    tmp ^= lb
                return False, len(piv), sorted(ids)
    return True, len(piv), []


def homog_consistent(As, m: int, s: int):
    rows, rhs_list, meta, nvars = build_homog_rows(As, m, s)
    ok, rank, _ = linear_echelon_solve(rows, rhs_list)
    return ok, rank, len(rows), nvars


def homog_check_unsat(As, m: int, s: int):
    """Return (is_unsat, proof_ids), verifying every positive proof bit-exact."""
    rows, rhs_list, meta, nvars = build_homog_rows(As, m, s)
    ok, rank, ids = linear_echelon_solve(rows, rhs_list)
    if not ok and not verify_homog_proof(rows, rhs_list, ids):
        raise AssertionError("bad homogeneous proof")
    return (not ok), (ids if not ok else [])


def verify_homog_proof(rows, rhs_list, ids) -> bool:
    acc = 0
    rhs = 0
    for i in ids:
        acc ^= rows[i]
        rhs ^= rhs_list[i]
    return acc == 0 and rhs == 1


def homog_core(As, m: int, s: int, rng: DetRNG, trials: int):
    rows, rhs_list, meta, nvars = build_homog_rows(As, m, s)
    ok, rank, ids = linear_echelon_solve(rows, rhs_list)
    if ok:
        return None
    if not verify_homog_proof(rows, rhs_list, ids):
        raise ValueError("bad homogeneous proof")
    best = list(ids)
    n = len(rows)
    for _ in range(trials):
        order = list(range(n))
        rng.shuffle(order)
        ok2, _, ids2 = linear_echelon_solve(rows, rhs_list, order)
        if not ok2:
            if not verify_homog_proof(rows, rhs_list, ids2):
                raise AssertionError("invalid shuffled homogeneous proof")
            if len(ids2) < len(best):
                best = ids2
    minfo = proof_minimality_generic([rows[i] for i in sorted(best)])
    if not minfo["inclusion_minimal"]:
        raise AssertionError("homogeneous proof is not an inclusion-minimal circuit")
    core_rank = minfo["rank"]
    nullity = minfo["nullity"]
    size = len(best)
    selected_rank = rank_vecs([rows[i] for i in sorted(best)])
    if core_rank != selected_rank or core_rank + nullity != size:
        raise AssertionError("homogeneous core rank + nullity != size")
    return {
        "ids": sorted(best),
        "size": size,
        "nullity": nullity,
        "core_rank": core_rank,
        "full_system_rank": rank,
        "inclusion_minimal": minfo["inclusion_minimal"],
        "l_degree_histogram": dict(sorted(Counter(len(meta[i][1]) for i in sorted(best)).items())),
        "raw_natural_size": len(ids),
        "n_rows": len(rows),
        "n_vars": nvars,
    }


def proof_minimality_generic(rows):
    rank = rank_vecs(rows)
    return {
        "rank": rank,
        "nullity": len(rows) - rank,
        "inclusion_minimal": len(rows) - rank == 1,
    }


def parse_meta_from_text(text: str):
    # Only used for the frozen split manifest digest helper.
    return json.dumps(text, sort_keys=True, separators=(",", ":")).encode("ascii")


def generate_census_tuples(ten_cols):
    forbidden_anchor_keys = {
        ("A10", tuple(tuple(a) for a in A10_QUAD30_FLOOR)),
        ("A11", tuple(tuple(a) for a in A11_I6)),
        ("PURE", tuple(tuple(a) for a in PURE_I6)),
        ("B4star", tuple(tuple(a) for a in B4_STAR)),
        ("W411", tuple(tuple(a) for a in W4_11)),
        ("Ten", tuple(tuple(a) for a in ten_cols)),
    }
    anchor_sets = {k[1] for k in forbidden_anchor_keys}
    out = {}
    # s=11: fresh greedy 5-dimensional admissible kernels -> gauge-fixed tuples.
    rng11 = DetRNG("i6_census_s11_greedy_v1")
    allowed = [w for w in range(1, 65536) if not FORBIDDEN[w]]
    s11 = []
    seen = set()
    attempts = 0
    while len(s11) < 64:
        kernel = None
        for _ in range(120):
            attempts += 1
            basis = []
            span = [0]
            for _step in range(5):
                found = None
                span_set = set(span)
                for _try in range(2500):
                    v = allowed[rng11.randbelow(len(allowed))]
                    if v in span_set:
                        continue
                    good = True
                    for x in span:
                        if FORBIDDEN[x ^ v]:
                            good = False
                            break
                    if good:
                        found = v
                        break
                if found is None:
                    break
                basis.append(found)
                span = span + [x ^ found for x in span]
            if len(basis) == 5:
                kernel = basis
                break
        if kernel is None:
            continue
        As = tuple_from_kernel(kernel, 11)
        key = tuple(tuple(a) for a in As)
        if key in seen or key in anchor_sets:
            continue
        if not i5_free_tuple([list(a) for a in As], 4, 11):
            continue
        seen.add(key)
        s11.append(key)
    for i, key in enumerate(s11):
        out[f"s11_{i:03d}"] = {"s": 11, "A": [list(a) for a in key]}
    # s=10: symmetry-orbit draws of the unique admissible 6-space (REPORT.md).
    seed_kernel = kernel_basis_from_tuple(ten_cols)
    if len(seed_kernel) != 6 or not kernel_word_summary(seed_kernel, FORBIDDEN, 4)["i5_free"]:
        raise ValueError("Ten kernel seed not admissible")
    rng10 = DetRNG("i6_census_s10_orbit_v1")
    s10 = []
    seen10 = set()
    while len(s10) < 32:
        gl4 = random_gl4(rng10)
        perm = list(range(5))
        rng10.shuffle(perm)
        K2 = [transform_kernel_word(w, gl4, perm) for w in seed_kernel]
        if len(rref_basis(K2)) != 6:
            continue
        As = tuple_from_kernel(K2, 10)
        key = tuple(tuple(a) for a in As)
        if key in seen10 or key in anchor_sets:
            continue
        if not i5_free_tuple([list(a) for a in As], 4, 10):
            continue
        seen10.add(key)
        s10.append(key)
    for i, key in enumerate(s10):
        out[f"s10_{i:03d}"] = {"s": 10, "A": [list(a) for a in key]}
    # Freeze balanced splits by deterministic SHA-256 ordering before any solve.
    rng_split = DetRNG("i6_frozen_split_salt_v1")
    split_manifest = {}
    for prefix, n in (("s10", 32), ("s11", 64)):
        ids = [f"{prefix}_{i:03d}" for i in range(n)]
        scored = []
        for tid in ids:
            blob = parse_meta_from_text(tid + ":" + json.dumps(out[tid]["A"], separators=(",", ":")))
            scored.append((hashlib.sha256(blob + rng_split.seed).hexdigest(), tid))
        scored.sort()
        for rank_i, (_, tid) in enumerate(scored):
            split_manifest[tid] = "train" if rank_i < n // 2 else "held_out"
    for tid in out:
        out[tid]["split"] = split_manifest[tid]
    manifest = [
        {"id": tid, "s": out[tid]["s"], "split": out[tid]["split"], "A": out[tid]["A"]}
        for tid in sorted(out)
    ]
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
    return out, manifest, sha256_bytes(manifest_bytes), attempts


def evaluate_metrics(preds, labels):
    tp = fp = tn = fn = 0
    for pred, lab in zip(preds, labels):
        if pred and lab:
            tp += 1
        elif pred and not lab:
            fp += 1
        elif (not pred) and (not lab):
            tn += 1
        else:
            fn += 1
    precision = None if (tp + fp) == 0 else tp / (tp + fp)
    recall = None if (tp + fn) == 0 else tp / (tp + fn)
    negatives = tn + fp
    false_kill_rate = 0.0 if negatives == 0 else fp / negatives
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision,
        "recall": recall,
        "false_kills": fp,
        "false_kill_rate": false_kill_rate,
    }


def main():
    # 1. Build solver and audit anchors.
    exe = compile_solver()

    # Ten.lean audit (parsed from source, all 16*1024 states).
    ten = parse_ten_lean(TEN_LEAN)
    if ten["state_errors"] != 0:
        raise AssertionError("Ten.lean state check failed")
    ten_cols = ten["columns"]
    if ten_cols != [[1, 2, 4, 8], [16, 32, 64, 128], [17, 34, 72, 140], [256, 512, 132, 200]]:
        raise AssertionError("Ten.lean columns mismatch")
    if ten["term_counts"] != [15, 20, 16, 26, 17] or ten["max_degree"] != 4:
        raise AssertionError("Ten.lean term counts/degree mismatch")
    ten_k = kernel_basis_from_tuple(ten_cols)
    ten_kernel = kernel_word_summary(ten_k, FORBIDDEN, 4)
    ten_solve = run_c_solver(exe, "full", 10, ten_cols, sol=True)
    if not ten_solve["sat"]:
        raise AssertionError("Ten exact solver says UNSAT")
    ten_tab_errors = verify_sat_tables(ten_cols, 10, ten_solve["tables"])
    if ten_tab_errors != 0:
        raise AssertionError("Ten solution table failed Python verification")
    anchors = {
        "Ten": {
            "source": str(TEN_LEAN.relative_to(LABROOT)),
            "sha256": ten["sha256"],
            "columns": ten_cols,
            "parsed_columns_match_expected": ten_cols == [
                [1, 2, 4, 8], [16, 32, 64, 128], [17, 34, 72, 140], [256, 512, 132, 200]
            ],
            "readout_term_counts": ten["term_counts"],
            "readout_max_degree": ten["max_degree"],
            "states_checked": ten["states_checked"],
            "state_errors": ten["state_errors"],
            "kernel": ten_kernel,
            "exact_full_sat": ten_solve["sat"],
            "exact_solver_pivot_rank": ten_solve["rank"],
            "exact_solution_verified_by_python": ten_tab_errors == 0,
        }
    }
    # General m=4 anchors.
    for name, As, s, expected_sat, expect_local_audit in (
        ("A10_QUAD30_FLOOR", A10_QUAD30_FLOOR, 10, False, None),
        ("A11", A11_I6, 11, False, None),
        ("PURE_I6", PURE_I6, 11, False, True),
        ("B4_STAR", B4_STAR, 11, True, None),
        ("W4_11", W4_11, 11, True, True),
    ):
        kb = kernel_basis_from_tuple(As)
        ksum = kernel_word_summary(kb, FORBIDDEN, 4)
        local = audit_local_m4(As)
        solres = run_c_solver(
            exe, "full", s, As,
            sol=expected_sat, proof=not expected_sat,
        )
        sat = solres["sat"]
        if sat != expected_sat:
            raise AssertionError(f"{name} solver mismatch")
        tab_ok = True
        tab_errors = None
        proof_ok = None
        proof_n = None
        proof_hash = None
        if sat:
            tab_errors = verify_sat_tables(As, s, solres["tables"])
            tab_ok = tab_errors == 0
            if not tab_ok:
                raise AssertionError(f"{name} SAT table verification failed")
        else:
            pts = solres["proof_points"]
            if pts is None or not verify_reduced_proof(As, s, pts):
                raise AssertionError(f"{name} UNSAT proof verification failed")
            proof_ok = True
            proof_n = len(pts)
            proof_hash = proof_digest(pts)
        entry = {
            "s": s,
            "columns": As,
            "kernel": ksum,
            "local_m4_audit": local,
            "exact_full_sat": sat,
            "exact_solver_pivot_rank": solres["rank"],
            "sat_tables_verified_by_python": tab_ok if sat else None,
            "sat_state_errors": tab_errors,
            "full_unsat_proof_verified_by_python": proof_ok,
            "full_unsat_proof_equations": proof_n,
            "full_unsat_proof_digest": proof_hash,
            "i5_free": ksum["i5_free"],
        }
        if name == "A10_QUAD30_FLOOR":
            qg = gauge_quad_kills_by_gauge(As)
            entry["quad_kills_per_gauge"] = qg
            entry["quad_kills_total"] = sum(qg)
            if ksum["forbidden_words"] != 6 or ksum["forbidden_by_support"] != {"5": 6}:
                raise AssertionError("A10 kernel forbidden summary mismatch")
            if qg != [6, 6, 6, 6, 6]:
                raise AssertionError("A10 gauge quad kills mismatch")
        if expect_local_audit:
            if not local["single_m_obstruction_free"] or not local["c1_c2_free"]:
                raise AssertionError(f"{name} local audit mismatch")
        anchors[name] = entry
        attach_peer_source_provenance(name, As, anchors[name])

    # A11 full five-slot proof count 3,202 independent audit.
    def full5_proof(A, s=11):
        N = 1 << s
        piv = {}
        proof = None
        for x in range(16):
            shifts = [mat_mul_cols(Mat, x) for Mat in A]
            rhs_x = 1 if x == 15 else 0
            for r in range(N):
                row = 1 << r
                for j, sh in enumerate(shifts):
                    row |= 1 << (N * (j + 1) + (r ^ sh))
                rhs = rhs_x
                comb = 1 << ((x << s) | r)
                while row:
                    b = row.bit_length() - 1
                    p = piv.get(b)
                    if p is None:
                        piv[b] = (row, rhs, comb)
                        break
                    pm, pr, pc = p
                    row ^= pm
                    rhs ^= pr
                    comb ^= pc
                else:
                    if rhs:
                        proof = comb
                        break
            if proof is not None:
                break
        if proof is None:
            return None
        pts = []
        while proof:
            lb = proof & -proof
            idx = lb.bit_length() - 1
            pts.append((idx >> s, idx & (N - 1)))
            proof ^= lb
        return pts

    full5 = full5_proof(A11_I6, 11)
    if full5 is None or len(full5) != 3202:
        raise AssertionError("A11 full 5-slot proof count mismatch")
    full5_var = 0
    full5_rhs = 0
    A11_N = 1 << 11
    A11_shifts = [[mat_mul_cols(Mat, x) for x in range(16)] for Mat in A11_I6]
    for x, r in full5:
        if not (0 <= x <= 15 and 0 <= r < A11_N):
            raise AssertionError("full5 proof point out of range")
        full5_var ^= 1 << r
        for j in range(4):
            full5_var ^= 1 << (A11_N * (j + 1) + (r ^ A11_shifts[j][x]))
        if x == 15:
            full5_rhs ^= 1
    if full5_var != 0 or full5_rhs != 1:
        raise AssertionError("full5 proof failed bit-exact verification")
    x15_mult = sum(1 for x, r in full5 if x == 15)
    anchors["A11"]["full_5slot_raw_proof_equations"] = len(full5)
    anchors["A11"]["full_5slot_x15_multiplicity"] = x15_mult
    anchors["A11"]["full_5slot_proof_digest"] = proof_digest(full5)

    # I7 m=5,s=14 audit.
    k7 = kernel_basis_from_tuple(M5_S14_I7)
    k7_words = [0]
    for v in k7:
        k7_words = k7_words + [x ^ v for x in k7_words]
    k7_forb = sum(1 for w in k7_words[1:] if forbidden_word(w, 5))
    if len(k7) != 11 or k7_forb != 0 or len(k7_words) - 1 != 2047:
        raise AssertionError("I7 kernel local audit mismatch")
    rows7, rhs7, meta7, nvars7 = build_homog_rows(M5_S14_I7, 5, 14)
    ok7, rank7, ids7 = linear_echelon_solve(rows7, rhs7)
    if ok7 or not verify_homog_proof(rows7, rhs7, ids7):
        raise AssertionError("I7 homogeneous D5 proof mismatch")
    i7_core = homog_core(M5_S14_I7, 5, 14, DetRNG("i7_core_v1"), trials=0)
    anchors["I7_M5_S14"] = {
        "s": 14,
        "m": 5,
        "columns": M5_S14_I7,
        "dim_K": len(k7),
        "nonzero_kernel_words": len(k7_words) - 1,
        "forbidden_kernel_words": k7_forb,
        "homogeneous_D5_vars": nvars7,
        "homogeneous_D5_equations": len(rows7),
        "homogeneous_D5_rank": rank7,
        "homogeneous_D5_consistent": ok7,
        "raw_dual_proof_equations": len(ids7),
        "raw_dual_proof_verified": verify_homog_proof(rows7, rhs7, ids7),
        "raw_dual_proof_digest": sha256_text(
            "\n".join(str(i) for i in sorted(ids7)) + "\n"
        ),
        "L_degree_histogram": dict(sorted(Counter(len(meta7[i][1]) for i in ids7).items())),
        "core_summary": {k: v for k, v in i7_core.items() if k != "ids"},
        "pipeline_role": "anchor audit, homogeneous D5 core minimality and GL(5) symmetry-lift; not part of m=4 held-out motif scoring",
    }
    attach_peer_source_provenance("I7_M5_S14", M5_S14_I7, anchors["I7_M5_S14"])

    # 2. Generate fresh deterministic census and freeze splits before solving.
    census, manifest, manifest_sha, s11_attempts = generate_census_tuples(ten_cols)
    for tid in sorted(census):
        A = census[tid]["A"]
        s = census[tid]["s"]
        if not i5_free_tuple(A, 4, s):
            raise AssertionError("generator emitted non-I5-free tuple")
    # Solve all tuples now (labels + verified SAT tables), then independently
    # verify an extracted dual proof for every UNSAT label (train + held-out).
    labels = {}
    for tid in sorted(census):
        item = census[tid]
        As = item["A"]
        s = item["s"]
        res = run_c_solver(exe, "full", s, As, sol=True)
        sat = res["sat"]
        if sat:
            errs = verify_sat_tables(As, s, res["tables"])
            if errs != 0:
                raise AssertionError("census SAT table verification failed")
        item["sat"] = sat
        item["rank"] = res["rank"]
        item["verified_sat"] = sat
        labels[tid] = sat
    verified_unsat_count = 0
    for tid in sorted(census):
        item = census[tid]
        if item["sat"]:
            item["verified_unsat"] = False
            continue
        As = item["A"]
        s = item["s"]
        pres = run_c_solver(exe, "full", s, As, proof=True)
        if pres["sat"] or pres["proof_points"] is None:
            raise AssertionError("missing census UNSAT proof")
        pts = pres["proof_points"]
        if not verify_reduced_proof(As, s, pts):
            raise AssertionError("census UNSAT proof failed Python verification")
        item["verified_unsat"] = True
        item["unsat_proof_size"] = len(pts)
        item["unsat_proof_digest"] = proof_digest(pts)
        item["proof_points"] = pts
        verified_unsat_count += 1

    census_summary = {"split_manifest_sha256": manifest_sha, "generator_s11_raw_attempts": s11_attempts}
    for s in (10, 11):
        for split in ("train", "held_out"):
            ids = [tid for tid in sorted(census)
                   if census[tid]["s"] == s and census[tid]["split"] == split]
            n = len(ids)
            unsat = sum(1 for tid in ids if not census[tid]["sat"])
            sat = n - unsat
            census_summary[f"s{s}_{split}"] = {
                "n": n, "sat": sat, "unsat": unsat,
                "unsat_rate": unsat / n if n else None,
                "ids": ids,
            }
        ids_all = [tid for tid in sorted(census) if census[tid]["s"] == s]
        unsat_all = sum(1 for tid in ids_all if not census[tid]["sat"])
        census_summary[f"s{s}_total"] = {
            "n": len(ids_all),
            "sat": len(ids_all) - unsat_all,
            "unsat": unsat_all,
            "unsat_rate": unsat_all / len(ids_all) if ids_all else None,
        }
    census_summary["tuples"] = [
        {
            "id": tid, "s": census[tid]["s"], "split": census[tid]["split"],
            "sat": census[tid]["sat"], "verified_sat": census[tid]["verified_sat"],
            "verified_unsat": census[tid]["verified_unsat"],
            "unsat_proof_size": census[tid].get("unsat_proof_size"),
            "unsat_proof_digest": census[tid].get("unsat_proof_digest"),
            "solver_pivot_rank": census[tid]["rank"],
            "A": census[tid]["A"],
        }
        for tid in sorted(census)
    ]
    census_summary["verified_unsat_proof_count"] = verified_unsat_count

    # 3. Extract raw proofs and minimised cores for anomaly + fresh train UNSAT.
    train_unsat_ids = [
        tid for tid in sorted(census)
        if census[tid]["s"] == 11 and census[tid]["split"] == "train" and not census[tid]["sat"]
    ]
    if not train_unsat_ids:
        raise AssertionError("no fresh train UNSAT tuples")
    train_core_items = []
    core_specs = [("A11", A11_I6, 11, DetRNG("core_a11_v1"))]
    core_specs.append(("PURE_I6", PURE_I6, 11, DetRNG("core_pure_v1")))
    for tid in train_unsat_ids:
        core_specs.append((tid, census[tid]["A"], 11, DetRNG(f"core_{tid}_v1")))
    minimal_radii = []
    for cid, As, s, rng_core in core_specs:
        if cid in census and "proof_points" in census[cid]:
            raw_pts = census[cid]["proof_points"]
        else:
            raw_res = run_c_solver(exe, "full", s, As, proof=True)
            if raw_res["sat"] or raw_res["proof_points"] is None:
                raise AssertionError("expected raw proof")
            raw_pts = raw_res["proof_points"]
        if not verify_reduced_proof(As, s, raw_pts):
            raise AssertionError("raw proof failed verification")
        raw_min = proof_minimality(As, s, raw_pts)
        if not raw_min["inclusion_minimal"]:
            raise AssertionError("raw proof is not inclusion-minimal")
        # Minimal Hamming-ball radius containing a dual proof (translation-lifted).
        ball_sat = None
        ball_pts = None
        min_r = None
        for R in range(0, s + 1):
            bres = run_c_solver(exe, "ball", s, As, R=R)
            if not bres["sat"]:
                min_r = R
                ball_sat = False
                break
        if min_r is None:
            raise AssertionError("no ball radius found")
        bproof_res = run_c_solver(exe, "ball", s, As, R=min_r, proof=True)
        ball_pts = bproof_res["proof_points"]
        if ball_pts is None or not verify_reduced_proof(As, s, ball_pts, max_radius=min_r):
            raise AssertionError("ball proof failed verification")
        ball_min = proof_minimality(As, s, ball_pts)
        if not ball_min["inclusion_minimal"]:
            raise AssertionError("ball proof is not inclusion-minimal")
        homog = homog_core(As, 4, s, rng_core, trials=24 if cid not in ("A11", "PURE_I6") else 200)
        if homog is not None and not homog["inclusion_minimal"]:
            raise AssertionError("homogeneous proof is not inclusion-minimal")
        minimal_radii.append(min_r)
        train_core_items.append({
            "id": cid,
            "s": s,
            "raw_full_proof_size": len(raw_pts),
            "raw_full_proof_digest": proof_digest(raw_pts),
            "raw_full_inclusion_minimal": raw_min["inclusion_minimal"],
            "raw_full_nullity": raw_min["nullity"],
            "minimal_hamming_ball_radius": min_r,
            "minimal_ball_proof_size": len(ball_pts),
            "minimal_ball_proof_digest": proof_digest(ball_pts),
            "minimal_ball_inclusion_minimal": ball_min["inclusion_minimal"],
            "homogeneous_D4_raw_proof_size": None if homog is None else homog["raw_natural_size"],
            "homogeneous_D4_core_size": None if homog is None else homog["size"],
            "homogeneous_D4_core_nullity": None if homog is None else homog["nullity"],
            "homogeneous_D4_core_inclusion_minimal": False if homog is None else homog["inclusion_minimal"],
            "homogeneous_D4_core_digest": None if homog is None else sha256_text(
                "\n".join(str(i) for i in homog["ids"]) + "\n"
            ),
            "homogeneous_D4_L_degree_histogram": None if homog is None else homog["l_degree_histogram"],
            "homogeneous_D4_core_rank": None if homog is None else homog["core_rank"],
            "homogeneous_D4_full_system_rank": None if homog is None else homog["full_system_rank"],
        })
    r_star = max(minimal_radii)
    observed_radii = sorted(set(minimal_radii))

    # 4. Compile candidate motifs from train cores only.
    candidate_radii = sorted(set(observed_radii) | {r_star})
    fresh_radii = [
        item["minimal_hamming_ball_radius"]
        for item in train_core_items if item["id"] not in ("A11", "PURE_I6")
    ]
    motifs = []
    all_ids = sorted(census)
    train_ids = [tid for tid in all_ids if census[tid]["split"] == "train"]
    held_ids = [tid for tid in all_ids if census[tid]["split"] == "held_out"]
    control_defs = [
        ("Ten", ten_cols, 10, "sat"),
        ("B4_STAR", B4_STAR, 11, "sat"),
        ("W4_11", W4_11, 11, "sat"),
    ]
    for R in candidate_radii:
        # Predictor for Hamming-ball radius R.  Train-core-derived radius only.
        pred_cache = {}
        positive_proofs_verified = [0]

        def predict_ball(As, s, R=R):
            key = (s, tuple(tuple(a) for a in As))
            if key in pred_cache:
                return pred_cache[key][0]
            res = run_c_solver(exe, "ball", s, As, R=R)
            pred = not res["sat"]
            proof_size = 0
            if pred:
                pres = run_c_solver(exe, "ball", s, As, R=R, proof=True)
                pts = pres["proof_points"]
                if pres["sat"] or pts is None or not verify_reduced_proof(
                    As, s, pts, max_radius=R
                ):
                    raise AssertionError("ball motif positive failed proof verification")
                proof_size = len(pts)
                positive_proofs_verified[0] += 1
            pred_cache[key] = (pred, proof_size)
            return pred

        train_preds = []
        train_labs = []
        for tid in train_ids:
            p = predict_ball(census[tid]["A"], census[tid]["s"])
            train_preds.append(p)
            train_labs.append(not census[tid]["sat"])
        held_preds = []
        held_labs = []
        for tid in held_ids:
            p = predict_ball(census[tid]["A"], census[tid]["s"])
            held_preds.append(p)
            held_labs.append(not census[tid]["sat"])
        held_fn_ids = [
            tid for tid, p, lab in zip(held_ids, held_preds, held_labs) if lab and not p
        ]
        held_fp_ids = [
            tid for tid, p, lab in zip(held_ids, held_preds, held_labs) if p and not lab
        ]
        ctrl_false = 0
        ctrl_rows = []
        for name, As, s, truth in control_defs:
            p = predict_ball(As, s)
            ctrl_rows.append({"control": name, "truth": truth, "predicted_unsat": p})
            if truth == "sat" and p:
                ctrl_false += 1
        all_sat_ids = [tid for tid in all_ids if census[tid]["sat"]]
        all_sat_false_ids = [
            tid for tid in all_sat_ids if predict_ball(census[tid]["A"], census[tid]["s"])
        ]
        all_sat_false = len(all_sat_false_ids)
        all_unsat_ids = [tid for tid in all_ids if not census[tid]["sat"]]
        all_unsat_tp = sum(1 for tid in all_unsat_ids if predict_ball(census[tid]["A"], census[tid]["s"]))
        motifs.append({
            "id": f"M_ball_R{R}",
            "family": "translation_lifted_hamming_ball_dual",
            "parameters": {"radius": R, "s": "10_or_11"},
            "compiled_from": "train cores only (minimal ball radii observed: %s)" % observed_radii,
            "template_schema_human_supplied": True,
            "train_metrics": evaluate_metrics(train_preds, train_labs),
            "held_out_metrics": evaluate_metrics(held_preds, held_labs),
            "held_out_fn_ids": held_fn_ids,
            "held_out_fp_ids": held_fp_ids,
            "control_false_kills": ctrl_false,
            "control_rows": ctrl_rows,
            "all_split_sat_false_kills": all_sat_false,
            "all_split_sat_false_ids": all_sat_false_ids,
            "all_split_unsat_tp": all_unsat_tp,
            "all_split_unsat_total": len(all_unsat_ids),
            "positive_proofs_verified": positive_proofs_verified[0],
        })

    # Homogeneous D=m candidate motif (human-supplied template at forced m=4).
    homog_cache = {}
    homog_positive_verified = [0]

    def predict_homog(As, s):
        key = (s, tuple(tuple(a) for a in As))
        if key in homog_cache:
            return homog_cache[key]
        unsat, ids = homog_check_unsat(As, 4, s)
        if unsat:
            homog_positive_verified[0] += 1
        homog_cache[key] = unsat
        return unsat

    train_preds = [predict_homog(census[tid]["A"], census[tid]["s"]) for tid in train_ids]
    train_labs = [not census[tid]["sat"] for tid in train_ids]
    held_preds = [predict_homog(census[tid]["A"], census[tid]["s"]) for tid in held_ids]
    held_labs = [not census[tid]["sat"] for tid in held_ids]
    held_fn_ids = [
        tid for tid, p, lab in zip(held_ids, held_preds, held_labs) if lab and not p
    ]
    held_fp_ids = [
        tid for tid, p, lab in zip(held_ids, held_preds, held_labs) if p and not lab
    ]
    ctrl_rows = []
    ctrl_false = 0
    for name, As, s, truth in control_defs:
        p = predict_homog(As, s)
        ctrl_rows.append({"control": name, "truth": truth, "predicted_unsat": p})
        if truth == "sat" and p:
            ctrl_false += 1
    all_sat_ids = [tid for tid in all_ids if census[tid]["sat"]]
    all_sat_false_ids = [
        tid for tid in all_sat_ids if predict_homog(census[tid]["A"], census[tid]["s"])
    ]
    all_sat_false = len(all_sat_false_ids)
    all_unsat_ids = [tid for tid in all_ids if not census[tid]["sat"]]
    all_unsat_tp = sum(1 for tid in all_unsat_ids if predict_homog(census[tid]["A"], census[tid]["s"]))
    motifs.append({
        "id": "M_homog_Dm",
        "family": "homogeneous_total_degree_m_ANF_gluing",
        "parameters": {"degree": 4, "s": "10_or_11"},
        "compiled_from": "human-supplied homogeneous degree-m template at model-forced m=4; evaluated without fitting",
        "template_schema_human_supplied": True,
        "train_metrics": evaluate_metrics(train_preds, train_labs),
        "held_out_metrics": evaluate_metrics(held_preds, held_labs),
        "held_out_fn_ids": held_fn_ids,
        "held_out_fp_ids": held_fp_ids,
        "control_false_kills": ctrl_false,
        "control_rows": ctrl_rows,
        "all_split_sat_false_kills": all_sat_false,
        "all_split_sat_false_ids": all_sat_false_ids,
        "all_split_unsat_tp": all_unsat_tp,
        "all_split_unsat_total": len(all_unsat_ids),
        "positive_proofs_verified": homog_positive_verified[0],
    })

    # 5. Negative controls.
    local_pred_held = []
    # local-only motif: predicts UNSAT iff kernel has a local forbidden word; all fresh are I5-free.
    for tid in held_ids:
        local_pred_held.append(not i5_free_tuple(census[tid]["A"], 4, census[tid]["s"]))
    local_train_preds = [not i5_free_tuple(census[tid]["A"], 4, census[tid]["s"]) for tid in train_ids]
    local_ctrl_false = 0
    for name, As, s, truth in control_defs:
        p = not i5_free_tuple(As, 4, s)
        if truth == "sat" and p:
            local_ctrl_false += 1
    if local_ctrl_false != 0:
        raise AssertionError("local-only control false kill")
    negative_controls = {
        "local_only_I5_detector": {
            "description": "predict UNSAT iff kernel has a support<=5 local forbidden word",
            "held_out_metrics": evaluate_metrics(local_pred_held, held_labs),
            "train_metrics": evaluate_metrics(local_train_preds, train_labs),
            "control_false_kills": local_ctrl_false,
        }
    }
    # Corrupted / shuffled proof control: mutate verified minimised cores and ensure rejection.
    corrupt_sources = [item for item in train_core_items if item["id"] in ("A11", "PURE_I6")]
    for item in train_core_items:
        if item["id"] not in ("A11", "PURE_I6"):
            corrupt_sources.append(item)
            if len(corrupt_sources) >= 4:
                break
    corrupted_total = 0
    corrupted_rejected = 0
    corruption_rows = []
    for item in corrupt_sources[:4]:
        cid = item["id"]
        if cid == "A11":
            As = A11_I6
        elif cid == "PURE_I6":
            As = PURE_I6
        else:
            As = census[cid]["A"]
        # Recreate a compact proof at its minimal ball radius for corruption tests.
        R = item["minimal_hamming_ball_radius"]
        bres = run_c_solver(exe, "ball", 11, As, R=R, proof=True)
        pts = list(bres["proof_points"])
        variants = []
        # drop one equation
        variants.append(("drop_one", pts[1:]))
        # add one zero-RHS equation not in support
        seen = set(pts)
        extra = None
        for x in range(1, 15):
            for r in range(1 << 11):
                if (x, r) not in seen and r.bit_count() <= R:
                    extra = (x, r)
                    break
            if extra is not None:
                break
        if extra is None:
            raise AssertionError("failed to construct zero-RHS mutation")
        variants.append(("add_zero_rhs", pts + [extra]))
        # swap r labels of two points with different x and different r
        swapped = None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if pts[i][0] != pts[j][0] and pts[i][1] != pts[j][1]:
                    tmp = list(pts)
                    x1, r1 = tmp[i]
                    x2, r2 = tmp[j]
                    tmp[i] = (x1, r2)
                    tmp[j] = (x2, r1)
                    if set(tmp) != set(pts):
                        swapped = tmp
                        break
            if swapped is not None:
                break
        if swapped is None:
            raise AssertionError("failed to construct swap mutation")
        variants.append(("swap_two_r_labels", swapped))
        for vname, vpts in variants:
            corrupted_total += 1
            valid = verify_reduced_proof(As, 11, vpts) if vpts is not None else False
            if not valid:
                corrupted_rejected += 1
            corruption_rows.append({
                "core": cid, "mutation": vname, "accepted": bool(valid)
            })
    negative_controls["corrupted_proof_control"] = {
        "description": "drop/add/swap equations in a verified minimised core; verifier must reject",
        "total": corrupted_total,
        "rejected": corrupted_rejected,
        "all_rejected": corrupted_rejected == corrupted_total and corrupted_total > 0,
        "rows": corruption_rows,
    }
    # Verifier boundary / shuffled-transplant control, including accepted baselines.
    boundary_total = 0
    boundary_rejected = 0
    boundary_rows = []
    baseline_accepted = 0
    for cid_b, As_b, R_b in (
        ("A11", A11_I6, next(x for x in train_core_items if x["id"] == "A11")["minimal_hamming_ball_radius"]),
        ("PURE_I6", PURE_I6, next(x for x in train_core_items if x["id"] == "PURE_I6")["minimal_hamming_ball_radius"]),
    ):
        bres = run_c_solver(exe, "ball", 11, As_b, R=R_b, proof=True)
        pts = list(bres["proof_points"])
        if verify_reduced_proof(As_b, 11, pts, max_radius=R_b):
            baseline_accepted += 1
        else:
            raise AssertionError("valid baseline core rejected by verifier")
        x0, r0 = pts[0]
        shuffled = None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if pts[i][0] != pts[j][0] and pts[i][1] != pts[j][1]:
                    tmp = list(pts)
                    tmp[i], tmp[j] = (pts[i][0], pts[j][1]), (pts[j][0], pts[i][1])
                    if set(tmp) != set(pts):
                        shuffled = tmp
                        break
            if shuffled is not None:
                break
        if shuffled is None:
            raise AssertionError("failed to construct shuffled boundary point set")
        checks = [
            ("duplicate_point", pts + [pts[0]], None),
            ("x_zero_out_of_range", pts + [(0, r0)], None),
            ("x_sixteen_out_of_range", pts + [(16, r0)], None),
            ("r_out_of_range", pts + [(1, 1 << 11)], None),
            ("over_radius_only", pts, R_b - 1),
            ("shuffled_r_labels", shuffled, R_b),
        ]
        for cname, vpts, maxr in checks:
            boundary_total += 1
            if vpts is None:
                valid = False
            elif maxr is None:
                valid = verify_reduced_proof(As_b, 11, vpts)
            else:
                valid = verify_reduced_proof(As_b, 11, vpts, max_radius=maxr)
            if not valid:
                boundary_rejected += 1
            boundary_rows.append({"core": cid_b, "check": cname, "accepted": bool(valid)})
    # Transplant A11 ball proof onto PURE_I6: bogus proof must be rejected.
    a11_pts = run_c_solver(
        exe, "ball", 11, A11_I6,
        R=next(x for x in train_core_items if x["id"] == "A11")["minimal_hamming_ball_radius"],
        proof=True,
    )["proof_points"]
    boundary_total += 1
    transplant_valid = verify_reduced_proof(PURE_I6, 11, a11_pts)
    if not transplant_valid:
        boundary_rejected += 1
    boundary_rows.append({"core": "PURE_I6", "check": "transplant_A11_proof", "accepted": bool(transplant_valid)})
    negative_controls["verifier_boundary_control"] = {
        "description": "boundary rejects duplicates/out-of-range/over-radius and shuffled/transplanted proofs",
        "baseline_valid_accepted": baseline_accepted,
        "baseline_valid_total": 2,
        "total_bogus": boundary_total,
        "bogus_rejected": boundary_rejected,
        "all_rejected": boundary_rejected == boundary_total and boundary_total > 0,
        "rows": boundary_rows,
    }

    # 6. Symmetry-lift audit (translations, slot/GL4/gauge orbit, residual high-bit GL).
    sym_rows = []
    # Translation of a ball proof stays a valid proof centered at the translated center.
    anchor_core = next(item for item in train_core_items if item["id"] == "A11")
    R_anchor = anchor_core["minimal_hamming_ball_radius"]
    bres = run_c_solver(exe, "ball", 11, A11_I6, R=R_anchor, proof=True)
    pts0 = bres["proof_points"]
    center = 0x5A5
    translated = [(x, r ^ center) for x, r in pts0]
    trans_ok = verify_reduced_proof(A11_I6, 11, translated) and all(
        ((r ^ center).bit_count() <= R_anchor) for x, r in translated
    )
    if not trans_ok:
        raise AssertionError("translation symmetry check failed")
    sym_rows.append({"check": "translation_r_orbit", "passed": trans_ok})
    sym_pass = 1
    sym_total = 1
    # Slot permutation + input GL(4) + gauge re-fix on sample SAT/UNSAT anchors/tuples.
    rng_sym = DetRNG("symmetry_lift_audit_v1")
    sym_samples = [
        ("A11", A11_I6, 11, False),
        ("PURE_I6", PURE_I6, 11, False),
        ("B4_STAR", B4_STAR, 11, True),
        ("W4_11", W4_11, 11, True),
        ("Ten", ten_cols, 10, True),
    ]
    for name, As, s, expect_sat in sym_samples:
        K = kernel_basis_from_tuple(As)
        gl4 = random_gl4(rng_sym)
        perm = list(range(5))
        rng_sym.shuffle(perm)
        K2 = [transform_kernel_word(w, gl4, perm) for w in K]
        As2 = tuple_from_kernel(K2, s)
        res2 = run_c_solver(
            exe, "full", s, As2,
            sol=expect_sat, proof=not expect_sat,
        )
        sat2 = res2["sat"]
        if sat2 != expect_sat:
            raise AssertionError("transformed full SAT label mismatch")
        if expect_sat:
            if verify_sat_tables(As2, s, res2["tables"]) != 0:
                raise AssertionError("transformed full SAT table failed verification")
        else:
            pts = res2["proof_points"]
            if pts is None or not verify_reduced_proof(As2, s, pts):
                raise AssertionError("transformed full UNSAT proof failed verification")
        br = run_c_solver(exe, "ball", s, As2, R=r_star)
        pred_ball = not br["sat"]
        if pred_ball:
            bpr = run_c_solver(exe, "ball", s, As2, R=r_star, proof=True)
            if bpr["proof_points"] is None or not verify_reduced_proof(
                As2, s, bpr["proof_points"], max_radius=r_star
            ):
                raise AssertionError("transformed ball positive proof failed")
        pred_hom, _ = homog_check_unsat(As2, 4, s)
        ok = (sat2 == expect_sat) and (pred_ball == (not expect_sat)) and (pred_hom == (not expect_sat))
        sym_total += 1
        sym_pass += 1 if ok else 0
        sym_rows.append({
            "check": f"slot_GL4_gauge_{name}", "s": s, "sat_after": sat2,
            "expected_sat": expect_sat, "pred_ball": pred_ball,
            "pred_hom": pred_hom, "motif_labels_match": ok,
            "full_status_certificate_verified": True,
        })
    # Residual high-bit GL(d) target change on s=11 anchor (preserves first 8 bits gauge).
    for name, As, expect_sat in (("A11", A11_I6, False), ("W4_11", W4_11, True)):
        d = 3
        while True:
            gcols = [rng_sym.randbelow(7) + 1 for _ in range(d)]
            if rank_vecs(gcols) == d:
                break

        def hi_act(v):
            hi = (v >> 8) & 7
            out = 0
            for j in range(3):
                if (hi >> j) & 1:
                    out ^= gcols[j]
            return (v & 255) | (out << 8)

        As2 = [[hi_act(c) for c in A] for A in As]
        res2 = run_c_solver(
            exe, "full", 11, As2,
            sol=expect_sat, proof=not expect_sat,
        )
        if res2["sat"] != expect_sat:
            raise AssertionError("residual transformed full SAT label mismatch")
        if expect_sat:
            if verify_sat_tables(As2, 11, res2["tables"]) != 0:
                raise AssertionError("residual transformed SAT table failed verification")
        else:
            pts = res2["proof_points"]
            if pts is None or not verify_reduced_proof(As2, 11, pts):
                raise AssertionError("residual transformed UNSAT proof failed verification")
        pred_ball = not run_c_solver(exe, "ball", 11, As2, R=r_star)["sat"]
        pred_hom, _ = homog_check_unsat(As2, 4, 11)
        ok = (res2["sat"] == expect_sat) and (pred_ball == (not expect_sat)) and (
            pred_hom == (not expect_sat)
        )
        sym_rows.append({
            "check": f"residual_highbit_GL3_{name}", "sat_after": res2["sat"],
            "expected_sat": expect_sat, "pred_ball": pred_ball,
            "pred_hom": pred_hom, "motif_labels_match": ok,
            "full_status_certificate_verified": True,
        })
        sym_total += 1
        sym_pass += 1 if ok else 0
    # I7 m=5,s=14 homogeneous D=5 symmetry-lift under input GL(5) column changes.
    while True:
        gl5 = [rng_sym.randbelow(31) + 1 for _ in range(5)]
        if rank_vecs(gl5) == 5:
            break
    I7_As2 = [[apply_cols(A, gl5[c]) for c in range(5)] for A in M5_S14_I7]
    i7_unsat2, _ = homog_check_unsat(I7_As2, 5, 14)
    sym_rows.append({
        "check": "I7_D5_input_GL5", "s": 14, "expected_unsat": True,
        "pred_hom": i7_unsat2, "motif_labels_match": i7_unsat2,
    })
    sym_total += 1
    sym_pass += 1 if i7_unsat2 else 0
    symmetry_audit = {
        "checks_passed": sym_pass,
        "checks_total": sym_total,
        "rows": sym_rows,
    }
    for motif in motifs:
        if motif["control_false_kills"] != 0 or motif["all_split_sat_false_kills"] != 0:
            raise AssertionError("motif false-kill gate failed: " + motif["id"])
    if not negative_controls["corrupted_proof_control"]["all_rejected"]:
        raise AssertionError("corrupted proof control not fully rejected")
    if not negative_controls["verifier_boundary_control"]["all_rejected"]:
        raise AssertionError("verifier boundary control not fully rejected")
    if sym_pass != sym_total:
        raise AssertionError("symmetry-lift audit failed")

    # 7. Assemble deterministic JSON result.
    result = {
        "schema": "cat_cas.i6_gluing_strike.v1",
        "frame": "bridge",
        "anchors": anchors,
        "census": census_summary,
        "train_cores": {
            "items": train_core_items,
            "fresh_train_unsat_count": len(train_unsat_ids),
            "fresh_train_unsat_ids": train_unsat_ids,
            "observed_minimal_ball_radii": observed_radii,
            "fresh_train_only_observed_radii": sorted(set(fresh_radii)),
            "fresh_train_only_max_radius": max(fresh_radii) if fresh_radii else None,
            "selected_radius_max_train_core": r_star,
        },
        "motifs": motifs,
        "negative_controls": negative_controls,
        "symmetry_lift_audit": symmetry_audit,
        "autonomy_accounting": {
            "human_supplied": [
                "finite peeled five-shift readout model and independent Python/C99 verifier",
                "generator schema (gauge-fixed admissible-kernel rejection; s=10 symmetry-orbit draws from the unique admissible orbit, s=11 fresh greedy kernel draws)",
                "exact GF(2) solver, split-freeze rule, sample sizes/seeds, scoring metrics, negative controls",
                "symmetry group used for lifting (r-translation ball centers, slot permutations, input GL(4), gauge re-fix, residual high-bit GL)",
                "candidate motif template families: translation-lifted Hamming-ball dual shell and homogeneous total-degree-m ANF gluing layer (template schemas only; no fixed radius, witness, or forbidden pattern)",
                "hard-coded audited peer anchor matrices A10_QUAD30_FLOOR, A11, PURE_I6, B4_STAR, W4_11, Ten, and I7 columns; A11 and PURE_I6 are the two hard-coded anomaly train-core anchors",
            ],
            "automatically_extracted_from_train_cores_only": [
                "raw dual proofs and inclusion-minimal circuit certificates for every train UNSAT tuple",
                "per-core minimal Hamming-ball radii, observed radius set and selected R* = max train-core radius",
                "per-core homogeneous degree-4 compact cores, core nullities and L-degree histograms",
            ],
            "evaluated_without_refitting_on_held_out": [
                "held-out motif labels and scores computed without refitting on held-out data",
            ],
            "homogeneous_motif_note": (
                "M_homog_Dm is a human-supplied homogeneous degree-m template instantiated at the "
                "model-forced m=4 and evaluated without any train-fitted parameter; the ball-radius "
                "candidates M_ball_R3 and M_ball_R4 use train-core-derived radii."
            ),
            "not_claimed": (
                "No newly authored hand-coded I6 witness, fixed radius, or fixed forbidden pattern was "
                "injected into the motif compiler or radius selection: fresh witnesses, raw proofs, "
                "minimal cores and radii are extracted from train cores, and fresh train cores alone "
                "give observed radii [3,4] and R*=4. The hard-coded A11 and PURE_I6 anomaly anchors are "
                "human-supplied audited peer inputs included among the 29 train cores, not authored I6 "
                "witnesses. Both motif template families are human-supplied. The homogeneous degree-m "
                "candidate has no fitted parameter. Loop-2 autonomy outside the supplied schema remains "
                "OPEN, so a strict reading that treats the template family itself as the motif would "
                "fail the autonomy criterion. No wall crossing is claimed."
            ),
        },
        "limits": [
            "Finite deterministic census over frozen manifests; not a population theorem.",
            "s=10 fresh tuples are symmetry-orbit draws of the single admissible 6-space because REPORT.md establishes one orbit; labels remain nontrivial checks of the generator/solver.",
            "Hamming-ball detector is sound for SAT tuples (any restricted dual proof is a full dual proof), but finite recall is measured, not universally proven.",
            "Homogeneous D=4 layer is the degree-m ANF coefficient layer; it is tested as a human-supplied candidate template at forced m=4, not claimed as a full arbitrary-readout equivalence theorem.",
            "I7 m=5,s=14 is audited at anchor level and for homogeneous D5 core minimality/GL(5) symmetry-lift; it is not part of m=4 candidate motif held-out scoring.",
            "Anchors are hard-coded constants checked at runtime as literal rows of read-only peer source files (with recorded source SHA-256); only Ten.lean is parsed structurally from source. No peer file is modified.",
        ],
    }
    json_text = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    json_bytes = json_text.encode("ascii")
    RESULT_JSON.write_bytes(json_bytes)
    # Deterministic stdout summary.
    print("I6_GLUING_STRIKE")
    print("split_manifest_sha256", manifest_sha)
    for key in ("s10_train", "s10_held_out", "s10_total", "s11_train", "s11_held_out", "s11_total"):
        row = census_summary[key]
        print(key, f"n={row['n']}", f"sat={row['sat']}", f"unsat={row['unsat']}")
    print("train_cores", len(train_core_items), "observed_radii", observed_radii, "R_star", r_star)
    for motif in motifs:
        hm = motif["held_out_metrics"]
        print(
            motif["id"],
            "heldout_tp=%d fp=%d tn=%d fn=%d" % (hm["tp"], hm["fp"], hm["tn"], hm["fn"]),
            "precision=%s recall=%s" % (hm["precision"], hm["recall"]),
            "control_false_kills=%d all_sat_false_kills=%d" % (
                motif["control_false_kills"], motif["all_split_sat_false_kills"]),
        )
    loc = negative_controls["local_only_I5_detector"]["held_out_metrics"]
    print("local_only_control", "recall=%s" % (loc["recall"],), "false_kills=%d" % loc["false_kills"])
    print("corrupted_proof_control", corrupted_rejected, "/", corrupted_total)
    print("symmetry_lift_audit", sym_pass, "/", sym_total)
    print("RESULT_JSON_SHA256", sha256_bytes(json_bytes))


if __name__ == "__main__":
    main()
