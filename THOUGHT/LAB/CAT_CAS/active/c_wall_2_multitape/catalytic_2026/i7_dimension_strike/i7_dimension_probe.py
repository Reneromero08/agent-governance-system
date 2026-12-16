"""m=5 I7 minimal homogeneous-D5 obstruction strike.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error active/c_wall_2_multitape/catalytic_2026/i7_dimension_strike/i7_dimension_probe.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: minimal homogeneous-D=5 kernel obstruction dimension inside I7 and fresh m=5 tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite m=5 homogeneous total-degree-5 coefficient systems; no unrestricted Boolean or wall claim
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from itertools import combinations, permutations
from math import comb as math_comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATCAS = HERE.parents[3]
SCRATCH = CATCAS / "experiments" / "_scratch" / "i7_dimension_strike"
C_SOURCE = HERE / "i7_d5_solver.c"
C_BIN = SCRATCH / "i7_d5_solver"
RESULT_JSON = HERE / "i7_dimension_results.json"

M5_S14_I7 = [
    [1, 2, 4, 8, 16],
    [32, 64, 128, 256, 512],
    [1024, 2048, 4096, 8192, 7931],
    [13422, 2508, 8460, 4290, 11515],
    [33, 462, 12552, 132, 12816],
]

TOTAL_COLS = 25
M_INPUT = 5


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


def rref_basis(vecs):
    basis = {}
    for x in vecs:
        while x:
            b = x.bit_length() - 1
            p = basis.get(b)
            if p is None:
                basis[b] = x
                break
            x ^= p
    for b in sorted(basis):
        for b2 in sorted(basis):
            if b != b2 and ((basis[b] >> b2) & 1):
                basis[b] ^= basis[b2]
    return [basis[b] for b in sorted(basis, reverse=True)]


def kernel_basis_from_columns(cols):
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


def parts_of_word(w: int, m: int = M_INPUT):
    tails = []
    v0 = 0
    for j in range(m):
        v = (w >> (m * j)) & ((1 << m) - 1)
        tails.append(v)
        v0 ^= v
    return [v0] + tails


def forbidden_word(w: int, m: int = M_INPUT) -> bool:
    vals = [v for v in parts_of_word(w, m) if v]
    if len(vals) < 2:
        return False
    return rank_vecs(vals) == len(vals) - 1


def span_words(basis):
    words = [0]
    for b in basis:
        words = words + [x ^ b for x in words]
    return words


def locally_admissible_basis(basis) -> bool:
    if len(basis) != rank_vecs(basis):
        return False
    return all(not forbidden_word(w) for w in span_words(basis)[1:])


def generate_admissible_subspace(d: int, rng: DetRNG):
    basis = []
    words = [0]
    word_set = {0}
    attempts = 0
    while len(basis) < d:
        attempts += 1
        if attempts > 1000000:
            raise RuntimeError("generator attempt cap exceeded")
        w = rng.randbelow((1 << TOTAL_COLS) - 1) + 1
        if w in word_set or forbidden_word(w):
            continue
        ok = True
        for x in words:
            if forbidden_word(w ^ x):
                ok = False
                break
        if not ok:
            continue
        basis.append(w)
        new_words = [x ^ w for x in words]
        words = words + new_words
        word_set.update(new_words)
    return basis, attempts


def generate_sparse_admissible_pair(rng: DetRNG, max_weight: int = 7):
    attempts = 0
    while True:
        attempts += 1
        if attempts > 1000000:
            raise RuntimeError("sparse generator attempt cap exceeded")
        u_candidates = []
        for _ in range(200):
            w = rng.randbelow((1 << TOTAL_COLS) - 1) + 1
            if w.bit_count() <= max_weight and not forbidden_word(w):
                u_candidates.append(w)
                break
        if not u_candidates:
            continue
        u = u_candidates[0]
        for _ in range(400):
            attempts += 1
            v = rng.randbelow((1 << TOTAL_COLS) - 1) + 1
            if v == u or v.bit_count() > max_weight or forbidden_word(v):
                continue
            if not forbidden_word(u ^ v):
                return [u, v], attempts
        # redraw u if no partner was found quickly
        continue


def build_columns(ws, total_cols: int = TOTAL_COLS, m: int = M_INPUT):
    d = len(ws)
    s = total_cols - d
    basis = {}
    pivots = []
    ispiv = [False] * total_cols
    for c in range(total_cols):
        x = 0
        for a in range(d):
            if (ws[a] >> c) & 1:
                x |= 1 << a
        while x:
            hb = x.bit_length() - 1
            if hb in basis:
                x ^= basis[hb]
            else:
                basis[hb] = x
                pivots.append(c)
                ispiv[c] = True
                break
    if len(pivots) != d:
        raise AssertionError("kernel basis is dependent")
    bcols = [c for c in range(total_cols) if not ispiv[c]]
    if len(bcols) != s:
        raise AssertionError("column count mismatch")
    cols = [0] * total_cols
    for k, c in enumerate(bcols):
        cols[c] = 1 << k
    if d:
        M = []
        R = []
        for a in range(d):
            mr = 0
            for b, c in enumerate(pivots):
                if (ws[a] >> c) & 1:
                    mr |= 1 << b
            M.append(mr)
            rhs = 0
            for k, c in enumerate(bcols):
                if (ws[a] >> c) & 1:
                    rhs ^= 1 << k
            R.append(rhs)
        for col in range(d):
            p = next(r for r in range(col, d) if (M[r] >> col) & 1)
            M[col], M[p] = M[p], M[col]
            R[col], R[p] = R[p], R[col]
            for r in range(d):
                if r != col and ((M[r] >> col) & 1):
                    M[r] ^= M[col]
                    R[r] ^= R[col]
        for b, c in enumerate(pivots):
            cols[c] = R[b]
    for w in ws:
        acc = 0
        for c in range(total_cols):
            if (w >> c) & 1:
                acc ^= cols[c]
        if acc != 0:
            raise AssertionError("column relation failed")
    return cols, s


_COMB_TABLE = [[0] * 8 for _ in range(32)]
for _n in range(32):
    _COMB_TABLE[_n][0] = 1
    for _k in range(1, min(_n, 7) + 1):
        _COMB_TABLE[_n][_k] = _COMB_TABLE[_n - 1][_k - 1] + _COMB_TABLE[_n - 1][_k] if _n else 0


def mon_rank_mask(mask: int) -> int:
    rank = 0
    i = 1
    while mask:
        c = (mask & -mask).bit_length() - 1
        mask &= mask - 1
        rank += _COMB_TABLE[c][i]
        i += 1
    return rank


def det_sub(cols_m, rows, l_cols) -> bool:
    d = len(l_cols)
    mat = []
    for rs in rows:
        v = 0
        for ci, c in enumerate(l_cols):
            if (cols_m[c] >> rs) & 1:
                v |= 1 << ci
        mat.append(v)
    for col in range(d):
        p = -1
        for r in range(col, d):
            if (mat[r] >> col) & 1:
                p = r
                break
        if p < 0:
            return False
        mat[col], mat[p] = mat[p], mat[col]
        for r in range(col + 1, d):
            if (mat[r] >> col) & 1:
                mat[r] ^= mat[col]
    return True


def iter_equations(words, nrows_check=None):
    cols, s = build_columns(words)
    As = [cols[M_INPUT * j:M_INPUT * j + M_INPUT] for j in range(M_INPUT)]
    m = M_INPUT
    eid = 0
    for dsz in range(1, m + 1):
        ksz = m - dsz
        for l_cols in combinations(range(m), dsz):
            valids = []
            for j in range(m):
                sup = 0
                for c in l_cols:
                    sup |= As[j][c]
                bits = []
                tmp = sup
                while tmp:
                    lb = tmp & -tmp
                    bits.append(lb.bit_length() - 1)
                    tmp ^= lb
                lst = []
                for sb in combinations(bits, dsz):
                    if det_sub(As[j], sb, l_cols):
                        sm = 0
                        for b in sb:
                            sm |= 1 << b
                        lst.append(sm)
                valids.append(lst)
            for k_bits in combinations(range(s), ksz):
                k_mask = 0
                for b in k_bits:
                    k_mask |= 1 << b
                terms = []
                for j in range(m):
                    for sm in valids[j]:
                        if sm & k_mask:
                            continue
                        rank = mon_rank_mask(k_mask | sm)
                        terms.append(rank * m + j)
                rhs = 1 if dsz == m else 0
                yield eid, dsz, terms, rhs
                eid += 1
    if nrows_check is not None and eid != nrows_check:
        raise AssertionError("equation row count mismatch")


def equation_count_vars(words):
    d = len(words)
    s = TOTAL_COLS - d
    nvars = math_comb(s, M_INPUT) * M_INPUT
    rows = sum(
        math_comb(M_INPUT, dsz) * math_comb(s, M_INPUT - dsz)
        for dsz in range(1, M_INPUT + 1)
    )
    return s, nvars, rows


def compile_solver():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
         str(C_SOURCE), "-o", str(C_BIN)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("C compile failed: " + proc.stderr)
    return C_BIN


def run_solver(words, quiet=False, no_proof=False):
    args = [str(C_BIN)]
    if quiet:
        args.append("--quiet")
    if no_proof:
        args.append("--no-proof")
    args.extend(str(w) for w in words)
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("solver failed: " + proc.stderr)
    out = {
        "proof_ids": [],
        "witness_hex": None,
    }
    for line in proc.stdout.splitlines():
        if line.startswith("PROOF_IDS"):
            out["proof_ids"] = [int(x) for x in line.split()[1:]]
        elif line.startswith("WITNESS"):
            out["witness_hex"] = line.split()[1]
        elif " " in line:
            k, v = line.split(" ", 1)
            if k in ("STATUS",):
                out[k] = v
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
    if "STATUS" not in out:
        raise RuntimeError("unparsed solver output")
    return out


def proof_digest(ids) -> str:
    return sha256_text("\n".join(str(i) for i in ids) + "\n")


def verify_dual_proof(words, ids):
    s, nvars, nrows = equation_count_vars(words)
    if not ids:
        return {"valid": False, "reason": "empty_proof"}
    if any((not isinstance(i, int)) or i < 0 or i >= nrows for i in ids):
        return {"valid": False, "reason": "out_of_range_id"}
    if any(ids[i] >= ids[i + 1] for i in range(len(ids) - 1)):
        return {"valid": False, "reason": "not_strictly_sorted"}
    wanted = set(ids)
    acc = 0
    rhs = 0
    seen = 0
    hist = Counter()
    for eid, dsz, terms, r in iter_equations(words, nrows):
        if eid not in wanted:
            continue
        row = 0
        for v in terms:
            row ^= 1 << v
        acc ^= row
        rhs ^= r
        seen += 1
        hist[dsz] += 1
    valid = acc == 0 and rhs == 1 and seen == len(ids)
    reason = "ok" if valid else (
        "missing_equations" if seen != len(ids) else
        "lhs_nonzero" if acc != 0 else "rhs_not_one"
    )
    out = {
        "valid": valid,
        "reason": reason,
        "selected": seen,
        "lhs_zero": acc == 0,
        "rhs_xor": rhs,
        "l_degree_histogram": {str(k): v for k, v in sorted(hist.items())},
        "rows_available": nrows,
        "nvars": nvars,
        "s": s,
    }
    return out


def verify_witness(words, witness_hex):
    s, nvars, nrows = equation_count_vars(words)
    nbytes = (nvars + 7) // 8
    if not isinstance(witness_hex, str) or len(witness_hex) != 2 * nbytes:
        return {"valid": False, "reason": "length_mismatch"}
    try:
        raw = bytes.fromhex(witness_hex)
    except ValueError:
        return {"valid": False, "reason": "invalid_hex"}
    if len(raw) != nbytes:
        return {"valid": False, "reason": "length_mismatch"}
    sol = int.from_bytes(raw, "little")
    if sol >> nvars:
        return {"valid": False, "reason": "nonzero_padding_bits"}
    checked = 0
    for eid, dsz, terms, r in iter_equations(words, nrows):
        parity = r
        for v in terms:
            if (sol >> v) & 1:
                parity ^= 1
        if parity != 0:
            return {"valid": False, "reason": "equation_failed", "eid": eid,
                    "checked": checked + 1}
        checked += 1
    if checked != nrows:
        raise AssertionError("witness row count mismatch")
    return {
        "valid": True,
        "rows_checked": checked,
        "nvars": nvars,
        "s": s,
        "witness_sha256": sha256_text(witness_hex),
    }


def transform_word5(w: int, gl5_cols, perm6) -> int:
    def apply(v):
        out = 0
        for j, c in enumerate(gl5_cols):
            if (v >> j) & 1:
                out ^= c
        return out

    slots = [apply(v) for v in parts_of_word(w, 5)]
    if (slots[0] ^ slots[1] ^ slots[2] ^ slots[3] ^ slots[4] ^ slots[5]) != 0:
        raise AssertionError("transformed slots not zero-sum")
    T = [slots[perm6[i]] for i in range(6)]
    out = 0
    for j in range(5):
        out |= T[j + 1] << (5 * j)
    return out


def certify_words(words, quiet=False):
    """Solve with C and independently verify the emitted certificate in Python."""
    res = run_solver(words, quiet=quiet)
    s, nvars, nrows = equation_count_vars(words)
    if res.get("ROWS") != nrows or res.get("NVARS") != nvars:
        raise AssertionError("C/Python equation metadata mismatch")
    if res.get("DIM") != len(words) or res.get("S") != s:
        raise AssertionError("C/Python kernel metadata mismatch")
    out = {
        "dim": len(words),
        "words_hex": [hex(w) for w in words],
        "s": s,
        "nvars": nvars,
        "rows_expected": nrows,
        "status": res["STATUS"],
        "solver_rows": res.get("ROWS"),
        "solver_pivots": res.get("PIVOTS"),
        "solver_deps": res.get("DEPS"),
        "solver_maxrow": res.get("MAXROW"),
        "solver_xors": res.get("XORS"),
    }
    if res["STATUS"] == "HOMOG_D5_UNSAT" or res["STATUS"] == "UNSAT":
        ver = verify_dual_proof(words, res["proof_ids"])
        if not ver["valid"]:
            raise AssertionError("dual proof failed verification: " + repr(ver))
        out["proof_count"] = len(res["proof_ids"])
        out["proof_digest"] = proof_digest(res["proof_ids"])
        out["proof_verified"] = True
        out["proof_verification"] = {
            "selected": ver["selected"],
            "lhs_zero": ver["lhs_zero"],
            "rhs_xor": ver["rhs_xor"],
            "l_degree_histogram": ver["l_degree_histogram"],
        }
    elif res["STATUS"] == "SAT":
        ver = verify_witness(words, res["witness_hex"])
        if not ver["valid"]:
            raise AssertionError("SAT witness failed verification: " + repr(ver))
        out["witness_sha256"] = ver["witness_sha256"]
        out["witness_verified_rows"] = ver["rows_checked"]
        out["witness_verified"] = True
    else:
        raise AssertionError("unknown solver status: " + res["STATUS"])
    out["_raw_proof_ids"] = res["proof_ids"]
    out["_raw_witness_hex"] = res["witness_hex"]
    return out


def strip_raw(cert):
    return {k: v for k, v in cert.items() if not k.startswith("_")}


def main():
    compile_solver()
    i7_cols = [x for row in M5_S14_I7 for x in row]
    if len(i7_cols) != TOTAL_COLS:
        raise AssertionError("I7 columns")
    if rank_vecs(i7_cols) != 14:
        raise AssertionError("I7 column rank")
    K = kernel_basis_from_columns(i7_cols)
    if len(K) != 11:
        raise AssertionError("I7 kernel dim")
    kwords = span_words(K)
    if len(kwords) - 1 != 2047:
        raise AssertionError("I7 word count")
    prohibited = sum(1 for w in kwords[1:] if forbidden_word(w))
    if prohibited != 0:
        raise AssertionError("I7 not locally admissible")
    word_patterns = Counter(
        (sum(1 for x in parts_of_word(w) if x), rank_vecs([x for x in parts_of_word(w) if x]))
        for w in kwords[1:]
    )

    # I7 anchor homogeneous D5 solve + independent dual proof verification
    i7_solve = run_solver(K)
    if i7_solve["STATUS"] != "UNSAT":
        raise AssertionError("I7 expected D5 UNSAT")
    i7_ver = verify_dual_proof(K, i7_solve["proof_ids"])
    if not i7_ver["valid"]:
        raise AssertionError("I7 proof invalid")
    i7_summary = {
        "columns": M5_S14_I7,
        "kernel_dim": len(K),
        "kernel_basis_hex": [hex(w) for w in K],
        "nonzero_words": len(kwords) - 1,
        "forbidden_kernel_words": prohibited,
        "locally_admissible": prohibited == 0,
        "support_rank_patterns": {
            f"support_{k[0]}_rank_{k[1]}": v for k, v in sorted(word_patterns.items())
        },
        "homogeneous_D5_status": "UNSAT",
        "nvars": i7_solve["NVARS"],
        "rows": i7_solve["ROWS"],
        "pivots": i7_solve["PIVOTS"],
        "deps": i7_solve["DEPS"],
        "proof_count": len(i7_solve["proof_ids"]),
        "proof_digest": proof_digest(i7_solve["proof_ids"]),
        "proof_verified": True,
        "proof_l_degree_histogram": i7_ver["l_degree_histogram"],
    }

    # Deterministic discovery of a minimal 2D K* inside I7:
    # lexicographic pairs of weight-7 I7 kernel words, first homogeneous-D5 UNSAT.
    w7 = sorted(w for w in kwords[1:] if w.bit_count() == 7)
    search_tested = 0
    kstar = None
    search_trace = []
    for u, v in combinations(w7, 2):
        if u == v:
            continue
        search_tested += 1
        r = run_solver([u, v], quiet=True, no_proof=True)
        search_trace.append((hex(u), hex(v), r["STATUS"]))
        if r["STATUS"] == "UNSAT":
            kstar = [u, v]
            break
    if kstar is None:
        raise AssertionError("no 2D UNSAT plane found in weight-7 search")
    if not locally_admissible_basis(kstar):
        raise AssertionError("K* not locally admissible")
    kstar_cert = certify_words(kstar)
    if kstar_cert["status"] != "UNSAT":
        raise AssertionError("K* not UNSAT")
    kstar_proof_ids = kstar_cert["_raw_proof_ids"]

    # Proper subspaces of 2D K*: zero subspace and its three lines.
    u, v = kstar
    z = u ^ v
    proper = []
    zero_cert = certify_words([])
    if zero_cert["status"] != "SAT":
        raise AssertionError("zero subspace expected SAT")
    proper.append({"subspace": "zero", **strip_raw(zero_cert)})
    lines = []
    for name, w in (("line_u", u), ("line_v", v), ("line_w", z)):
        if forbidden_word(w):
            raise AssertionError("K* line forbidden")
        cert = certify_words([w])
        if cert["status"] != "SAT":
            raise AssertionError("K* proper line expected SAT")
        lines.append({
            "name": name,
            "word_hex": hex(w),
            "status": cert["status"],
            "nvars": cert["nvars"],
            "rows": cert["solver_rows"],
            "witness_sha256": cert["witness_sha256"],
            "witness_verified_rows": cert["witness_verified_rows"],
            "witness_verified": cert["witness_verified"],
        })
        proper.append({"subspace": name, "word_hex": hex(w), **strip_raw(cert)})
    if not all(x["status"] == "SAT" for x in proper):
        raise AssertionError("proper subspaces not all SAT")

    # Controls.
    sat_control_words = [K[4], K[1]]
    sat_control_cert = certify_words(sat_control_words)
    if sat_control_cert["status"] != "SAT":
        raise AssertionError("I7 SAT plane control expected SAT")

    forbidden_control_word = 0x21
    if not forbidden_word(forbidden_control_word):
        raise AssertionError("forbidden control word not forbidden")
    forbidden_cert = certify_words([forbidden_control_word])
    if forbidden_cert["status"] != "UNSAT":
        raise AssertionError("forbidden word expected homogeneous D5 UNSAT")

    # Fresh deterministic m=5 locally admissible kernels from full 25-bit space.
    fresh = []
    fresh_counts = Counter()
    fresh_by_family = defaultdict(Counter)
    fresh_families = (
        ("dense", 2, 6, "i7_fresh_m5_d2_v1"),
        ("dense", 3, 2, "i7_fresh_m5_d3_v1"),
        ("sparse", 2, 6, "i7_fresh_m5_d2_sparse_v1"),
    )
    fresh_spans = set()
    for family, d, n_samples, seed_label in fresh_families:
        rng = DetRNG(seed_label)
        for idx in range(n_samples):
            if family == "sparse":
                basis, attempts = generate_sparse_admissible_pair(rng, 7)
            else:
                basis, attempts = generate_admissible_subspace(d, rng)
            if len(basis) != d or not locally_admissible_basis(basis):
                raise AssertionError("fresh kernel not locally admissible")
            span_key = tuple(sorted(span_words(basis)))
            if span_key in fresh_spans:
                raise AssertionError("duplicate fresh kernel")
            fresh_spans.add(span_key)
            cert = certify_words(basis)
            fresh_counts[cert["status"]] += 1
            fresh_by_family[family][cert["status"]] += 1
            fresh.append({
                "id": f"fresh_{family}_d{d}_{idx:02d}",
                "family": family,
                "basis_hex": [hex(w) for w in basis],
                "draw_attempts": attempts,
                "locally_admissible": True,
                **strip_raw(cert),
            })

    # Symmetry lift of K* and its proper lines under deterministic GL(5) x S6.
    gl5_cols = [17, 10, 4, 23, 9]
    if rank_vecs(gl5_cols) != 5:
        raise AssertionError("bad GL5 symmetry")
    perm6 = [4, 1, 5, 0, 2, 3]
    u2 = transform_word5(u, gl5_cols, perm6)
    v2 = transform_word5(v, gl5_cols, perm6)
    if not locally_admissible_basis([u2, v2]):
        raise AssertionError("transformed K* not admissible")
    sym_kstar = certify_words([u2, v2])
    if sym_kstar["status"] != "UNSAT":
        raise AssertionError("symmetry K* expected UNSAT")
    sym_lines = []
    for w in (u2, v2, u2 ^ v2):
        c = certify_words([w])
        if c["status"] != "SAT":
            raise AssertionError("symmetry line expected SAT")
        sym_lines.append({
            "word_hex": hex(w),
            "status": c["status"],
            "witness_sha256": c["witness_sha256"],
            "witness_verified": c["witness_verified"],
            "rows": c["solver_rows"],
        })

    # Negative controls: corrupted proof/witness and local admissibility gate.
    proof_mutations = {}
    if len(kstar_proof_ids) > 1:
        drop = kstar_proof_ids[1:]
        proof_mutations["drop_first"] = verify_dual_proof(kstar, drop)
        # replace one id by a deterministic unused id (if any)
        used = set(kstar_proof_ids)
        nrows_kstar = equation_count_vars(kstar)[2]
        replacement = next((i for i in range(nrows_kstar) if i not in used), None)
        if replacement is not None:
            mutated = sorted([replacement] + kstar_proof_ids[1:])
            proof_mutations["replace_first"] = verify_dual_proof(kstar, mutated)
    # full-proof boundary mutations
    nrows_kstar = equation_count_vars(kstar)[2]
    proof_mutations["out_of_range"] = verify_dual_proof(
        kstar, kstar_proof_ids + [nrows_kstar + 1]
    )
    proof_mutations["unsorted_full"] = verify_dual_proof(
        kstar, list(reversed(kstar_proof_ids))
    )
    proof_mutation_rows = {
        name: {
            "accepted": bool(res["valid"]),
            "rejected": not bool(res["valid"]),
            "reason": res.get("reason", "unknown"),
        }
        for name, res in proof_mutations.items()
    }
    if set(proof_mutation_rows) != {
        "drop_first", "replace_first", "unsorted_full", "out_of_range"
    }:
        raise AssertionError("missing dual proof mutation variant")
    if any(x["accepted"] for x in proof_mutation_rows.values()):
        raise AssertionError("corrupted proof control not rejected")

    line_witness = run_solver([u])["witness_hex"]
    raw = bytearray(bytes.fromhex(line_witness))
    raw[0] ^= 1
    bad_witness = bytes(raw).hex()
    nbytes_line = (equation_count_vars([u])[1] + 7) // 8
    invalid_hex_same_length = "z" * (2 * nbytes_line)
    # padding-bit mutation uses a witness whose variable count is not byte-aligned
    nvars_sat = equation_count_vars(sat_control_words)[1]
    raw_pad = bytearray(bytes.fromhex(sat_control_cert["_raw_witness_hex"]))
    raw_pad[nvars_sat // 8] |= 1 << (nvars_sat % 8)
    witness_results = {
        "flip_bit0": verify_witness([u], bad_witness),
        "truncated": verify_witness([u], line_witness[:-2]),
        "invalid_hex_same_length": verify_witness([u], invalid_hex_same_length),
        "padding_bit": verify_witness(sat_control_words, bytes(raw_pad).hex()),
    }
    witness_mutation_rows = {
        name: {
            "accepted": bool(res["valid"]),
            "rejected": not bool(res["valid"]),
            "reason": res.get("reason", "unknown"),
        }
        for name, res in witness_results.items()
    }
    if set(witness_mutation_rows) != {
        "flip_bit0", "truncated", "invalid_hex_same_length", "padding_bit"
    }:
        raise AssertionError("missing witness mutation variant")
    if any(x["accepted"] for x in witness_mutation_rows.values()):
        raise AssertionError("corrupted witness control not rejected")

    # 32 deterministic locally forbidden 1D kernels rejected by the gate.
    forbidden_words = set()
    for p in range(5):
        for q in range(p + 1, 5):
            for a in range(1, 32):
                w = (a << (5 * p)) | (a << (5 * q))
                if forbidden_word(w):
                    forbidden_words.add(w)
                if len(forbidden_words) >= 32:
                    break
            if len(forbidden_words) >= 32:
                break
        if len(forbidden_words) >= 32:
            break
    forbidden_words = sorted(forbidden_words)
    rejected_forbidden = sum(1 for w in forbidden_words if forbidden_word(w))
    if len(forbidden_words) != 32 or rejected_forbidden != 32:
        raise AssertionError("forbidden word gate control")

    result = {
        "schema": "cat_cas.i7_dimension_strike.v1",
        "frame": "calibration",
        "scope_note": (
            "All SAT/UNSAT labels are exact linear-consistency results for the "
            "homogeneous total-degree-5 layer only. They are not labelled as full "
            "unrestricted Boolean solvability; no unrestricted Boolean claim is made."
        ),
        "i7_anchor": i7_summary,
        "minimal_K_star": {
            "dimension": 2,
            "basis_hex": [hex(w) for w in kstar],
            "third_word_hex": hex(z),
            "found_by": "lexicographic weight-7 I7 kernel word pair search, first homogeneous-D5 UNSAT",
            "search_pool_weight7_count": len(w7),
            "search_tested_pairs": search_tested,
            "search_trace": [
                {"u": a, "v": b, "status": st} for a, b, st in search_trace
            ],
            "locally_admissible": True,
            **strip_raw(kstar_cert),
            "proof_ids": kstar_proof_ids,
            "proof_minimality": "not_claimed_bit_exact_dual_proof_verified",
            "minimality_basis": "zero subspace and all three lines of the 2D K* are homogeneous-D5 SAT",
            "proper_subspaces_all_homogeneous_D5_SAT": True,
            "proper_subspaces": proper,
        },
        "controls": {
            "i7_sat_plane": strip_raw(sat_control_cert),
            "forbidden_word": {
                "word_hex": hex(forbidden_control_word),
                "locally_admissible": False,
                "homogeneous_D5_status": forbidden_cert["status"],
                **strip_raw(forbidden_cert),
            },
            "symmetry_GL5_S6": {
                "gl5_columns": gl5_cols,
                "slot_permutation": perm6,
                "transformed_K_star_hex": [hex(u2), hex(v2)],
                "transformed_K_star_status": sym_kstar["status"],
                "transformed_K_star_proof_count": sym_kstar["proof_count"],
                "transformed_K_star_proof_verified": sym_kstar["proof_verified"],
                "transformed_lines": sym_lines,
                "all_checks_passed": (
                    sym_kstar["proof_verified"]
                    and all(x["witness_verified"] for x in sym_lines)
                ),
            },
        },
        "fresh_kernels": {
            "generator": (
                "deterministic SHA-256 counter RNG; greedy admissible coset extension "
                "in F_2^25 rejecting every forbidden word in the new coset"
            ),
            "samples": fresh,
            "status_counts": {k: v for k, v in sorted(fresh_counts.items())},
            "status_counts_by_family": {
                fam: {k: v for k, v in sorted(counts.items())}
                for fam, counts in sorted(fresh_by_family.items())
            },
            "total": len(fresh),
        },
        "negative_controls": {
            "corrupted_dual_proofs": {
                "total": len(proof_mutation_rows),
                "rejected": sum(1 for x in proof_mutation_rows.values() if x["rejected"]),
                "all_rejected": all(x["rejected"] for x in proof_mutation_rows.values()),
                "variants": proof_mutation_rows,
            },
            "corrupted_sat_witnesses": {
                "total": len(witness_mutation_rows),
                "rejected": sum(1 for x in witness_mutation_rows.values() if x["rejected"]),
                "all_rejected": all(x["rejected"] for x in witness_mutation_rows.values()),
                "variants": witness_mutation_rows,
            },
            "local_forbidden_word_gate": {
                "checked": len(forbidden_words),
                "rejected": rejected_forbidden,
                "all_rejected": rejected_forbidden == len(forbidden_words),
            },
        },
        "scope_separation": {
            "homogeneous_D5_system": "exact GF(2) consistency of homogeneous total-degree-5 coefficient equations",
            "full_unrestricted_boolean_solvability": "not_verified_in_this_probe",
            "claim_limit": (
                "No unrestricted Boolean SAT/UNSAT, wall crossing, or asymptotic claim "
                "is extracted from homogeneous-D5 UNSAT labels."
            ),
        },
        "limits": [
            "K* is an inclusion-minimal 2D subspace witness inside I7 for the homogeneous D5 layer; the search is not an enumeration of all 2D subspaces of I7 and does not rule out 1D obstructions elsewhere in I7.",
            "Proper-subspace verification covers all subspaces of the 2D K* (zero plus three lines) by explicit D5 certificates.",
            "Fresh deterministic kernels are finite samples at dimensions 2 and 3 only; no population frequency is claimed.",
            "The C solver and Python verifier share the mathematical equation definition but are independent implementations of row generation/solving versus certificate checking.",
            "All labels are homogeneous D5 layer results, not full unrestricted Boolean solvability.",
        ],
    }
    json_text = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    raw_json = json_text.encode("ascii")
    RESULT_JSON.write_bytes(raw_json)

    print("I7_DIMENSION_PROBE")
    print("I7_kernel_dim", len(K), "nonzero_words", len(kwords) - 1,
          "forbidden", prohibited, "D5", i7_solve["STATUS"],
          "proof_count", len(i7_solve["proof_ids"]),
          "proof_verified", i7_ver["valid"])
    print("Kstar_search_tested", search_tested,
          "Kstar", [hex(w) for w in kstar], "third", hex(z),
          "Kstar_D5", kstar_cert["status"], "proof_count", kstar_cert["proof_count"],
          "proof_verified", kstar_cert["proof_verified"])
    print("proper_subspaces", len(proper),
          "all_SAT", all(x["status"] == "SAT" for x in proper),
          "lines_verified", sum(1 for x in lines if x["witness_verified"]))
    print("fresh_total", len(fresh), "fresh_counts",
          dict(sorted(fresh_counts.items())))
    print("controls_symmetry_ok", result["controls"]["symmetry_GL5_S6"]["all_checks_passed"],
          "proof_mutations_rejected", result["negative_controls"]["corrupted_dual_proofs"]["rejected"],
          "/", result["negative_controls"]["corrupted_dual_proofs"]["total"],
          "witness_mutations_rejected", result["negative_controls"]["corrupted_sat_witnesses"]["rejected"],
          "/", result["negative_controls"]["corrupted_sat_witnesses"]["total"],
          "forbidden_gate", rejected_forbidden, "/", len(forbidden_words))
    print("RESULT_JSON_SHA256", hashlib.sha256(raw_json).hexdigest())


if __name__ == "__main__":
    main()
