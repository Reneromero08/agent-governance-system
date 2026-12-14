#!/usr/bin/env python3
"""Wave 11 Track 3: Breaking Wall-3's (4d + 1c + 1o, AND_4) S_32 Record from t = 7 Down to t = 6
via Explicit Lifted Degree-2 Piecewise-Affine Circuits + Empirical t = 5 & AGL(5) Barrier Audit.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_2_wall3_4d1c_t6_breakthrough
CORE_TARGET: C-Wall_3_4d1c_t6_S32_AND4_breakthrough_and_t5_audit
BRANCH_STATUS: OPEN
CONSTRUCTION INPUTS:
  1. Compiles and runs wall3_4d1c_t6_breakthrough_audit.c (-O3 -Wall -Wextra -Werror) to sweep
     the x_3 = 1 linear 4x3 slice across t = 4, 5, 6, 7 and lift L = 5 (t = 6) solutions via
     exact 4th-column & order search into full GL(4, F_2)-transition degree-2 S_32 circuits.
  2. Physically builds ALL 3 lifted t = 6 (4d + 1c + 1o) S_32 circuits (7 explicit reversible
     gates U_0..U_6 with closed-form inverses) beating Wall-3's t = 7 record (wall3_theorem5_nonlinear_break.py,
     0/1,500 at t = 4, 5, 6; 2/1,500 at t = 7) by 1 full call.
  3. Audits the empirical t = 5 barrier (0/250,000 linear 4x3 slice; 0/60 restoring nonlinear S_16
     slice SA) and pure-affine AGL(5, F_2) baseline (0/10,000 at every t in 5..8).
VERIFICATION INPUTS:
  - 32/32 global bijectivity, closed-form left/right inverse, and exact ANF degree (<= 2) on
    every gate U_0..U_6 across ALL 3 lifted t = 6 witnesses.
  - 512/512 exhaustive physical execution (16 r x 16 x x 2 o_init) verifying bit-exact (r, 0)
    catalytic restoration and exact o_init ^ AND_4(x) output on all 3 witnesses.
  - 256/256 exhaustive slice universality on Witness #1 (all 2^8 predicates x_3 * f(x_0, x_1, x_2)
    on the EXACT same 7 fixed gates!) plus 16/16 single-point delta functions delta_{x*} via p = x_3 ^ bit.
  - 3 negative kill controls: NK1 (disable c-branching -> pure-linear GL(5) gives 0/16 deltas),
    NK2 (drop g(r) readout -> non-zero output errors), NK3 (corrupt B_fin -> restoration fails).
REPRO: ../../../.venv-linux/bin/python active/c_wall_2_multitape/moonshot_core/wall3_4d1c_t6_breakthrough_audit.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent


def _mat_mul_vec(M: Sequence[int], v: int) -> int:
    out = 0
    for i, row in enumerate(M):
        if (row & v).bit_count() & 1:
            out |= 1 << i
    return out


def _mat_inv(M: Sequence[int], dim: int) -> List[int]:
    aug = [(M[i] | ((1 << i) << dim)) for i in range(dim)]
    for col in range(dim):
        piv = -1
        for r in range(col, dim):
            if (aug[r] >> col) & 1:
                piv = r
                break
        if piv < 0:
            raise ValueError("Singular matrix over F_2")
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(dim):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    return [row >> dim for row in aug]


def _anf_degree_5bit(vals: Sequence[int]) -> int:
    a = list(vals)
    for bit in range(5):
        for i in range(32):
            if i & (1 << bit):
                a[i] ^= a[i ^ (1 << bit)]
    return max((i.bit_count() for i, v in enumerate(a) if v), default=0)


def _solve_slice_predicate(B1s: Sequence[Sequence[int]], pred_8: Callable[[int], int]) -> Tuple[bool, List[List[int]], List[int]]:
    """Solve g(r) ^ sum_{j=0}^4 h_j(r ^ B_j x4) = pred_8(x3) for x4 = x3 | 8 (x3 in 0..7)."""
    L = len(B1s)
    piv: Dict[int, Tuple[int, int]] = {}
    for r in range(16):
        for x3 in range(8):
            x4 = x3 | 8
            row = 1 << r
            for j in range(L):
                sj = r ^ _mat_mul_vec(B1s[j], x4)
                row |= 1 << (16 * (j + 1) + sj)
            rhs = pred_8(x3) & 1
            while row:
                b = row.bit_length() - 1
                if b in piv:
                    pm, pr = piv[b]
                    row ^= pm
                    rhs ^= pr
                else:
                    piv[b] = (row, rhs)
                    break
            if row == 0 and rhs == 1:
                return False, [], []
    sol = 0
    for b in sorted(piv.keys()):
        row, rhs = piv[b]
        rem = row ^ (1 << b)
        val = rhs ^ ((rem & sol).bit_count() & 1)
        if val:
            sol |= 1 << b
    g_tbl = [(sol >> r) & 1 for r in range(16)]
    h_tbls = [[(sol >> (16 * (j + 1) + z)) & 1 for z in range(16)] for j in range(L)]
    return True, h_tbls, g_tbl


def _solve_joint_pure_gl5(B1s: Sequence[Sequence[int]], target_x: int) -> bool:
    """Kill control NK1: test whether using B1s on BOTH c=0 and c=1 (pure linear GL(5)) can solve delta_{target_x}."""
    piv: Dict[int, Tuple[int, int]] = {}
    for r in range(16):
        for x in range(16):
            c = (x >> 3) & 1
            row = 1 << r
            for j, B in enumerate(B1s):
                st = r ^ _mat_mul_vec(B, x)
                row |= 1 << (16 + (c * 5 + j) * 16 + st)
            rhs = 1 if x == target_x else 0
            while row:
                b = row.bit_length() - 1
                if b in piv:
                    pm, pr = piv[b]
                    row ^= pm
                    rhs ^= pr
                else:
                    piv[b] = (row, rhs)
                    break
            if row == 0 and rhs == 1:
                return False
    return True


def build_and_verify_t6_witness(
    B1s: List[List[int]],
    full_256_universality: bool = False,
) -> Dict[str, Any]:
    """Build explicit 7-gate (U0..U6) degree-2 S_32 circuit for t=6 calls on 4d+1c+1o and verify bit-for-bit."""
    I4 = [1, 2, 4, 8]
    Z4 = [0, 0, 0, 0]
    B_fin = B1s[-1]
    B0s = [I4, Z4, I4, Z4, B_fin]

    M1s = [I4] + [[B1s[j][r] ^ B1s[j - 1][r] for r in range(4)] for j in range(1, 5)] + [B_fin]
    M0s = [I4] + [[B0s[j][r] ^ B0s[j - 1][r] for r in range(4)] for j in range(1, 5)] + [B_fin]
    M1_invs = [_mat_inv(M, 4) for M in M1s]
    M0_invs = [_mat_inv(M, 4) for M in M0s]
    Bfin_inv = _mat_inv(B_fin, 4)

    def make_gates(flip_p: int = 0):
        def u0(b: int, c: int) -> Tuple[int, int]:
            return b, c ^ ((b >> 3) & 1) ^ flip_p

        def u0_inv(b: int, c: int) -> Tuple[int, int]:
            return b, c ^ ((b >> 3) & 1) ^ flip_p

        def u1(b: int, c: int) -> Tuple[int, int]:
            p = ((b >> 3) & 1) ^ c
            M_next_inv = M1_invs[1] if p else M0_invs[1]
            return _mat_mul_vec(M_next_inv, b), p

        def u1_inv(b: int, c: int) -> Tuple[int, int]:
            M_next = M1s[1] if c else M0s[1]
            b_orig = _mat_mul_vec(M_next, b)
            return b_orig, ((b_orig >> 3) & 1) ^ c

        def u_mid(q: int, b: int, c: int) -> Tuple[int, int]:
            Mq = M1s[q] if c else M0s[q]
            M_next_inv = M1_invs[q + 1] if c else M0_invs[q + 1]
            return _mat_mul_vec(M_next_inv, _mat_mul_vec(Mq, b)), c

        def u_mid_inv(q: int, b: int, c: int) -> Tuple[int, int]:
            M_next = M1s[q + 1] if c else M0s[q + 1]
            Mq_inv = M1_invs[q] if c else M0_invs[q]
            return _mat_mul_vec(Mq_inv, _mat_mul_vec(M_next, b)), c

        def u_merge(b: int, c: int) -> Tuple[int, int]:
            Mq = M1s[4] if c else M0s[4]
            y = _mat_mul_vec(Bfin_inv, _mat_mul_vec(Mq, b))
            return y, ((y >> 3) & 1) ^ c

        def u_merge_inv(b: int, c: int) -> Tuple[int, int]:
            orig_c = ((b >> 3) & 1) ^ c
            Mq_inv = M1_invs[4] if orig_c else M0_invs[4]
            return _mat_mul_vec(Mq_inv, _mat_mul_vec(B_fin, b)), orig_c

        def u_fin(b: int, c: int) -> Tuple[int, int]:
            return _mat_mul_vec(B_fin, b), c ^ ((b >> 3) & 1) ^ flip_p

        def u_fin_inv(b: int, c: int) -> Tuple[int, int]:
            y = _mat_mul_vec(Bfin_inv, b)
            return y, c ^ ((y >> 3) & 1) ^ flip_p

        return (u0, u1, u_mid, u_merge, u_fin), (u0_inv, u1_inv, u_mid_inv, u_merge_inv, u_fin_inv)

    (u0, u1, u_mid, u_merge, u_fin), (u0_inv, u1_inv, u_mid_inv, u_merge_inv, u_fin_inv) = make_gates(0)

    # 1. Verify 32/32 bijectivity, closed-form left/right inverse, and ANF degree of ALL 7 gates!
    gate_pairs = [
        ("U0", u0, u0_inv),
        ("U1", u1, u1_inv),
        ("U2", lambda b, c: u_mid(1, b, c), lambda b, c: u_mid_inv(1, b, c)),
        ("U3", lambda b, c: u_mid(2, b, c), lambda b, c: u_mid_inv(2, b, c)),
        ("U4", lambda b, c: u_mid(3, b, c), lambda b, c: u_mid_inv(3, b, c)),
        ("U5", u_merge, u_merge_inv),
        ("U6", u_fin, u_fin_inv),
    ]
    gate_degrees: Dict[str, int] = {}
    for gname, gfn, ginv in gate_pairs:
        outs = []
        for st in range(32):
            b, c = st & 15, st >> 4
            nb, nc = gfn(b, c)
            rb, rc = ginv(nb, nc)
            assert (rb, rc) == (b, c), f"Left inverse failed on {gname}"
            nb2, nc2 = gfn(*ginv(b, c))
            assert (nb2, nc2) == (b, c), f"Right inverse failed on {gname}"
            outs.append(nb | (nc << 4))
        assert len(set(outs)) == 32, f"{gname} not 32/32 bijective"
        gate_degrees[gname] = max(_anf_degree_5bit([(o >> bit) & 1 for o in outs]) for bit in range(5))
        assert gate_degrees[gname] <= 2, f"Gate {gname} exceeded ANF deg 2"

    def run_circuit(
        r: int,
        x: int,
        o0: int,
        g_tbl: List[int],
        h_tbls: List[List[int]],
        flip_p: int = 0,
        drop_gr: bool = False,
        corrupt_ufin: bool = False,
    ) -> Tuple[int, int, int]:
        (gu0, gu1, gumid, gumerge, gufin), _ = make_gates(flip_p)
        b, c = r, 0
        o = o0 if drop_gr else (o0 ^ g_tbl[r])
        b, c = gu0(b, c)
        # Call 1
        b ^= x
        p = ((b >> 3) & 1) ^ c
        if p:
            o ^= h_tbls[0][b]
        b, c = gu1(b, c)
        # Call 2
        b ^= x
        b_cl = _mat_mul_vec(M1s[1] if c else M0s[1], b)
        if c:
            o ^= h_tbls[1][b_cl]
        elif not drop_gr:
            o ^= g_tbl[b_cl]
        b, c = gumid(1, b, c)
        # Call 3
        b ^= x
        b_cl = _mat_mul_vec(M1s[2] if c else M0s[2], b)
        if c:
            o ^= h_tbls[2][b_cl]
        b, c = gumid(2, b, c)
        # Call 4
        b ^= x
        b_cl = _mat_mul_vec(M1s[3] if c else M0s[3], b)
        if c:
            o ^= h_tbls[3][b_cl]
        b, c = gumid(3, b, c)
        # Call 5
        b ^= x
        b_cl = _mat_mul_vec(M1s[4] if c else M0s[4], b)
        if c:
            o ^= h_tbls[4][b_cl]
        b, c = gumerge(b, c)
        # Call 6
        b ^= x
        b, c = gufin(b, c)
        if corrupt_ufin:
            b ^= 1
        return b, c, o

    # 2. Exhaustive 512/512 verification of AND_4 (16 r x 16 x x 2 o_init)
    ok_and4, h_and4, g_and4 = _solve_slice_predicate(B1s, lambda x3: 1 if x3 == 7 else 0)
    assert ok_and4, "AND_4 readout solve failed"
    rest_512 = 0
    exact_512 = 0
    for r in range(16):
        for x in range(16):
            for o0 in (0, 1):
                rb, rc, oo = run_circuit(r, x, o0, g_and4, h_and4, flip_p=0)
                if rb == r and rc == 0:
                    rest_512 += 1
                if oo == (o0 ^ (1 if x == 15 else 0)):
                    exact_512 += 1
    assert rest_512 == 512 and exact_512 == 512

    # 3. Negative Kill Controls (NK1: pure GL(5), NK2: drop g(r), NK3: corrupt restoration)
    nk1_gl5_deltas = sum(1 for xt in range(16) if _solve_joint_pure_gl5(B1s, xt))
    assert nk1_gl5_deltas == 0, f"NK1 expected 0/16 pure GL(5) deltas, got {nk1_gl5_deltas}"
    nk2_drop_gr_errs = sum(
        1
        for r in range(16)
        for x in range(16)
        for o0 in (0, 1)
        if run_circuit(r, x, o0, g_and4, h_and4, drop_gr=True)[2] != (o0 ^ (1 if x == 15 else 0))
    )
    assert nk2_drop_gr_errs > 0, "NK2 drop g(r) must cause output errors!"
    nk3_corrupt_rest = sum(
        1 for r in range(16) for x in range(16) if run_circuit(r, x, 0, g_and4, h_and4, corrupt_ufin=True)[:2] == (r, 0)
    )
    assert nk3_corrupt_rest == 0, "NK3 corruption must break restoration!"

    rec: Dict[str, Any] = {
        "B1s": B1s,
        "all_7_gates_32_bijective_and_closed_form_inv": True,
        "gate_anf_degrees": gate_degrees,
        "max_gate_anf_degree": max(gate_degrees.values()),
        "and4_exhaustive_restored": f"{rest_512}/512",
        "and4_exhaustive_exact": f"{exact_512}/512",
        "kill_controls": {
            "nk1_pure_gl5_without_c_branching_deltas": f"{nk1_gl5_deltas}/16",
            "nk2_drop_gr_output_errors": f"{nk2_drop_gr_errs}/512",
            "nk3_corrupt_ufin_restored": f"{nk3_corrupt_rest}/256",
        },
    }

    # 4. Full 256/256 slice predicate universality + 16/16 single-point delta functions
    if full_256_universality:
        slice_256_ok = 0
        for tt in range(256):
            ok_p, hp, gp = _solve_slice_predicate(B1s, lambda x3, _tt=tt: (_tt >> x3) & 1)
            assert ok_p
            # Verify all 256 (r, x) inputs physically
            all_good = True
            for r in range(16):
                for x in range(16):
                    rb, rc, oo = run_circuit(r, x, 0, gp, hp, flip_p=0)
                    want = ((tt >> (x & 7)) & 1) if (x & 8) else 0
                    if rb != r or rc != 0 or oo != want:
                        all_good = False
                        break
                if not all_good:
                    break
            if all_good:
                slice_256_ok += 1
        assert slice_256_ok == 256

        # Also verify ALL 16/16 single-point delta functions delta_{x*} (x* in 0..15)!
        # For x* in 8..15: flip_p = 0 (p = x_3).
        # For x* in 0..7:  flip_p = 1 (p = 1 ^ x_3), solving on x4 = x3 (x_3 = 0 slice) identically!
        deltas_16_ok = 0
        for xt in range(16):
            flip_p = 0 if (xt & 8) else 1
            # Solve g(r) ^ sum h_j(r ^ B_j x) = (x == xt) on the active slice ((x >> 3) ^ flip_p) == 1
            piv: Dict[int, Tuple[int, int]] = {}
            for r in range(16):
                for x3 in range(8):
                    x4 = x3 | (0 if flip_p else 8)
                    row = 1 << r
                    for j in range(5):
                        sj = r ^ _mat_mul_vec(B1s[j], x4)
                        row |= 1 << (16 * (j + 1) + sj)
                    rhs = 1 if x4 == xt else 0
                    while row:
                        b = row.bit_length() - 1
                        if b in piv:
                            pm, pr = piv[b]
                            row ^= pm
                            rhs ^= pr
                        else:
                            piv[b] = (row, rhs)
                            break
                    assert not (row == 0 and rhs == 1), f"Delta {xt} failed"
            sol = 0
            for b in sorted(piv.keys()):
                row, rhs = piv[b]
                rem = row ^ (1 << b)
                if rhs ^ ((rem & sol).bit_count() & 1):
                    sol |= 1 << b
            gp = [(sol >> r) & 1 for r in range(16)]
            hp = [[(sol >> (16 * (j + 1) + z)) & 1 for z in range(16)] for j in range(5)]
            ok_d = all(
                run_circuit(r, x, o0, gp, hp, flip_p=flip_p) == (r, 0, o0 ^ (1 if x == xt else 0))
                for r in range(16)
                for x in range(16)
                for o0 in (0, 1)
            )
            assert ok_d, f"Physical delta_{xt} failed"
            deltas_16_ok += 1

        rec["slice_x3_all_256_predicates_exhaustive_256"] = f"{slice_256_ok}/256"
        rec["all_16_single_point_deltas_exhaustive_512"] = f"{deltas_16_ok}/16"
    return rec


def main() -> int:
    t0 = time.perf_counter()
    c_src = HERE / "wall3_4d1c_t6_breakthrough_audit.c"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "wall3_4d1c_t6_breakthrough_audit"
        subprocess.run(
            ["gcc", "-O3", "-Wall", "-Wextra", "-Werror", str(c_src), "-o", str(exe)],
            check=True,
        )
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        c_data = json.loads(proc.stdout)

    print("=== Wave 11 Track 3: (4d + 1c + 1o, AND_4) S_32 t = 6 Breakthrough & t = 5 Barrier Audit ===", flush=True)
    for row in c_data["linear_4x3_slice_sweep"]:
        print(
            f"  Linear 4x3 slice t={row['t']} (L={row['L']}): trials={row['trials']:6d} "
            f"raw_hits={row['raw_hits']:2d} best_contra={row['best_contra']:2d} best_rank={row['best_rank']:2d}",
            flush=True,
        )
    nl = c_data["nonlinear_s16_slice_t5"]
    print(
        f"  Nonlinear S_16 slice SA t=5: restoring={nl['restoring_found']}/{nl['restarts']} "
        f"exact_hits={nl['exact_hits']} best_contra={nl['best_contra']} best_rank={nl['best_rank']}",
        flush=True,
    )
    print(
        "  Pure-affine AGL(5, F_2) t=5..8: "
        + ", ".join(f"t={r['t']}:{r['hits']}/{r['trials']}" for r in c_data["pure_affine_agl5_sweep"]),
        flush=True,
    )

    verified_witnesses = []
    for idx, w in enumerate(c_data["lifted_t6_witnesses"]):
        vrec = build_and_verify_t6_witness(w["B1s"], full_256_universality=(idx == 0))
        vrec["witness_index"] = w["index"]
        vrec["discovery_trial"] = w["trial"]
        verified_witnesses.append(vrec)
        extra = ""
        if idx == 0:
            extra = (
                f" | 256/256_slice={vrec['slice_x3_all_256_predicates_exhaustive_256']}"
                f" | 16/16_deltas={vrec['all_16_single_point_deltas_exhaustive_512']}"
            )
        print(
            f"  [VERIFIED t=6 S_32 Witness #{w['index']}] 7 gates 32/32 bij, max_ANF_deg={vrec['max_gate_anf_degree']}, "
            f"AND_4={vrec['and4_exhaustive_exact']}, rest={vrec['and4_exhaustive_restored']}, "
            f"NK1_GL5={vrec['kill_controls']['nk1_pure_gl5_without_c_branching_deltas']}{extra}",
            flush=True,
        )

    assert len(verified_witnesses) == 3, "Expected 3 verified lifted t=6 S_32 witnesses"
    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "benchmark": "wall3_4d1c_t6_breakthrough_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "c_source_sha256": hashlib.sha256(c_src.read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "previous_record_t": 7,
        "new_verified_record_t": 6,
        "c_sweep_results": {
            "linear_4x3_slice_sweep": c_data["linear_4x3_slice_sweep"],
            "nonlinear_s16_slice_t5": c_data["nonlinear_s16_slice_t5"],
            "pure_affine_agl5_sweep": c_data["pure_affine_agl5_sweep"],
        },
        "verified_t6_s32_witnesses": verified_witnesses,
    }
    out_path = HERE / "wall3_4d1c_t6_breakthrough_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
