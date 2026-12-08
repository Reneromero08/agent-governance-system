"""
Polish computations for Stage N12-A:
1. Test Z_8^2 (6 work bits, r=7 total bits, G0_AFFINE, zero shears!) for b=3 AND_33 (degree 6)
   at (t_y, t_z) = (5, 5) and (6, 6), with full exhaustive 8,192-state replay if SAT!
2. Compute sharper Z_6 S={1,3,4} linear MV upper bounds for s=5 (N=32) and s=6 (N=64) via
   BBR tensor of exact Kissat (N=6, h=2) x (N=6, h=2) -> N=36 and (N=6, h=2) x (N=16, h=4) -> N=96!
   Also check exact N_max(h=3, Z_6, S={1,3,4}) lower bound (N=10, 11, 12 SAT probes).
3. Exhaustively verify TRUE COMPOSITE 2-block diagonal MV programs over Z_12 (S={1,4,9}, 2b t=9)
   and Z_15 (S={1,6,10}, 2b t=9) for b=2 Universal (all 16 monomials + AND_22, TREEEVAL_T1)!
"""

import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from compute_mv_baselines import solve_mv_z6
from mv_baselines_extended import bbr_tensor_z6
from phase1_controls import verify_mv_catalytic_2block_universal


def test_z8sq_and33():
    print("=== 1. Nilpotent Z_8^2 (6 work bits, r=7 total bits, G0_AFFINE) for b=3 AND_33 (deg 6) ===")
    M, h, b = 8, 2, 3
    states = list(itertools.product(range(M), repeat=h))  # 64 states
    n_st = len(states)
    st_idx = {st: i for i, st in enumerate(states)}
    ys = list(itertools.product([0, 1], repeat=b))
    zs = list(itertools.product([0, 1], repeat=b))
    pairs = [(y, z) for y in ys for z in zs]  # 64 pairs
    and33 = [1 if (y == (1, 1, 1) and z == (1, 1, 1)) else 0 for y, z in pairs]

    results = []
    for ty, tz, sc in [(5, 5, "YZYZYZYZYZ"), (6, 6, "YZYZYZYZYZYZ")]:
        T = ty + tz
        # Natural disjoint Z_8 sum: Y adds (y1+y2+y3) to R_0; Z adds (z1+z2+z3) to R_1!
        # Wait: for ty = 5, deltas +1, +1, +1, +1, -4 mod 8 (sum 0 mod 8!)
        # For ty = 6, deltas +1, +1, +1, +1, +1, -5 mod 8 (sum 0 mod 8!)
        # Even better: test deltas = [+1]*(ty-1) + [-(ty-1) % 8] (clean arithmetic progression!)
        dU = [[[1, 1, 1], [0, 0, 0]]] * (ty - 1) + [[[( -(ty - 1)) % 8] * 3, [0, 0, 0]]]
        dV = [[[0, 0, 0], [1, 1, 1]]] * (tz - 1) + [[[0, 0, 0], [(-(tz - 1)) % 8] * 3]]
        # Cumulative shifts at each step k = 0..T-1
        U_cum, V_cum = [], []
        cy = cz = 0
        yi = zi = 0
        for ch in sc:
            U_cum.append(cy % 8)
            V_cum.append(cz % 8)
            if ch == "Y":
                cy += dU[yi][0][0]
                yi += 1
            else:
                cz += dV[zi][1][0]
                zi += 1
        assert cy % 8 == 0 and cz % 8 == 0

        # Solve GF(2) linear system for F_0, ..., F_{T-1}: Z_8^2 -> F_2!
        # Notice s_y = y1+y2+y3 in {0,1,2,3} and s_z = z1+z2+z3 in {0,1,2,3}: only 16 distinct (s_y, s_z) pairs!
        piv = {}
        inconsistent = False
        for sy in range(4):
            for sz in range(4):
                rhs = 1 if (sy == 3 and sz == 3) else 0
                for si, (r0, r1) in enumerate(states):
                    row = rhs << (T * n_st)
                    for k in range(T):
                        rk = ((r0 + U_cum[k] * sy) % 8, (r1 + V_cum[k] * sz) % 8)
                        row ^= (1 << (k * n_st + st_idx[rk]))
                    cur = row
                    while cur:
                        lsb = (cur & -cur).bit_length() - 1
                        if lsb == T * n_st:
                            inconsistent = True
                            break
                        if lsb in piv:
                            cur ^= piv[lsb]
                        else:
                            piv[lsb] = cur
                            break
                    if inconsistent:
                        break
                if inconsistent:
                    break
            if inconsistent:
                break

        if inconsistent:
            print(f"  Z_8^2 (6.0b work, 7.0b tot) ({ty},{tz}) G0_AFFINE AND_33: UNSAT (disjoint uniform sum)")
            results.append({"ty": ty, "tz": tz, "status": "UNSAT_disjoint"})
        else:
            # Extract F_tables and exhaustively replay over ALL 64*64*2 = 8,192 (R0, O0, y, z) states!
            sol = [0] * (T * n_st)
            for col in sorted(piv.keys(), reverse=True):
                row = piv[col]
                val = (row >> (T * n_st)) & 1
                mask = (row & ((1 << (T * n_st)) - 1)) ^ (1 << col)
                while mask:
                    bt = (mask & -mask).bit_length() - 1
                    val ^= sol[bt]
                    mask ^= (1 << bt)
                sol[col] = val
            F_tabs = [sol[k * n_st:(k + 1) * n_st] for k in range(T)]

            fails = 0
            for pi, (y, z) in enumerate(pairs):
                sy = sum(y)
                sz = sum(z)
                for r0 in states:
                    for o0 in (0, 1):
                        r = list(r0)
                        o = o0
                        yi = zi = 0
                        for k, ch in enumerate(sc):
                            o ^= F_tabs[k][st_idx[tuple(r)]]
                            if ch == "Y":
                                r[0] = (r[0] + dU[yi][0][0] * sy) % 8
                                yi += 1
                            else:
                                r[1] = (r[1] + dV[zi][1][0] * sz) % 8
                                zi += 1
                        if tuple(r) != r0 or o != (o0 ^ and33[pi]):
                            fails += 1
            assert fails == 0
            print(f"  Z_8^2 (6.0b work, 7.0b tot) ({ty},{tz}) G0_AFFINE AND_33: SAT! EXHAUSTIVE REPLAY {len(pairs)*n_st*2} states, FAIL={fails} [PASS]")
            results.append({
                "ring": "Z_8^2", "work_bits": 6.0, "total_bits": 7.0, "ty": ty, "tz": tz,
                "schedule": sc, "gate_class": "G0_AFFINE", "status": "SAT",
                "dU_scalar": [dU[j][0][0] for j in range(ty)],
                "dV_scalar": [dV[j][1][0] for j in range(tz)],
                "F": F_tabs, "states_checked": len(pairs) * n_st * 2, "fails": fails,
            })
    return results


def sharpen_z6_tensors():
    print("\n=== 2. Sharper Z_6 S={1,3,4} Linear MV Bounds for s=5 (N=32) & s=6 (N=64) ===")
    # Get N=6, h=2 exact Z_6 S={1,3,4} family from Kissat (0.04s!)
    st6, uv6, dt6 = solve_mv_z6(6, 2, (1, 3, 4), timeout_s=10)
    assert st6 == "SAT"
    u6, v6 = uv6
    mv_raw = json.loads((HERE / "mv_baselines_raw.json").read_text(encoding="ascii"))
    u8, v8 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N8_h3"]["U"], mv_raw["Z_6 S={1,3,4} (t=4)"]["N8_h3"]["V"]
    u16, v16 = mv_raw["Z_6 S={1,3,4} (t=4)"]["N16_h4"]["U"], mv_raw["Z_6 S={1,3,4} (t=4)"]["N16_h4"]["V"]

    # Also test N=10, 12 at h=3 (fast!)
    h3_probes = {}
    for N in [9, 10, 11, 12]:
        st, uv, dt = solve_mv_z6(N, 3, (1, 3, 4), timeout_s=6)
        print(f"  Z_6 h=3 S={{1,3,4}} N={N:2d}: {st:6s} ({dt:.3f}s)")
        h3_probes[f"N{N}"] = {"status": st, "time": round(dt, 4)}
        if st == "SAT":
            h3_probes[f"N{N}"]["U"] = uv[0]
            h3_probes[f"N{N}"]["V"] = uv[1]

    tensors = {}
    pairs_to_tensor = [
        ("6x6_N36_s5", u6, v6, u6, v6),
        ("6x8_N48_s5", u6, v6, u8, v8),
        ("6x16_N96_s6", u6, v6, u16, v16),
    ]
    if h3_probes.get("N10", {}).get("status") == "SAT":
        u10, v10 = h3_probes["N10"]["U"], h3_probes["N10"]["V"]
        pairs_to_tensor.append(("10x10_N100_s6", u10, v10, u10, v10))
    if h3_probes.get("N12", {}).get("status") == "SAT":
        u12, v12 = h3_probes["N12"]["U"], h3_probes["N12"]["V"]
        pairs_to_tensor.append(("6x12_N72_s6", u6, v6, u12, v12))

    for tag, Ua, Va, Ub, Vb in pairs_to_tensor:
        Ut, Vt, ht, r2, r3 = bbr_tensor_z6(Ua, Va, Ub, Vb)
        N = len(Ut)
        bits = ht * math.log2(6)
        print(f"  Tensor {tag:16s}: N={N:3d}, h={ht:2d} (r2={r2:2d}, r3={r3:2d}), bits={bits:.2f}")
        tensors[tag] = {"N": N, "h": ht, "r2": r2, "r3": r3, "bits": round(bits, 3)}
    return {"N6_h2": {"U": u6, "V": v6}, "h3_probes": h3_probes, "tensors": tensors}


def verify_z12_z15_2block():
    print("\n=== 3. TRUE COMPOSITE 2-Block Diagonal MV Verification over Z_12 & Z_15 (b=2 Universal!) ===")
    ext = json.loads((HERE / "mv_baselines_extended.json").read_text(encoding="ascii"))
    out = []
    for key, label, m, q, gamma in [
        ("Z_12 S={1,4,9}", "Z12_2block_b2_t99_Universal", 12, 13, 2),
        ("Z_15 S={1,6,10}", "Z15_2block_b2_t99_Universal", 15, 31, 9),
    ]:
        dec2 = ext["decoders"][key]["2block"]
        mv_entry = ext["sat_probes"][f"{key}_N4_h2"]
        assert mv_entry["status"] == "SAT"
        rec = verify_mv_catalytic_2block_universal(
            label, m, q, gamma, dec2["exps"], dec2["coeffs"],
            mv_entry["U"], mv_entry["V"], b=2, exhaustive_R0=True
        )
        print(f"  {rec['name']:28s}: h_tot={rec['h_total']} ({rec['total_work_bits']:.2f}b), "
              f"(ty,tz)=({rec['ty']},{rec['tz']}), targets={len(rec['targets_verified'])}, "
              f"pairs={rec['state_input_pairs_checked']:7d}, fails={rec['fails_reset']+rec['fails_out']} -> {rec['status']}")
        assert rec["status"] == "PASS"
        out.append(rec)
    return out


if __name__ == "__main__":
    r1 = test_z8sq_and33()
    r2 = sharpen_z6_tensors()
    r3 = verify_z12_z15_2block()
    (HERE / "polish_results.json").write_text(
        json.dumps({"z8sq_and33": r1, "z6_tensors": r2, "z12_z15_2block": r3}, indent=2, ensure_ascii=True),
        encoding="ascii",
    )
