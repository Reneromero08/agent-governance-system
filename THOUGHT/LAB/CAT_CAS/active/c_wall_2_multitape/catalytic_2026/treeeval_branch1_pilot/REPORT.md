# C-Wall 2 / C-Wall 3 Branch 1: Four Settled Closures (Decoders, Fan-In Bound, and DAG-Folding Obstruction)

FRAME: obstruction_and_constant_factor_audit
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_branch1_treeeval_and_c_wall_2_dag_folding
CORE_TARGET: multivariate sparse catalytic decoders on Z_6, non-abelian and Z_6 zero-set relaxations, and algebraic/treewidth obstructions on balanced_s5_pingpong and coupled_2tape_nonoblivious
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite algebraic/combinatorial closures and unwrapped constant-factor TreeEval prototype; no wall crossing or asymptotic sub-sqrt(T) / o(H) claim
Date: 2026-12-16

## 1. Exact replay

From the repository root:

```sh
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/nonabelian_decoder_pilot.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/run_z6_s4_pilot.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/analyze_z3_d2.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/build_mv_families.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/treeeval_bivariate_proto.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/analyze_s5_algebra.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/analyze_s5_deep.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/treeeval_branch1_pilot/analyze_dag_obstruction.py
```

C99 exact searches compile cleanly with `-O3 -Wall -Wextra -Werror`:
- `z6_s4_mv_search.c`
- `isd_d2.c`
- `exact_z3_scaling.c`
- `isd_z3_d4.c`

## 2. Four settled closures

1. **Closure 1 -- Fixed-k non-abelian homomorphism decoders (`nonabelian_decoder_pilot.py`):**
   Q_8 (order 8, t=4) and SL(2, F_3) (order 24, t=8) over F_7 are 100% fixed-point-free (32/32 Custody, 32/32 Live, wrong-involution 32/32 Custody with 25/25 and 32/32 Live failures caught). Closed by two structural obstructions: (a) conjugacy invariance `P(C g C^{-1}) = C P(g) C^{-1}` cannot separate `a = x` from `a != x`, and (b) Schur-lemma direct-product collapse forces `h - 1` factors of `G^h` into the scalar center/abelianization.

2. **Closure 2 -- Z_6 `S={1,2,3,5}` zero-set relaxation at t=4 (`z6_s4_mv_search.c`, `run_z6_s4_pilot.py`):**
   `NEW_S1235` (`exps=(0,1,3,4), coeffs=(1,3,1,3), deltas=(1,2,1,2)`) reaches N=16 at h=4 (vs HPR `S={1,3,4}` N=14) and beats HPR at h=6..9 (27,26,25,22 vs 22,15,14,14; 100% Custody + Live + wrong-involution caught), but peaks far below N=64 at h<=9. Exact symmetric-polynomial degree audit proves identical minimum degree `(d, d2, d3)` to `S={1,3,4}` for every r=4..10 (`(2,1,2)` for r=4,5; `(2,2,2)` for r=6..8; `(3,3,2)` for r=9,10).

3. **Closure 3 -- Multivariate Z_6 `S_0={0,1,3,4}` catalytic decoders and unwrapped TreeEval (`isd_d2.c`, `exact_z3_scaling.c`, `isd_z3_d4.c`, `analyze_z3_d2.py`, `build_mv_families.py`, `treeeval_bivariate_proto.py`):**
   - Exact CRT / Walsh-Hadamard factorization for all `d >= 1` and primes `q == 1 (mod 6)`:
     `t*_{Z_6}(d; S_0) = 2^d * t*_{Z_3}(d; {0,1})`.
   - Exact small-d values: `t*_{Z_3}(2) = 3 => t*_{Z_6}(2) = 12` (beats naive 16 by 25%; exactly 81 unit-coefficient minimal decoders forming a 2-regular bipartite graph with a 12-step single-axis Hamiltonian cycle: 6 left + 6 right child calls/node); exhaustive C99 search over C(27, w) proves `t*_{Z_3}(3) = 6 => t*_{Z_6}(3) = 48` (837 supports over q=7,13,19); ISD gives `t*_{Z_3}(4) <= 9 => t*_{Z_6}(4) <= 144`.
   - Unconditional dual-annihilator covering lower bound: `t*_{Z_3}(d; {0,1}) >= ceil((3/2)^d)`, locking `3^d <= t*_{Z_6}(d; S_0) <= O(1)*(2*sqrt(3))^d` (`t*(d)^(1/d) in [3.0000, 3.4641]`).
   - Unwrapped recursive 2-child `TreeEval(H, b)` prototype (`H=1..4, b=2,3`, zero mod-8 wrap): cuts catalytic cells/level by 33.3% at b=2 (4 vs 6) and 45.5% at b=3 (6 vs 11) vs monolithic HPR, cuts recursive calls at H=4 by 3.09x (22,621 vs 69,905) vs naive product t=16, and trims loop index from 4.000 to 3.585 bits/level (-10.4%). Verification: 32/32 primary runs PASS, 80/80 randomized Live+Custody PASS (13,600 SHA-256 checks), 40/40 wrong-involution Custody PASS / Live FAIL, corrupt-uncompute caught immediately. Constant-factor win only; clean space remains Theta(H).

4. **Closure 4 -- Algebraic and DAG-folding obstructions on `balanced_s5_pingpong` and `coupled_2tape_nonoblivious` (`analyze_s5_algebra.py`, `analyze_s5_deep.py`, `analyze_dag_obstruction.py`):**
   - `balanced_s5_pingpong`: `S5.step_lr` and `S5.step_rl` are 240/240 bijective; `L_w, R_w, P_w = R_w o L_w` are even bijections on `N = 120 * 2^w`. Exhaustive Atkinson congruence closure (`w=3..6`) proves transitivity and primitivity (zero nontrivial quotients), and prime p-cycle certificates (`227, 61, 991, 139`) prove `<L_w, R_w> = A_{120 * 2^w}` via Jordan's theorem. ANF degree saturates to `w` within `r=2` sweeps.
   - Structural lock: `G_{w,w} = P_w square P_w` has exact `tw = pw = w = sqrt(T)` (Robertson-Seymour cross-bramble of order `w+1`, `w=3..16`). Any `(s x b_w)` tiling with `s >= 2, b_w < w` creates directed 2-cycles; `s=1` forces `H_DAG * b_w = T`. Every Williams time-interval folding (`b in {w/2, w, 2w}`, `w=8..64`) forces `H_all * b / T = 1.0000`.
   - `coupled_2tape_nonoblivious`: local update is 480/480 bijective, but full step has 201 collisions at `w=4` from head stalls/clamps; `MMD+` certifies `tw >= 0.688*sqrt(T)`, midpoint live cut `> 2.1*sqrt(T)`, tape-only chain height `>= 0.86*T/b`, and Williams `H_all * b / T = 1.0000`.

## 3. Limits

All four Moonshot walls (`C-Wall 1` through `C-Wall 4`) remain `OPEN`. Breaking `S_cat * S_clean = T` requires either `2^{o(H)}`-step catalytic DAG evaluation without tree unwinding or non-black-box succinct composition of `P_w^t`.
