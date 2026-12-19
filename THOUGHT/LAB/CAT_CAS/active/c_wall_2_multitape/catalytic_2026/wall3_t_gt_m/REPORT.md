# C-Wall 3 Escape Hatch 1: Multi-Call Linear-Shift Catalytic Circuits (t > m + 1)

MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: wall3_t_gt_m_linear_shift_escape_hatch
BRANCH_STATUS: OPEN

**Branch:** `C-Wall 3` (`TreeEval` / linear-shift catalytic circuits)
**Status:** `OPEN` (all four Moonshot walls remain `OPEN`)
**Predecessor:** `catalytic_2026/wall3_single_shot_barrier/` (`GEMINI-20261216202500`, commit `7d4dea2e`)

## 1. Executive Summary

Following the unconditional closure of single-shot (`t = m + 1`) linear-shift catalytic circuits at `s*(m, m + 1) = (1 +/- o(1)) m log2 m`, we tested the first escape hatch: increasing the number of linear-shift readout calls `t > m + 1` in

```text
f_0(r) XOR sum_{j=1}^{t-1} f_j(r XOR A^(j) x) = AND_m(x),   A^(j) in F_2^{s x m}.
```

Key findings (verified by `verify_wall3_t_gt_m_theory.py` and `verify_all_witnesses.py`, pure stdlib `-B -W error`, plus C99 exact solvers):

1. **Linear width `s = c*m` (and exact `s = m`) IS achievable at exponential `t = 2^{eps*m}`**, beating naive `2^m` doubling:
   - Exact `s = m` Determinant-Sum characterization gives `t*(3) = t*_Bool(3) = 6 < 2^3` (`s = 3, t = 5` exhaustively UNSAT across `207,040` cases), yielding `t*_Bool(m) <= 6^{floor(m/3)} * 2^{m mod 3} = O(1.8171^m)` (verified exact at `(3,3,6)`, `(4,4,12)`, `(5,5,24)`, `(6,6,36)`).
   - Direct-Sum Tensoring of `(3,6,4)` hits `s = 2m` in `4^{m/3} ~= 1.5874^m` calls (`(4,7,8)`, `(5,10,12)`, `(6,12,16)`).
   - Frobenius `F_{2^m}`-linear codes eliminate lower-degree leakage and hit `s = c*m` in `O((1 + 1/c)^m)` calls -- `1.5000^m` at `s = 2m` (verified Full-Boolean at `(4,8,6)` and `(5,10,8)`) and `1.3333^m` at `s = 3m`.
2. **Polynomial `t = poly(m)` does NOT unlock `s = O(m)` in any known linear-shift family:**
   - Generic random linear shifts hit the Vandermonde top-degree bottleneck `t_rand(m, s) ~= C(s+m, m) / C(s, m)`, matching empirical C99 thresholds to within `0..1` across `m = 4, 5`. At `s = 2m`, generic shifts need `t = Theta((27/16)^m) = Theta(1.6875^m)`; at `t = poly(m)`, generic width scales as `s ~ m^2 / ln t = Theta(m^2 / log m)`.
   - No known algebraic or tensor family beats `(1 - o(1)) m log2 m` at `t = poly(m)`.
3. **Sharp Structural Separations:**
   - **Strict two-way separation between homogeneous `D_m` and Full Boolean:** All 11 direct record witnesses (`(3,5,5)`, `(3,3,6)`, `(4,8,8)`, `(5,10,13)`, etc.) are Full-Boolean SAT yet `D_m`-UNSAT (lower-degree `|S| < m` terms cancel `x_k^2 = x_k` leakage); conversely, `(3,3,6)` has an explicit tuple `(0, 1, 170, 229, 273, 351)` that is `D_3`-SAT yet Full-Boolean UNSAT.
   - **Zero separation between inhomogeneous degree `<= m` and unrestricted Boolean (degree `> m`):** Across `>275,000` paired exact solves (`m = 2, 3, 4`), `sat_unr == sat_lem` on every tuple (`sep_u!l = 0`).
4. **Why the `t = m + 1` proof machinery does not trivially extend:**
   - 1D local admissibility dies at `t = m + 2`, and decomposable (`B`-type) subspace obstructions vanish on random tuples once `t >= ceil((c/(c-1))*m) + O(1)` (e.g. `t = 2m + 1` at `s = 2m`), yet explicit zero-`B`-obstruction tuples remain UNSAT (verified at `(3,5,5)` and `(3,4,7)`). Any unconditional `Omega(m log m)` lower bound for `t = poly(m)` (or `t*(m) = 2^{Omega(m)}` at `s = m`) must use **non-decomposable** dual certificates.

## 2. Exact Minimum Dirty Width `s*(m, t)` Milestones

All 22 witnesses in `witnesses/` passed exhaustive `2^{s+m}` verification (`verify_all_witnesses.py`): `0` identity errors, `0` tape-restoration errors, exact SHA-256 tape-stream match, and `100%` kill on both drop-`f_0` and corrupt-tape negative controls.

| `m` | Baseline `s*(m, m+1)` | Best `s = 2m` Hit | Exact `s* = m` Hit | Generic Random `t_rand` at `s = 2m` |
|---:|:---:|:---|:---|:---:|
| 3 | 6 (`t=4`) | `s=5` (`t=5`); `s=4` (`t=6`) | `s=3` at `t=6` (`s=3, t=5` UNSAT: 207,040 cases) | `t=4` |
| 4 | 10 (`t=5`) | `s=8` (`t=6`, Frobenius); `s=7` (`t=8`) | `s=4` at `t=12` (beats `2^4=16`) | `t=8` |
| 5 | `<= 13` (`t=6`) | `s=10` (`t=8`, Frobenius); `s=10` (`t=12`, tensor) | `s=5` at `t=24` (beats `2^5=32`) | `t=13` |
| 6 | -- | `s=12` (`t=16`, `tensor(3,6,4)^2`) | `s=6` at `t=36` (`tensor(3,3,6)^2`, beats `2^6=64`) | `t ~= 21` |

## 3. Asymptotic Exponential Base `beta` (`t = beta^m`) at Linear Width `s = c*m`

| `c = s/m` | Random `D_m` | Frobenius | Block-Tensor | Best Known Full Boolean |
|---:|:---:|:---:|:---:|:---:|
| 1 | `4.0000^m` | `2.0000^m` | `2.0000^m` | `1.8171^m` (`6^{m/3}`) |
| 2 | `1.6875^m` | `1.5000^m` | `1.5874^m` | `1.5000^m` |
| 3 | `1.4047^m` | `1.3333^m` | `1.3459^m` | `1.3333^m` |
| 4 | `1.2875^m` | `1.2500^m` | `1.2030^m` | `1.2030^m` |
| 5 | `1.2231^m` | `1.2000^m` | `1.1183^m` | `1.1183^m` |
| 6 | `1.1823^m` | `1.1667^m` | `1.0682^m` | `1.0682^m` |

## 4. Contents & Reproducibility

- `verify_wall3_t_gt_m_theory.py`: Self-contained pure-stdlib verifier (`python3 -B -W error verify_wall3_t_gt_m_theory.py`, ~3.3s).
- `verify_all_witnesses.py`: Self-contained pure-stdlib exhaustive `2^{s+m}` verifier for all 22 witnesses in `witnesses/` (`python3 -B -W error verify_all_witnesses.py`).
- `verification_summary.json`: Exact verification audit table for all 22 witnesses.
- `witnesses/*.json`: All 22 verified Full-Boolean witnesses plus the `(2,4,3)` tensor base.
- C99 exact solver sources (compile with `gcc -std=c99 -O3 -Wall -Wextra -Werror`, no binaries committed): `bool_probe.c`, `poly_solver.c`, `prove_m3_s3_t5.c`, `structured_search.c`, `extract_witness.c`.
