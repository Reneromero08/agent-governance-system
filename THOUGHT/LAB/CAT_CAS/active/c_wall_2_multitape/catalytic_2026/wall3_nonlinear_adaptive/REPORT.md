# C-Wall 3 Escape Hatch 2: Nonlinear (Quadratic-Shift) & Adaptive Mid-Gate Catalytic Circuits

MOONSHOT_BRANCH: C-Wall 3 (TreeEval / nonlinear and adaptive mid-gate catalytic circuits)
CORE_TARGET: Determine minimal departure from linear shifts to unlock s = O(m) at t = O(m) and test TreeEval composition vs Cook-Mertz
BRANCH_STATUS: OPEN

## 1. Executive Summary

We tested whether escaping non-adaptive linear shifts via (a) degree-`d` (quadratic) non-adaptive shifts or (b) reversible adaptive mid-gates breaks the `(1 +/- o(1)) m log2 m` dirty-width barrier for `AND_m(x)` at `t = O(m)` and composes cleanly to `TreeEval`.

1. **Degree-`d` (Quadratic) Non-Adaptive Shifts Do NOT Unlock `s = O(m)`:**
   - *Universal degree floor:* `s_d*(m, t) >= ceil(m / d)` for all `t >= 2`.
   - *Vertex-Cover Linearization:* `s >= s_1*(m - c, t)` where `c` is the vertex cover of the quadratic monomial graph (so `o(m)` quadratic variables leave `(1 +/- o(1)) m log2 m` untouched).
   - *Exact `t = 3` barrier (`verify_quadratic_shifts.c`):* Exhaustive C99 enumeration proves `s_d*(m, 3) >= 4` for all `d >= 1, m > d` (tight at `s_2*(4, 3) = 4`, verified over all `256` inputs with exact SHA-256 restoration). Fixed degree `d` only divides the `m log2 m` barrier by a constant factor `d`.
2. **`k = 1` (and `k = o(m)`) Adaptive Mid-Gates Collapse Back to Linear Shifts:**
   - *`k`-Mid-Gate Linearization Collapse:* `k` controlled-linear mid-gates force `s >= s_1*(m - k, t)` and `k` `x`-independent Toffoli mid-gates force `s >= s_1*(m - 2k, t)` (confirmed across `320,000` GF(2) trials at `m = 3` with `0` SAT in `verify_1midgate_nonlinear.c` / `verify_1midgate_scan.c`). Breaking `m log2 m -> O(m)` requires `k = Omega(m)` adaptive mid-gates.
3. **Standalone `AND_m(x)` Width Wall Collapses at `k = m - 1` (Upper-Triangular Linear-Sweep):**
   - Exact dirty width `s = m - 1` in `t = 4m - 4` elementary reversible gates (or `s = m` with only `2` pure `r`-only linear readouts), exhaustively verified across `m = 2..10` (up to `524,288` inputs, exact SHA-256 restoration, `100%` drop-gate kill on every gate) and verified up to `m = 1024`.
   - Hybridizing with BCKLS balanced-tree commutators gives the continuous space-time frontier `s(m, b) = (b - 1) + O(log(m / b))`, `t(m, b) = Theta(m^2 / b)`, `s * t = Theta(m^2)`.
4. **Honest `TreeEval` C-Wall 3 Verdict (Still `OPEN`):**
   - Neither bit-level `F_2` adaptive architecture beats Cook-Mertz (`O(m + d log m)` space, `B = 2m + 1` branching):
     - *Upper-Triangular Sweep on `TreeEval`:* `S_sweep(d, m) = 2dm - 1`, `B_sweep(m) = 16m - 10` (`2m - 1` dirty bits stay live across child calls).
     - *BCKLS Balanced-Tree on `TreeEval`:* `S_bckls(d, m) = Theta(d log m)`, `B_bckls(m) = Theta(m^2)`.
   - Beating Cook-Mertz simultaneously in space and time requires cancelling all `m` dirty bits of a child word in a single algebraic batch (`F_q` interpolation, `q > 2m`).

## 2. TreeEval Scaling Comparison (Executable C99 Measurements)

| `(d, m)` | Sweep `(S, B, log2 T)` | BCKLS `(S, B, log2 T)` | Cook-Mertz `(S, B, log2 T)` |
| :---: | :---: | :---: | :---: |
| `(4, 8)` | `(63, 118, 27.53)` | `(31, 384, 34.34)` | `(44, 17, 16.35)` |
| `(4, 32)` | `(255, 502, 35.89)` | `(47, 6144, 50.34)` | `(124, 65, 24.09)` |
| `(8, 16)` | `(255, 246, 63.54)` | `(79, 1536, 84.68)` | `(96, 33, 40.36)` |
| `(8, 32)` | `(511, 502, 71.77)` | `(95, 6144, 100.68)` | `(152, 65, 48.18)` |

## 3. Reproducibility

- `python3 -B -W error run_full_audit.py` (compiles and runs all 4 C99 verifiers inside a temporary directory, runs independent Python SHA-256 dirty-tape restoration checks and negative controls, and regenerates `verification_summary.json`).
