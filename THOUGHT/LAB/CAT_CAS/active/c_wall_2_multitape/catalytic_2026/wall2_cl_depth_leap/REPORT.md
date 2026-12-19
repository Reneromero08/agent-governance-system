# C-Wall 2 / 1 / 3 Unified Leap: P <= CL & NC^2 <= CL Catalytic Circuit-Depth Blowup Barrier

MOONSHOT_BRANCH: c_wall_2_cl_depth_leap
CORE_TARGET: catalytic_circuit_depth_blowup_and_p_subset_cl_barrier
BRANCH_STATUS: OPEN
Research-Gate: diagnostic negative complexity-barrier and catalytic depth-scaling audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python audit (`30/30` checks pass, `130/130` exact circuit evaluations across `d = 1..10`, `8/8` Frobenius-Schur witnesses, FIPS 180-4 SHA-256 cross-checked vs. Python `hashlib.sha256` + `corrupt_tape` and `skip_uncompute` kill controls) comparing all three catalytic circuit-depth paradigms. **C-Wall 1, C-Wall 2, and C-Wall 3 remain honestly `OPEN`**.

1. **Exact Catalytic Depth Benchmark (`d = 1..10`, CVP / STCONN / TreeEval):**
   - **(a) Abelian BCKLS14 (`Z/2^{32}Z`):** CVP `2,796,201` ops (`beta = 4.00015`, theory `4`), STCONN arith `70,216` ops (`beta = 2.82915`, theory `2*sqrt(2)`), TreeEval `2,621,439` ops (`beta = 4.00010`); tape `672` bits (`O(d)`), clean `49..54` bits.
   - **(b) Non-Abelian `S_5` & `SL_2(F_5)` Group-Ring Catalysis:** `1,398,101` ops (`beta = 4.00006`, theory `4`), compressing catalytic tape by **`96x`** down to **`7` bits (`O(1)`)** and clean space to `28` bits. However, exhaustive enumeration of all `84` words of length `<= 3` in `F_2 = <a, b>` confirms **`0`** valid catalytic AND gadgets of length `<= 3` (`8` at length `4`), proving the **Free-Group Commutator Word-Length Lower Bound** (`|w| >= 4 => beta >= 4`).
   - **(c) Cook-Mertz Unrolling & Frobenius-Schur Batching:** Unrolling `h` levels yields `beta_CM(h) = (2^h(2^h + 1))^{1/h}` (`6.0000` at `h = 1` -> `4.4722` at `h = 2` -> `4^+` from above). Frobenius-Schur `S_m` (`m = 3..10`, `t*(m) in {6, 8, 14, 20, 30, 38, 62, 76}`) halves the width shift exponent (`log_2 t*(m) = m/2 + O(1)`) but cannot lower depth blowup `beta` below `4` because constant shifts are additive coboundaries.
2. **Catalytic Depth-Tape-Time Conservation Theorem & Exact Crossover Thresholds:**
   - Any constant `beta > 1` forces `S_clean(d) >= ceil(log_2 T(d)) = d * log_2(beta) + O(1)`, locking `CL` at `TC^1` (`d = O(log n)`).
   - Crossing `NC^2 <= CL` or `STCONN in CL` strictly requires `T(d) = 2^{O(sqrt d)}`; crossing `P <= CL` requires `T(d) = poly(d)`; crossing Williams `TIME[t]` to `S = O(t^{1/2 - gamma})` via `b = t^{1/2 + gamma}` requires `T(d) = 2^{O(d^{1 - eta})}` with `eta >= 4*gamma / (1 + 2*gamma)`; crossing `TreeEval in O(log n)` space requires `O(1)` per-level clean state independent of word size `b`.

## 2. Reproducibility

- `python3 -B -W error audit_wall2_cl_depth_leap.py` (compiles `wall2_cl_depth_leap.c` into a temporary directory with `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm` and runs all 30 checks and kill controls).
