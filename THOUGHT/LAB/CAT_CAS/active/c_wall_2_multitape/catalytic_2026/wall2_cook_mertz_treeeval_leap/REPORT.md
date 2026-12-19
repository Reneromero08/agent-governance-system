# C-Wall 2 Strike: Exact C99 Cook-Mertz (2024) Catalytic TreeEval Engine, Multi-Level Williams-2025 Conservation & ANF Degree Barrier

MOONSHOT_BRANCH: c_wall_2_multitape
CORE_TARGET: C-Wall 2 (Multitape TM / Williams-2025 TIME[t] <= SPACE[sqrt(t log t)])
BRANCH_STATUS: OPEN
Research-Gate: diagnostic empirical, algebraic, and C99 catalytic TreeEval simulation audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `audit_wall2_cook_mertz_treeeval_leap.py` passes all independent checks under `-B -W error` in `3.79s` with FIPS 180-4 SHA-256 cross-checks against Python `hashlib.sha256` and both kill controls). **C-Wall 2 remains `OPEN`**:

1. **Pillar 1 -- Bit-Exact C99 Cook-Mertz (2024) Catalytic `TreeEval` Engine (`pillar1_cook_mertz_treeeval.c`):**
   - Implemented a `(d + 1)`-register Cook-Mertz catalytic `TreeEval` solver over `GF(2^8)` (`0x11b`) and `GF(2^16)` (`0x1002d`) supporting both roots-of-unity (`lambda_i = 1`) and general Lagrange weights.
   - `12/12` configurations (`h = 3..6, d = 2..3, b = 8..256, D = 2..4`) matched naive clean-space recursion `100%` bit-for-bit with `12/12` bit-exact 4096-byte SplitMix64 catalytic tape restoration verified by both C99 FIPS 180-4 SHA-256 and Python `hashlib.sha256` (plus 4 independent pure-Python `TreeEval` cross-checks).
   - Peak compression: `30` clean bits vs. `1,536` optimal black-pebbling bits (**51.2x**) and `2,560` naive-recursion bits (**85.3x**) at `h = 5, d = 2, b = 256` (`248,832` leaf evals). Both mandatory kill controls fail cleanly (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).
2. **Pillar 2 -- Multi-Level Conservation Theorems & Exact ANF Degree Barrier (`pillar2_conservation_and_anf.c`):**
   - **Fan-in / Block-Size Product Conservation:** Grouping `r` blocks into `d_eff = r d` preserves `R * h = c_1 d t` identically (`fanin_r64 / fanin_r1 -> 1.0000` across `t = 2^32..2^64`).
   - **Multi-Level Recursive Conservation (`L >= 2`):** Across `t = 2^16..2^64`, explicit multi-level Cook-Mertz nesting stays locked at `Omega(sqrt(t log t))` (`L2 / L1 = L4 / L1 = 1.0023` at `t = 2^64`), while lazy/collapsed passing reduces to `L = 1`.
   - **Algebraic Escape Threshold & Exact ANF Audit:** Crossing `t^{1/2 - eps}` requires block-boundary width `b(B) = O(B^alpha)` with `alpha <= (1 - 2 eps) / (1 + 2 eps)`. Exact Fast Mobius Transform (`F_2^12, F_2^16`) and Newton divided-difference (`GF(2^8)`) audits confirm structured linear-shift TMs stay at ANF degree **1** for all `B = 1..16`, whereas nonlinear Feistel-universal TMs saturate to full width **12/12** by `B = 6`, **16/16** by `B = 8` (`524,143` active monomials), and degree **254** over `GF(2^8)`.
3. **Pillar 3 -- End-to-End Williams-2025 TM-to-`TreeEval` Catalytic Benchmark (`pillar3_williams_tm_to_treeeval.c`):**
   - `8/8` runs (`linear_counter_tm` and `feistel_universal_tm`, `T in {2^10, 2^12, 2^14, 2^16}`, `B in {128, 256, 512, 1024}`, `h in {3..6}`) matched direct TM final-state SHA-256 and `TreeEval` roots `100%` with `8/8` C99 + `hashlib` catalytic tape restoration.
   - At `T = 2^16`: `feistel_universal_tm` uses `1,348` clean bits vs. `2,080` pebbling (**48.62x** vs. `T` steps, **388.94x** vs. `8 T` bits, `1.3164 sqrt(T log_2 T)`), while `linear_counter_tm` uses `244` clean bits vs. `976` pebbling (**268.59x** vs. `T` steps, **2,148.72x** vs. `8 T` bits, `0.2383 sqrt(T log_2 T)`).

## 2. Reproducibility

- `python3 -B -W error audit_wall2_cook_mertz_treeeval_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
