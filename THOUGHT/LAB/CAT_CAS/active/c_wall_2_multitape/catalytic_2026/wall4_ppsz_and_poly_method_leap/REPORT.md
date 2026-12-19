# C-Wall 4 Strike: Exact C99 PPSZ + Hybrid F_2-XOR Gaussian Elimination, Williams Polynomial-Method Circuit-SAT & Catalytic-Space Evaluator

MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: C-Wall 4 (Weak ETH / Sparse 3-SAT & Circuit-SAT)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic empirical, algebraic, and C99 SAT/Circuit-SAT solver audit only

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `audit_wall4_ppsz_and_poly_method_leap.py` passes all independent checks under `-B -W error` with FIPS 180-4 SHA-256 cross-checks against Python `hashlib.sha256` and both kill controls). **C-Wall 4 remains `OPEN`**:

1. **Pillar 1 -- Exact C99 PPSZ (`D`-Bounded Resolution) + Hybrid `F_2`-XOR Gaussian Elimination (`pillar1_ppsz_critical_tree.c`):**
   - `114/114` (`100.0%`) exact SAT/UNSAT agreement against the ground-truth DPLL oracle.
   - On structured XOR-3 / Tseitin-like instances (`n = 16..36`), Hybrid `F_2`-PPSZ extracts full rank (`rank = n`), collapses the forced fraction to `1.000000` (`0` guesses, Trial 1), and refutes every UNSAT instance in polynomial time.
   - On critical random 3-SAT (`alpha = 4.26`, `n = 16..36`), `F_2` Gaussian elimination extracts `avg_f2_rank = 0.0` across all sizes, giving `~= 0` gain over plain PPSZ (`0.601278` vs. `0.606333` at `n = 36`), stalling near the asymptotic critical-clause-tree ceiling `F_3(inf) = 2 - 2 ln 2 ~= 0.613706` (`1.30703^n`).
2. **Pillar 2 -- Exact C99 Williams Polynomial-Method Circuit-SAT & SETH Degree-Rank Conservation (`pillar2_poly_method_csat.c`):**
   - `16/16` (`100.0%`) exactness, including `348,160` bit-exact `F_257` split-matrix evaluations (`n = 12..18`). On `XOR-CNF` / `AC^0[2]` (`D = 3`, `n = 12..22`), monomial-rank ratio `M_2 / 2^{n_2}` drops from `0.65625` (`n = 12`) to `0.113281` (`n = 22`, `203.1x` word-op speedup, `11.60 ms` for `4,194,304` assignments).
   - **SETH Polynomial-Degree Conservation Law (`n = 16..256`, verified vs. Python `math.comb`):** Sub-`2^n` split-assignment evaluation requires `D / n <= H^{-1}(1/2) ~= 0.110028` (`D*(256) = 29`, max 3-CNF `t* = floor(D*/3) = 9`); on critical random 3-CNF (`alpha = 4.26`), `t = 1` (`D = 3`) leaves `49.6%-50.6%` false positives while `t = 2` (`D = 6`) already breaches `2^{n/2}` (`log_2 M(18, 6) = 14.9283 > 9.0`).
3. **Pillar 3 -- Catalytic-Space PPSZ & Polynomial-Method Evaluator (`pillar3_catalytic_ppsz_poly.c`):**
   - `10/10` (`100.0%`) exact SAT/UNSAT agreement atop `64` clean bytes + `4,096`-byte opaque SplitMix64 tape, with clean-space compression scaling from `152.5x` (`n = 14`) to `12,486.5x` (`n = 22`, `799,136` naive bytes).
   - 3-way bit-exact FIPS 180-4 SHA-256 restoration (`python hashlib` = C99 pre = C99 post = `68cafb77...4932`), with both mandatory kill controls failing cleanly (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).

## 2. Reproducibility

- `python3 -B -W error audit_wall4_ppsz_and_poly_method_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
