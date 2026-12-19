# C-Wall 4 Strike: IPZ Sparsification, 1-UIP CDCL (BSW), Williams Split-MM Collapse & Catalytic DPLL Audit

MOONSHOT_BRANCH: c_wall_4_sparsification_seth_leap
CORE_TARGET: weak_eth_sparse_3sat_ipz_williams_catalytic_barrier
BRANCH_STATUS: OPEN
Research-Gate: diagnostic empirical barrier audit only; no Weak ETH refutation or subexponential 3-SAT claim

## 1. Executive Summary

We executed an exact C99 + pure-stdlib Python strike (`gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `audit_wall4_sparsification_seth_leap.py` passes all `13/13` checks under `-B -W error` with FIPS 180-4 SHA-256 cross-checks against Python `hashlib.sha256` and both kill-switches). **C-Wall 4 remains `OPEN`**:

1. **Pillar 1 -- Exact IPZ Sparsification, 1-UIP CDCL (Ben-Sasson-Wigderson), Tseitin Controls & Biased Walks:**
   - Exact IPZ sparsification on critical `m = 4.26n` (`24/24` SAT-equiv verified against CDCL) incurs exponential leaf blowup `2^{0.3107 n}` (`theta_1 = 5`, `R^2 = 0.9499`, `960 -> 10,496` mean leaves) and `2^{0.2661 n}` (`theta_1 = 6`).
   - Exact 1-UIP CDCL UNSAT resolution steps (`n = 16..34`) scale as `2^{0.1203 n}` (`R^2 = 0.9710`, width `5.50 -> 8.40`), tracking the BSW barrier term `(w - 3)^2 / n` (slope `2.764`). Expander Tseitin controls (`n = 18..33`, 100% UNSAT) scale at `2^{0.1960 n}` (width `12.75`) vs. bounded-treewidth ladder Tseitin `2^{0.1241 n}`. Pure Schoning flips scale at `2^{0.2294 n}` vs. biased walk `2^{0.1453 n}`.
2. **Pillar 2 -- Williams Split-`(n/2, n/2)` Batched Polynomial & Strassen-MM Collapse (`76/76` SAT/UNSAT match, `n = 12..24`):**
   - At `n = 24, m = 102`, critical 3-CNF crosses `78.50` clauses (`~3.17 n`, theoretical `3.195 n`), driving `F_2`-rank to `44.50` (`~2.20 n`), unique boundary states `U_L` to `847.50` (`2^{0.404 n}`), and Strassen multiplications to `73,407,488` (`2^{0.738 n}`, `R^2 = 0.9945`).
   - By contrast, bounded-cutwidth (`k = 4`) collapses `17,921.8x` (`4,096` muls) and `ACC^0 / MOD_6`-filtered crossing collapses `143,374.0x` (`512` muls), directly quantifying the Crossing-Clause Rank / Degree Blowup barrier.
3. **Pillar 3 -- Catalytic-Space DPLL / Unit-Propagation Evaluator (FIPS 180-4 SHA-256 Verified):**
   - Across `144/144` instances (`n = 16..32`), catalytic DPLL achieves `100%` SAT/UNSAT agreement with reference CDCL using `56` bytes of clean state vs. `135,024` bytes peak CDCL (`2,411.14x` clean-space compression), with bit-exact FIPS 180-4 SHA-256 tape restoration matching `hashlib.sha256` (`34,051` writes = `34,051` uncomputes) and both kill-switches (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`) detected, while UNSAT search nodes conserve `2^{0.1570 n}` time.

## 2. Reproducibility

- `python3 -B -W error audit_wall4_sparsification_seth_leap.py` (pure stdlib; compiles `wall4_sparsification_seth_leap.c` inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill-switches).
