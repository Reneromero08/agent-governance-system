# C-Wall 4 Moonshot Leap: Polynomial Calculus (F_2 vs. F_257), Degree-2/4 SoS Fooling, Montanaro Quantum Backtracking vs. QAOA & Catalytic PC/QAOA Evaluator

MOONSHOT_BRANCH: c_wall_4_weak_eth
CORE_TARGET: C-Wall 4 (Weak ETH / SoS-PC Proof Complexity & Quantum 3-SAT)
BRANCH_STATUS: OPEN
Research-Gate: diagnostic C99 Polynomial Calculus, SoS/Sherali-Adams, quantum SAT statevector, and catalytic audit only

## 1. Executive Summary

We executed a three-pillar C99 + pure-stdlib Python moonshot leap on `C-Wall 4` (`3/3` C99 sources compile cleanly under `gcc -std=c99 -O3 -Wall -Wextra -Werror -lm`; `run_wall4_sos_pc_and_quantum_sat_leap.py` passes all independent checks under `-B -W error` with exact Python PC, `cmath` statevector, and FIPS 180-4 SHA-256 `hashlib` cross-checks plus both kill controls). **C-Wall 4 remains `OPEN`**, with three decisive findings:

1. **Pillar 1 -- Polynomial Calculus (`F_2` vs. `F_257`) & Degree-2/4 SoS (`pillar1_sos_pc_sat_barrier.c`):**
   - On UNSAT Tseitin / 3-XOR expanders (`n = 9..20`: `K_{3,3}`, Wagner `M_8`, Petersen, Cubic Expander 12, Heawood-1), `F_2`-PC refutes every instance at exact degree `1`, whereas `F_257`-PC explodes (`d_PC >= 4`, echelon rank up to `4,024`), and high-girth expanders (Petersen girth `5`, Heawood-1 girth `6`) fool both Degree-2 and Degree-4 SoS with PSD moment matrices (`lambda_min >= -2.22e-16`, constraint residual `0.0`).
   - On critical random UNSAT 3-SAT (`alpha = 4.26, n = 10..18`), `F_2`-PC loses its linear advantage and tracks `F_257`-PC identically, with mean refutation degree climbing from `3.000` (`n = 10`) to `3.667` (`n = 18`, max `4`). Independent Python cross-check matches `100%`.
2. **Pillar 2 -- Grover / Montanaro Quantum Backtracking vs. Exact Statevector QAOA (`p = 1..4`, `pillar2_quantum_sat_qaoa_walk.c`):**
   - Python `cmath` cross-check (`n = 8`): max complex amplitude error `6.206e-17`.
   - On critical unique-SAT 3-SAT (`n = 8..18`), Montanaro (2018) quantum backtracking (`sqrt(T * n)`) scales as `1.1033^n` (`28.88` queries at `n = 18` vs. `402` for Grover -- a `13.9x` query reduction, beating both Grover `1.4142^n` and classical PPSZ `1.3070^n`); on XOR-3-SAT (`n = 8..16`), it scales as `1.1310^n`.
   - Exact statevector QAOA (`p = 1..4, n = 8..14`) suffers exponential `P_SAT` decay at every fixed depth (`9.71e-3 -> 1.87e-4` at `p = 1`; `8.67e-2 -> 2.33e-2` at `p = 4`) and plateaus between `p = 3` (`gamma = 0.3124`, amplified base `1.1144`) and `p = 4` (`gamma = 0.3388`, amplified base `1.1246`) under the Low-Depth Localization / Overlap-Gap Barrier.
3. **Pillar 3 -- Catalytic-Space PC & QAOA Evaluator (`pillar3_catalytic_pc_qsat.c`):**
   - Bit-exact C99 FIPS 180-4 SHA-256 equals Python `hashlib.sha256` (`444ea7029af342afd1fdbc980af2aada8588dba5701b8fdd7aca720fe47c0a22`).
   - `100%` exact match across `n = 8..14` (QAOA max amplitude error `8.963e-13`), achieving `470.00x` clean-space compression on `F_2`-PC (`64 B` vs. `30,080 B`) and `2,048.00x` on QAOA (`128 B` vs. `262,144 B`) at `n = 14`; kill controls fail cleanly (`--kill-corrupt-tape` `rc = 2`, `--kill-skip-uncompute` `rc = 3`).

## 2. Reproducibility

- `python3 -B -W error run_wall4_sos_pc_and_quantum_sat_leap.py` (pure stdlib; compiles all 3 C99 sources inside a temporary directory under `-std=c99 -O3 -Wall -Wextra -Werror -lm`, verifies Pillars 1-3, FIPS SHA-256 restoration, and both kill controls).
