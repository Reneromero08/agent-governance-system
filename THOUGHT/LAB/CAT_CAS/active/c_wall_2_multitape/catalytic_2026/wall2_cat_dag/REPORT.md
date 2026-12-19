# C-Wall 2 Escape Condition (3): Catalytic DAG Evaluation Without Tree Unwinding

MOONSHOT_BRANCH: C-Wall 2 (Multitape TM / Catalytic DAG Evaluation)
CORE_TARGET: Test Escape Condition (3) -- catalytic evaluation of high-treewidth grids G_w and balanced_s5_pingpong P_w without tree unwinding
BRANCH_STATUS: OPEN

## 1. Executive Summary

Following the three Williams conservation laws (`wall2_williams/`), we tested **Escape Condition (3)** -- evaluating high-treewidth DAGs catalytically without `2^H` tree unwinding -- on both the canonical `w x w` grid `G_w` (`T = w^2`, depth `2w - 1`, `tw = w`) and the immutable `core_wall2_harness.py` target `balanced_s5_pingpong` `P_w` (`T = w^2`, Hamiltonian depth `w^2`). **C-Wall 2 remains `OPEN`**: Escape Condition (3) is closed for polynomial-time nonlinear DAG evaluation and unconditionally closed (even in exponential time) on `P_w`.

1. **Exact C99-vs-Python Oracle Lock (`cat_dag_sim.c`, `audit_wall2_cat_dag.py`):**
   - C99 `S_5` simulator matched `core_wall2_harness.py` bit-for-bit on `6/6` widths `w in {4, 6, 8, 12, 16, 32}` (`q_final = 18, 80, 64, 6, 22, 108`).
2. **Theorem 1 (Linear vs. Nonlinear Cross-Term Dichotomy):**
   - A linear `w x w` grid `G_w` admits 2-pass catalytic cancellation in `S_clean = 2*ceil(log2 w) + 2 = O(log T)`, `S_cat = w^2`, `T_eval = 4*w^2` (verified `6/6` for `w = 4..32`, exact FIPS 180-4 SHA-256 restore; `w = 32` SHA-256 prefix `7f8c1183f8f7d7f0`).
   - Nonlinear / `S_5` grids fail 2-pass cancellation via `tau_1 * v_2 ^ v_1 * tau_2` cross-terms: SHA-256 restored `120/120`, while output was corrupted in `5/20, 12/20, 10/20, 5/20, 6/20, 8/20` trials across `w = 4..32`.
3. **Theorem 2 (Fan-Out-2 Gray-Code Layer-Batching Lower Bound):**
   - Even 2-color anti-diagonal Gray-code batching on nonlinear `G_w` must visit all 4 corners of `{0, 1}^2` per layer to cancel `{1, tau_E, tau_O, tau_E*tau_O}`, forcing `C(d) = 4*C(d-1) + O(w)` and `T_bat(w) = Theta(16^w) = 2^{Theta(sqrt(T))}` (exact BCKLS verified on `w = 2..5`: unbatched steps `8, 108, 1556, 19956`; batched steps `12, 244, 5108, 69748`; `100%` oracle and SHA-256 match).
4. **Theorem 3 (Super-Block Cook-Mertz Separation: `G_w` vs. `P_w`):**
   - *Oriented `G_w` (`H = 2w - 1`):* Acyclic `s x s` super-blocks (`0/66` cyclic across `2 <= s < w`) achieve `S_CM(G_w, s*) = O(T^{1/4} sqrt(log T))` (verified via real Cook-Mertz `F_17` on `G_4, s = 2`: depth `7 -> 3`, `1,880` ops, oracle & SHA-256 `true`; at `w = 32`: `S = 64` at `s = 7`, `log2 T = 58.2`), but force `log2 T_CM = Omega(T^{1/4} sqrt(log T))` (no `s` yields polynomial time).
   - *`balanced_s5_pingpong` `P_w` (`H = w^2 = T`):* **`66/66` 2D `s x s` super-block contractions (`2 <= s < w`) are `100%` cyclic** (alternating L->R / R->L back-edges), locking even exponential-time Cook-Mertz to `Omega(sqrt(T log T))` space (at `w = 32`, best acyclic Williams+CM needs `S = 84` vs. direct in-place `S = 39`).

## 2. Reproducibility

- `gcc -std=c99 -O3 -Wall -Wextra -Werror cat_dag_sim.c -o cat_dag_sim -lm` (no binaries committed).
- `python3 -B -W error audit_wall2_cat_dag.py` (verifies C99 output against `moonshot_core/core_wall2_harness.py` and runs `--self-test`).
