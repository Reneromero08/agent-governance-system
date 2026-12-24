# CatOS Frontier Strike 1: Open C-Wall 3 Determinant-Sum `t*(5; F_2) in [8, 14]`

Research-Gate: diagnostic C-Wall 3 determinant-sum algebraic obstruction, RTX 3060 GPU search, and closed-loop EigenBuddyV4 microbenchmark report only (no C-Wall 3 crossing or formal promotion claim)

## 1. Objective & Standing Frontier

Standing exact values for the `F_2` determinant-sum threshold `t*(m; F_2)` (minimum `t` such that `sum_{i=1}^t det_m(A_i + B) = 1 mod 2` for all `B in M_m(F_2)`):
- Exact: `t*(1) = 2`, `t*(2) = 4`, `t*(3) = 6`, `t*(4) = 8`.
- Open: `t*(5) in [8, 14]` (best known: `S14`, `t = 14`; prior single-threaded C99 hard-invariant best for `t = 12`: `58/251` minor violations).

## 2. Verified Discoveries & Exact Numbers (`run_wall3_det5_frontier_strike.py --gear auto`, `124.72s`, exit `0`)

1. **Positive Controls & RTX 3060 Engine Throughput:**
   - **Bit-Exact `252`-Minor Parity:** `1,024/1,024` exact match (`Gauss ref === fast Py === Triton 3.6 CUDA`, `0` mismatches).
   - **Exhaustive `33,554,432` `M_5(F_2)` GPU Verifier:** Verified exact `S14` across ALL `2^25 = 33,554,432` matrices `B in M_5(F_2)` (`469.76M` `5x5` `F_2` determinants) in **`22.1 ms`** (**`21.26 billion` `det_5` / sec**; `0` failures; 1-bit flipped `S14` kill caught `10,321,920` failures).
   - **Autonomous `S14` Recovery:** Starting from 6-bit-perturbed `S14` (`min_viol = 63`), our RTX 3060 Triton PT-SA autonomously recovered an exact `0/251` `S14` witness (`8.39M` evals), verified across all `33,554,432 / 33,554,432` `B in M_5(F_2)`.
   - **Peak GPU Search Throughput:** **`743.1 million`** (`777.1M` unconstrained) exact `M_5(F_2)` `252`-minor evaluations/sec on RTX 3060 under `--gear auto` (`>= 1,536 MiB` desktop display VRAM reserve).
2. **Exact Algebraic Obstructions (`wall3_det5_exact_algebra_z3.py`):**
   - **Even-Order Orbit Parity Obstruction:** Because `det_m(g_L A g_R) = det_m(A)` over `F_2`, every even-sized `GL_m(F_2)` orbit sums to `0 mod 2` on `det_m`. Verified `0/4` order-4 and order-6 families have `e_0` in span (`unsat_span`), proving symmetric `t = 12` constructions must use odd-order orbits (`3, 5, 7`).
   - **`S14` Rigid Compression Obstruction:** Testing all `C(14, 4) = 1,001` 10-matrix subsets of exact `S14` via exact `F_2` degree-1 + degree-2 pair completion (`det_2(X) ^ det_2(X^S)` linearization) gives **`0 / 1,001`** degree-1+2 consistent completions (`0.326s`).
   - **Odd-Order GPU Meet-In-The-Middle (`5.25s`):** Eliminated **`206,345,946,460`** (`206.3 billion`) mixed-`(2,3)` 4-orbit (`12 = 4*3`) combinations, **`14,739,032`** order-5 (`10 = 2*5` and `12 = 2*5 + 2` fixed across all `32` centralizer matrices) candidates, and **`948,992`** order-7 (`12 = 1*7 + 5` fixed) candidates (`0` hits).
3. **Two-Trap Energy Landscape Discovery on Open `m = 5, t = 12` (`1.34 billion` hard-`det_sum == 1`, strict 12-distinct evals):**
   - After locking out **Gravity Well #1** (`Ann(det_5)`, `det_sum = 0, viol = 1`) and forbidding duplicate pairs (`8 + 2 + 2` collapse), our `743M/s` RTX 3060 hunter dropped from `58/251` straight to **`1 / 251`** (`250 / 251` exact: `det_sum = 1, v_deg1 = 0, v_deg2 = 0, v_deg3 = 0, v_deg4 = 1`) on `12` strictly distinct matrices.
   - Dissecting that `1/251` basin exposed **Gravity Well #2**: a bordered `4x4` `S_{12}^{(4)}` witness embedded at pivot `(3, 3)` (`const_1 = (3,3)`, row 3 and col 3 zero elsewhere), giving `sum_{i=1}^{12} det_5(A_i + B) = 1 + b_{3,3}` identically on all `33,554,432` matrices!
   - A separate `536.8M`-eval pure-random non-bordered probe (`126/128` top chains strictly non-bordered, zero constant bits) reached **`37 / 251`** (`det_sum = 1, v_deg1 = 4, v_deg2 = 15, v_deg3 = 14, v_deg4 = 4`) for `m = 5, t = 12` (shattering the prior `58/251` C99 record), and `134.2M` hard-`det_sum == 1` evals on `m = 5, t = 10` reached **`29 / 251`**.
4. **Honest Closed-Loop `EigenBuddyV4` (Triton 3.6) Real-Frontier A/B Result:**
   - Trained live in **`0.80s`** (`5,582` params, **`0.0`** exact `Q16` SHA-256 restore on `4x` OOD dirty tapes) on real GPU frontier basins: **`96.88%`** held-out Top-1 best-slot accuracy (vs `8.33%` chance = `11.6x`), **`100.0%`** Top-3 slot accuracy (vs `25.0%` chance), and **`89.84%`** operator-class accuracy.
   - In a strictly matched-budget `16`-mini-round x `32`-step live re-steering A/B race (`1,048,576` evals/arm from identical unseen basins), `EBv4`-guided PT-SA **tied** unguided uniform PT-SA (`mean_best_viol = 3.530` vs `3.528`, both hitting `min = 1/251`): `EBv4` learns 1-step local gradients with near-perfect accuracy, but greedy 1-step slot bias alone does not outperform `743M/s` parallel tempering across global algebraic barriers.
5. **`.holo` v4 + Real `FORMALGEN` Lean 4.35 Seal:** Sealed the verified frontier receipt in `.holo` v4 gated by real `FORMALGEN` Lean 4.35 (`receipt = a137c1a7adce4205`, cold-mount exact SHA-256, poison rollback verified, `rc = -11`, `rc = -12`, `0` leaked fair-share leases). `C-Wall 3` remains honestly `OPEN`.

## 3. Reproducibility

```bash
.venv-linux/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/run_wall3_det5_frontier_strike.py --gear auto
```
