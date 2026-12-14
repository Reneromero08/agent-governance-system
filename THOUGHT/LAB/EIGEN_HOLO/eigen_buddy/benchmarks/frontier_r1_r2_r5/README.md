# EIGEN_BUDDY Frontier Benchmarks (`R1`-`R6`, `vr`/`CatalyticCore` ablations, and Differential CATVM Bridge)

Self-contained, deterministic CPU benchmarks covering **all six open targets (`R1`-`R6`)** in [ROADMAP.md](../../ROADMAP.md) and [HORMIGUA-20261214010800](../../../../_refactor/handoffs/HORMIGUA-20261214010800.md) without modifying any pinned source files (`core/attention.py` remains untouched at SHA-256 `a606fbba...`, `core/catalytic_core.py` untouched).

## Summary of verified results

1. **`R1 + R5` Zero-Lookup Arithmetic, `vr`-Init & `CatalyticCore` Ablations (`r1_r5_arithmetic.py`, `r1_r2_closure.py`)**
   - Strictly disjoint `(a, b, op)` train/test splits (`2,880 / 720`, zero `mul_table`, zero `op_scale`/`op_bias`), plus unseen operand extrapolation `31..40` (`400` cases).
   - Fixing `core/attention.py:148` `('vr', self.vi)` in isolation jumps `M0 -> M0b` by **+12.1 pp** (`54.7% -> 66.8%`) and `M2 -> M2b` `*` by **+15.7 pp** (`51.5% -> 67.2%`).
   - At `d=32`, 60 epochs, compact 1-hidden head (`r1_r5_arithmetic.py`): `M4` (`22,979` params) reaches `94.0%` held-out (`* = 79.5%`) and **`96.0%` zero-shot `31..40` `*`** vs `2.0%` for matched real-only `M6` (**+94.0 pp**).
   - **Closing `R1 >= 90%` (`r1_r2_closure.py`, `d=64`, 100 epochs, CosineAnnealingLR):**
     - `R1_native_d64_re_im` (`90,499` params): **`96.39%`** overall, **`90.64%`** held-out `*` (**clears `R1 >= 90%`**).
     - `R1_catalytic_fixed_d64` (isolated fix of `catalytic_core.py`'s parity-2 `Q/K` swap + ignored `si`, only **`65,925` params** — 58% fewer than real-only `156,417`): **`98.75%`** overall, **`96.49%`** held-out `*` (beating legacy `CatalyticCore` `89.47%` by **+7.02 pp** on `*` and beating real-only `93.57%` with less than half the params).
     - Honest limit: the deeper 3-layer MLP head used for `1..30` precision overfits zero-shot `31..40` (`1-6%`) vs the compact `r1_r5_arithmetic.py` head (`96.0%`).
2. **`R2` Unseen Prime Moduli `23..59` — Both Bilinear and Pure-Attention (`r2_unseen_moduli.py`, `r1_r2_closure.py`)**
   - Trained strictly on `mod 2..19`, tested zero-shot on unseen primes `23, 29, 31, 37, 41, 43, 47, 53, 59` with zero Python `%` in forward or decode.
   - Legacy discrete `nn.Embedding` (`C0`): `0.0%` (`add`).
   - Continuous `U(1)` winding-phase `NativeEigenCore` (`r2_unseen_moduli.py`, bilinear readout): **`94.4%`** `(a+b)`, `88.4%` `(a-b)`, `84.5%` `(2a+b)` vs real-only (`55.3%`, `58.0%`, `65.3%`).
   - **Pure-attention `R2` (`r1_r2_closure.py`, ZERO `za*zb` bilinear head — reads ONLY `z_out[:, -1, :]`):** **`95.11%`** `(a+b)` vs `54.00%` real (**+41.11 pp**, **clears `R2 >= 90%`**), **`88.67%`** `(2a+b)` vs `50.74%` real (**+37.93 pp**), `66.37%` `(a-b)` vs `41.48%` real (**+24.89 pp**).
3. **`R3` Non-Hebbian Forward-Only Credit Assignment at `V = 248,000` (`r3_forward_credit.py`, `r3_results.json`)**
   - Exact `V = 248,000` softmax denominator (`uniform CE = 12.4212`) on strictly disjoint code-token prompts, wrapped in `torch.no_grad()` (zero `.backward()`, zero layer-by-layer chain rule).
   - **Regime A (`W_out` frozen):** `M0_hebbian_legacy` (`12.4226`, `0%`), `M2_catalytic_pert_spsa` (`12.4189`, `0%`, `60/60` SHA-256 restored), and `M3_pepita_two_forward` (`12.4216`, `0%`) stay trapped at `12.42`; **`M1_dfa_phase_broadcast`** genuinely moves the 2-layer complex `NativeEigenCore` (`test_ce = 10.2373`, `21.74%` top-1 vs `0.00%` shuffled null).
   - **Regime B (joint core + readout, still zero `.backward()`):** `M0_hebbian_legacy` stays at `12.4218` (`0%`), while **`M1_dfa_phase_broadcast`** reaches **`test_ce = 1.1676 < 4.0`** (`84.78%` held-out top-1 over `248,000` classes; shuffled null `9.3371`; `.backward()` ceiling `0.0377`).
   - Honest limit: structured synthetic code vocabulary embedded inside the exact `V = 248,000` softmax space (not 27B Qwen pretraining weights); `M1` uses output `W_out^T` once at the logit boundary before fixed random `B_l` layer broadcast.
   - **100% weight-transport-free `R3` (`r3_r6_stress.py`, `r3_r6_stress_results.json`):** replaces even `W_out^T` with an independently seeded uncorrelated random matrix `B_out` (`cos(W_out^T, B_out) = -0.0001`). Under joint updates (strictly `torch.no_grad()`, zero `.backward()`, zero weight transport), `W_out` dynamically aligns with `B_out^T` and hits **`test_ce = 0.6296 < 4.0`** (`86.96%` top-1 over `248,000` classes vs `5.5427` shuffled null); freezing `W_out` prevents alignment (`12.9789`, `0.00%`), cleanly confirming the Feedback Alignment mechanism.
4. **`R4` Directional `Df` Stability Across 100 Cycles (`r4_df_stability.py`, `r4_results.json`)**
   - Raw (`-16.69%`) and global phase noise (`-16.34%`) fail; per-dimension phase jitter (`-1.04%`) and orthogonal mean-repulsion (`-6.46%`) pass `<= 10%`.
5. **`R6` Pure VSA Syntax Generation Without Attention or Hints (`r6_vsa_syntax.py`, `r3_r6_stress.py`)**
   - Zero attention, zero `.backward()`, zero grammar masks, zero intent hints, zero Fibonacci fallback; evaluated autoregressively on 8 held-out Python function prompts with unseen function & variable names (`p, q, u, v, w, r, arr`).
   - Legacy `k=1` additive (`V0`): `mean_consec = 1.38`, `ast = 3/8`. Pure unit-torus-whitened multi-scale `k=1..4` VSA with catalytic local role superposition (`V4_catalytic_torus_multiscale_k1_4`, `dim = 8192`): **`mean_consec = 2.62`**, **`7/8` cases `>= 2` consecutive exact tokens**, **`79.0%` token accuracy**, **`7/8` Python `ast.parse()` valid**, **`8/8` SHA-256 bit-exact restorations**; both negative controls (`Null_phase_stripped` and `Null_shuffled_binding`) collapse to **`0.00` consecutive / `0/8` AST valid**.
   - **Scaled 60-function frontier (`r3_r6_stress.py`, `20` held-out prompts across 10 idioms):** flat scaling from `N=20 -> 40 -> 60` functions at `D=16384` (**`mean_consec = 3.25`, `max = 7`, `16/20 >= 2`, `81.71%` token acc, `15/20` AST valid, `20/20` SHA-256 restored** vs `0.00` on both nulls).
   - Honest limit: controlled Python syntax suites, not full HumanEval natural-language-to-code.
6. **Opt-In Core `v2` Modules & Downstream Multi-Task / Multi-Line `R6` Frontier (`../../core/attention_v2.py`, `../../core/catalytic_core_v2.py`, `core_v2_multitask_and_r6_raw.py`)**
   - Drop-in `MultiHeadComplexAttentionV2` (fixes `attention.py:148` `vr` init typo + single-pass `head_metrics_from_si`) and `CatalyticCoreV2` (fixes parity-2 `Q/K` swap with reversible `CatalyticFeistelV2` + `SiCoupledCurvatureV2`), verified by 6 new unit tests (`122/122` total pytest) while leaving pinned `core/attention.py` (`a606fbba...`) untouched.
   - **Unified 4-domain multi-task benchmark (`core_v2_multitask_results.json`):** `CatalyticCoreV2` (`42,025` params, 25% smaller) jumps held-out arithmetic to **`90.0%`** (`* = 74.6%`) vs `legacy_native` (`79.8%` / `57.5%`) and `legacy_catalytic` (`77.2%` / `56.7%`), and lifts unseen prime moduli `17..29` from `38.5%` (`legacy_catalytic`) to **`67.7%`** (`+29.2 pp`, matching `legacy_native` `69.8%`), while `v2_attention` without curvature gets `87.6%` arith / `52.7%` unseen mod (showing curvature modulation aids multi-task modular transfer). Honest limit: on the tiny 4-item unseen 4-bit parity split, `v2` scored `2/4 (50%)` vs `3/4 (75%)` for legacy.
   - **Unassisted multi-line HumanEval-style `R6` (`10` idioms: `abs, max, min, is_even, factorial, sum_list, count_pos, diff_sq, clamp, gcd` with unseen vars):** raw-token VSA without role binding collapses (`mean_consec = 0.20`, `7.8%` tok, `2/10` AST), whereas automatic header-scan catalytic role VSA (zero manual role dicts, zero attention/hints) hits **`mean_consec = 4.70`, `max = 11` (`gcd`), `9/10 >= 2`, `96.1%` tok acc, `9/10` AST valid, `10/10` SHA-256 restored** vs `0.00 / 0/10` on phase-stripped null.
7. **Differential Arbitrary-Dirty-State CATVM -> EIGEN_BUDDY Bridge (`catvm_differential_bridge.py`, `catvm_diff_results.json`)**
   - `64/64` randomized dirty tapes in `F_103^12` (`depth = 64`): antipodal `-9` vs `+9` outputs, `64/64` dirty-state invariance & SHA-256 restoration, `64/64` native complex separation, all 6 negative controls kill.

## Reproduce

From `THOUGHT/LAB`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/catvm_differential_bridge.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r4_df_stability.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r6_vsa_syntax.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r2_unseen_moduli.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r1_r5_arithmetic.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r1_r2_closure.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../../.venv-linux/bin/python -B EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/r3_forward_credit.py
```
