# Adversarial Refutation Report #1: Q7 (`q07_multiscale`) - Statistical, Seed Sensitivity, Rare-Event Bias & Spectral Variance Lens

**Date:** 2026-12-08
**Target:** Living Formula v2.3, Q7 (`q07_multiscale`, Prediction `P-003`)
**Role:** Adversarial Refuter #1 (Statistical, Seed Sensitivity, Rare-Event Bias & Spectral Variance Lens)
**Refutation Script:** `THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/refute_q07_stats.py`
**Command Executed:**
```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/refute_q07_stats.py
```
**Exit Code:** `0`
**VERDICT:** `REFUTATION`

---

## Executive Statement (Which Attack Succeeded and the Real Explanation)

**Attack 1 (C1 Seed Sensitivity & Rare-Event Heteroscedasticity / Jensen's-Inequality Attack) SUCCEEDED decisively, refuting the seed-robustness and statistical validity of Q7's pinned C1 verification.** Under the exact preregistered P-003 measurement specification (`B = 256`, `T = 200`, `N = 51,200` byte slots per condition, unweighted OLS of `Df_hat = log(S_AB)/log(sigma)` vs `Df_A + Df_B` requiring `slope in [0.98, 1.02]` and `abs(intercept) <= 0.05`), C1 passes on only **13/25 (52.0%)** of independent fresh parallel seeds and **12/25 (48.0%)** of independent fresh sequential seeds -- making the original `VERIFIED` outcome (`seed = 20261908`, `intercept = -0.048294`, clearing `0.05` by only `0.001706` or `3.41%` of the bound, and flipping to FAIL if the rarest cell drops by 1 single surviving byte out of 51,200) a **coin-flip seed-lottery artifact**. In fact, the original script's own sequential check (`seed = 20261909`, already stored inside `results/q07_metrics.json`) **already failed both** `Df_hat` slope (`1.027905`) and `Df_hat` intercept (`-0.097531`), yet was left ungated. The exact mathematical root cause is extreme heteroscedasticity and Jensen's-inequality log bias at Pair 12 (`M = 0x03`, `(Df_A, Df_B) = (3, 3)`), where `p_th = 0.25^6 = 1/4096` yields an expected count of only `E[K_12] = 12.5` surviving bytes: Pair 12 sits at the maximum OLS leverage endpoint (`w_slope = +0.1000`, `w_int = -0.3167`), contributes **87.5%** of total OLS intercept variance (`SD(OLS_int) = 0.07326` vs half-width `0.05`), and introduces an upward Jensen bias of `+0.03141` in `Df_hat_12` that shifts `E[OLS_int]` to `-0.01063`, producing an unavoidable **47.46% null failure rate** (exact 100,000-draw Binomial Monte Carlo) even when the underlying law is 100% exact. Crucially, diagnostic estimators prove this is a **finite-sample unweighted-OLS protocol failure rather than a failure of the underlying Feistel independence law**: on the exact same 25 parallel seeds, Inverse-Variance WLS passes **25/25 (100.0%)**, Exact Binomial MLE passes **25/25 (100.0%)**, and pooling all 25 seeds (`N = 1,280,000` slots/pair) gives Pearson `chi2 = 15.573` (`df = 12`, `p = 0.2116`, `MLE slope = 0.997610`, `MLE intercept = +0.004577`). Meanwhile, C2 empirical covariance (`N = 4000`) passes **25/25 (100.0%)** fresh seeds within P-003's explicitly scoped equal-mode-variance regime, while unequal per-mode variance (`v_A = 1.0, v_B = 3.0`) causes up to **20.0%** subadditive collapse on orthogonal disjoint subspaces and weak overlap `rho = 0.10` stays inside the 2% C2 tolerance (`rho_crit = 0.1429`).

---

## Detailed Findings Across the Full Attack Surface

### Section 0: Baseline Exact Reproduction & Hidden Sequential Failure

Independent re-implementation of the SHA-256 counter-mode Feistel fabric reproduced `results/q07_metrics.json` to `0.00e+00` maximum absolute difference (with `0` invertibility residual bytes):

- **Original Parallel (`seed = 20261908`):**
  - `Df_hat` OLS: `slope = 1.00963542`, `intercept = -0.04829407`, `K_12 = 11 / 51,200` (`E[K_12] = 12.5`).
  - Margin to P-003 `abs(intercept) <= 0.05`: **`0.001706`** (`3.41%` of bound).
  - **1-byte sensitivity:** Changing `K_12` from `11` to `10` out of `51,200` bytes moves `Df_hat_12` from `6.0922` to `6.1610`, yielding `OLS slope = 1.016511` and `OLS intercept = -0.070065` -> **FAILS C1**.
- **Original Sequential (`seed = 20261909`, already recorded in `results/q07_metrics.json`):**
  - `K_12 = 8 / 51,200` (`z = -1.27`, a completely normal sampling draw).
  - `Df_hat_seq` OLS: **`slope = 1.02790472`** (FAILS `[0.98, 1.02]`), **`intercept = -0.09753073`** (FAILS `[-0.05, +0.05]` by nearly 2x).
  - `run_q07_multiscale.py` only evaluated `S_seq vs S_AB` in stdout and never applied the C1 `Df_hat` gate to its own sequential run.

---

### Section 1: Attack 1 -- C1 Seed Sensitivity, Rare-Event Jensen Bias & Estimator Diagnostics

#### 1A. Analytical Leverage & 100,000-Draw Exact Binomial Null Proof

For `x = Df_A + Df_B in {2, 3, 4, 4, 5, 6}` repeated across `M in {0x01, 0x03}` (`x_bar = 4.0`, `S_xx = 20.0`):
- Pair 12 (`0x03`, `(3,3)`): `p_th = 0.00024414` (`1/4096`), `E[K_12] = 12.50`, `w_slope = +0.1000`, `w_int = -0.3167`.
- Delta-method variance decomposition: `SD_delta(Df_hat_12) = 0.2040`, accounting for **87.4%** of total OLS slope variance (`SD_delta(slope) = 0.0218` vs half-width `0.0200`) and **87.5%** of total OLS intercept variance (`SD_delta(int) = 0.0691` vs half-width `0.0500`).
- **100,000-draw exact `Binomial(51200, sigma^Df)` null Monte Carlo (exact law true):**
  - Zero-survival (`K = 0 -> NaN`) draws: `0 / 100,000`.
  - Pair 12 `Df_hat`: `mean = 6.03141` (**exact Jensen upward bias = `+0.03141`**), `sd = 0.21807`.
  - `OLS Df_hat slope`: `mean = 1.00359` (`+0.00359` bias), `sd = 0.02314`, pass `[0.98, 1.02]` = **63.65%**.
  - `OLS Df_hat intercept`: `mean = -0.01063`, `sd = 0.07326`, pass `abs <= 0.05` = **52.84%**.
  - `OLS Df_hat R2 >= 0.99`: **97.52%**.
  - **Joint pass rate of all 3 `Df_hat` OLS bounds under exact law:** **52.54%** (**47.46% null failure rate**).

#### 1B. Exact Pass Rates Across 25 Completely Independent Fresh Seeds (`B = 256, T = 200`)

| C1 Sub-Criterion (P-003) | Parallel 25 Fresh Seeds | Sequential 25 Fresh Seeds | Exact Binomial Null (100k) |
| --- | --- | --- | --- |
| `S_AB` OLS `R2 >= 0.99` | 25/25 (100.0%) | 25/25 (100.0%) | -- |
| `S_AB` OLS `slope in [0.98, 1.02]` | 25/25 (100.0%) | 25/25 (100.0%) | -- |
| `S_AB` OLS `abs(intercept) <= 0.01` | 25/25 (100.0%) | 25/25 (100.0%) | -- |
| `outliers_th_vs_prod <= 1` | 25/25 (100.0%) | -- | -- |
| `outliers_emp_vs_prod <= 1` | 25/25 (100.0%) | -- | -- |
| `outliers_th_vs_theory <= 1` | 25/25 (100.0%) | 25/25 (100.0%) | -- |
| `outliers_emp_vs_theory <= 1` | 25/25 (100.0%) | 25/25 (100.0%) | -- |
| `outliers_ok` (all 4 <= 1) | 25/25 (100.0%) | 25/25 (100.0%) | -- |
| `Df_hat` OLS `R2 >= 0.99` | 25/25 (100.0%) | -- | 97.52% |
| **`Df_hat` OLS `slope in [0.98, 1.02]`** | **16/25 (64.0%)** | **12/25 (48.0%)** | **63.65%** |
| **`Df_hat` OLS `abs(intercept) <= 0.05`** | **13/25 (52.0%)** | **12/25 (48.0%)** | **52.84%** |
| **OVERALL C1 PASS (all bounds)** | **13/25 (52.0%)** | **12/25 (48.0%)** | **52.54%** |

Empirical summary across the 25 fresh parallel seeds:
- `K_12`: `mean = 12.84`, `sd = 2.76`, `min = 9`, `max = 18` (expected `12.50`, `sd = 3.54`).
- `OLS Df_hat slope`: `mean = 0.99788`, `sd = 0.01931`, range `[0.95993, 1.02782]`.
- `OLS Df_hat intercept`: `mean = +0.00433`, `sd = 0.05797`, range `[-0.07495, +0.13179]`.
- Empirical correlations: `corr(Df_hat_12, OLS_df_intercept) = -0.9028`, `corr(OLS_df_slope, OLS_df_intercept) = -0.9889`.
- Sequential 25 fresh seeds: `OLS Df_hat intercept` range `[-0.34519, +0.18920]` (`sd = 0.10972`), `slope` range `[0.94351, 1.10463]` (`sd = 0.03318`).

#### 1C. Distinguishing Finite-Sample Noise from Systematic Law Failure (WLS, MLE, Pooled & `T = 1000`)

| Estimator (Same 25 Parallel Seeds, `B=256, T=200`) | Slope (`mean +/- sd`) | Slope Pass | Intercept (`mean +/- sd`) | Intercept Pass | Joint Pass |
| --- | --- | --- | --- | --- | --- |
| Unweighted OLS (P-003 spec) | `0.99788 +/- 0.01931` | 16/25 | `+0.00433 +/- 0.05797` | 13/25 | **13/25 (52.0%)** |
| Empirical Inverse-Variance WLS | `0.99728 +/- 0.00580` | 25/25 | `+0.00525 +/- 0.01471` | 25/25 | **25/25 (100.0%)** |
| Theoretical Inverse-Variance WLS | `0.99799 +/- 0.00592` | 25/25 | `+0.00379 +/- 0.01490` | 25/25 | **25/25 (100.0%)** |
| Exact Binomial MLE (count space, zero Jensen bias) | `0.99763 +/- 0.00587` | 25/25 | `+0.00454 +/- 0.01480` | 25/25 | **25/25 (100.0%)** |

- **Pooled 25-seed Feistel goodness-of-fit (`N_pool = 1,280,000` slots/pair, `E[K_12] = 312.5`):**
  - `Pooled K_12 = 321` (`z = +0.481`), 12-pair Pearson `chi2 = 15.573` (`df = 12`, `p = 0.2116`).
  - Pooled OLS `Df_hat`: `R2 = 0.99997319`, `slope = 0.995576`, `intercept = +0.010667`.
  - Pooled Exact Binomial MLE: `slope = 0.997610`, `intercept = +0.004577`.
- **High-power `T = 1000` real SHA-256 Feistel runs (`10` fresh seeds, `N = 256,000`, `E[K_12] = 62.5`):**
  - Even at 5x sample size, unweighted OLS STILL fails 1/10 (`seed = 1528375`: `K_12 = 48`, `OLS_int = -0.05046`), giving `OLS C1 = 9/10` (matching exact Binomial null prediction `89.05%`), whereas `WLS = 10/10` and `MLE = 10/10`.
  - Sample-size power curve under exact Binomial null: `T = 200 -> 52.34%`, `T = 500 -> 74.67%`, `T = 1000 -> 89.05%`, `T = 1500 -> 95.06%`, `T = 2000 -> 97.76%`, `T = 3000 -> 99.41%`.

**Conclusion for Attack 1:** The underlying multiplicative survival law `S_AB = S_A * S_B = sigma^(Df_A + Df_B)` is statistically sound (`p = 0.2116` at `N = 1.28M`, `25/25` under WLS and Binomial MLE), but the **pinned P-003 C1 experimental protocol (`B=256, T=200` + unweighted OLS `abs(Df_hat_intercept) <= 0.05`) is REFUTED** as a seed-lottery artifact (~50% failure rate).

---

### Section 2: Attack 2 -- C1 Permutation & Partial Key-Coupling Controls

1. **500 Pair-Label Shuffles Across All 12 Pairs:**
   - Mode A (jointly shuffled outcomes `(S_AB, Df_hat)`): **`0/500 (0.00%)`** pass C1 (`max_surv_R2 = 0.7773`, `max_Df_R2 = 0.6372`; individual sub-passes: `surv_int = 7`, all other 6 criteria = `0`).
   - Mode B (shuffled `S_AB` with recomputed `Df_hat` under target `sigma`): **`0/500 (0.00%)`** pass C1 (`max_Df_R2 = 0.5086`).
   - Confirms C1 is not a permutation artifact.

2. **Partial Key-Sharing Breakdown (Real SHA-256 Feistel, `B = 256, T = 200`):**
   - **1-round prefix key sharing across all 12 pairs (identical `(L0, R0)` + shared round-1 key only):**
     - `S_AB` OLS: `R2 = 0.941068`, `slope = 1.9925`, `int = +0.01515`.
     - `Df_hat` OLS: `R2 = 0.999915`, `slope = 0.9978`, `int = -0.99405` (matches exact `-1.00000` theoretical shift; `mean(Df_hat - Df_sum) = -1.0030`).
     - Outliers (`> 3 SE`): `12/12` (both `th_prod` and `emp_prod`) -> `C1_PASS = False`.
   - **Prefix round-sharing sweep on `(Df_A = 3, Df_B = 3)` (`k_shared in {0, 1, 2, 3}`):**
     - `0x01`: `Df_hat = 5.991 -> 5.010 -> 3.952 -> 3.012` (`S_AB/S_prod = 0.98x -> 2.02x -> 3.97x -> 8.07x`, `z_th(prod) = -0.71 -> +28.57 -> +88.21 -> +198.08`).
     - `0x03`: `Df_hat = 6.161 -> 4.958 -> 3.972 -> 2.993` (`S_AB/S_prod = 0.84x -> 4.28x -> 17.12x -> 63.37x`, `z_th(prod) = -0.56 -> +11.49 -> +55.40 -> +224.96`).
   - **Cryptographic decoupling subtleties (honest scope boundaries):**
     - *Non-prefix round sharing* (sharing round 2 only, or rounds 2 & 3, while round 1 keys differ, even with identical `(L0, R0)`): does NOT break independence (`0x01`: `Df_hat = 6.000, 6.014`, `z = -0.02, +0.30`; `0x03`: `z = -0.67, -1.32`) because round-1 state divergence globally avalanches `SHA-256(key || R1 || ctr)`.
     - *Full key sharing with independent initial states `(L0_A, R0_A) != (L0_B, R0_B)`*: preserves `S_AB = S_A * S_B` (`S_R2 = 0.999912`, `S_slp = 1.00353`, `0/12` 3-SE outliers; note `Df_int = -0.07075` failed purely from the same Attack 1 rare-event noise!). Thus Control 1 breaks C1 only via joint key + state prefix collision, not key reuse alone.
   - **Trial-fraction key-sharing sweep (`f_shared in 0%..100%` across all 12 pairs):**
     - At `f_shared = 0.50` (**50% shared keys**): severe breakdown (`S_R2 = 0.95227`, `S_slp = 1.4290`, `S_int = +0.02573`, `Df_R2 = 0.80602`, `Df_slp = 0.5607`, `Df_int = +0.5712`, `12/12` 3-SE outliers, `C1 = FAIL`).
     - Breakdown already triggers strongly at `f_shared = 0.05` (`10/12` theoretical 3-SE outliers, `Df_slp = 0.8596`, `Df_int = +0.2962`, `C1 = FAIL`). Note that even the `f_shared = 0.00` uncoupled control row in this sweep failed C1 (`Df_slp = 0.9662`, `Df_int = +0.1034`), providing yet another confirmation of Attack 1!

---

### Section 3: Attack 3 -- Spectral C2 Stress Tests & Boundary Attacks

1. **25 Fresh Seeds for C2 Empirical Covariance (`N_samples = 4000`, `D = 32`):**
   - Pass rates: `R2 >= 0.99` = **25/25 (100.0%)**, `max_rel_err <= 0.02` = **25/25 (100.0%)**, **OVERALL C2 = 25/25 (100.0%)**.
   - `R2`: `min = 0.99999665`, `mean = 0.99999873`; `OLS slope = 0.997157 +/- 0.000354`.
   - `max_rel_err`: `mean = 0.002566 +/- 0.000320`, range `[0.002063, 0.003260]` (more than 6x below `0.02`).
   - **Systematic Wishart finite-sample downward bias:** Across all **250/250 (100.0%)** pair evaluations, `PR_ab_emp < PR_a_emp + PR_b_emp`. On `(8, 12)`, empirical `mean(PR_ab - (PR_a + PR_b)) = -0.04938 +/- 0.00769`, matching the exact Wishart cross-term formula `-2 * d_A * d_B / N = -0.04800`.
   - Finite-`N` breakdown sweep confirms C2 breaks cleanly below `N_crit = 480`: `N = 200` (`0/5`, `mean max_rel = 0.04933`), `N = 350` (`0/5`, `0.02898`), `N = 480` (`1/5`, `0.02186`), `N = 600` (`5/5`, `0.01601`), `N = 1000` (`5/5`, `0.00953`), `N = 4000` (`5/5`, `0.00253`).

2. **Unequal Per-Mode Variance Ablation (`v_A = 1.0, v_B = 3.0`, Orthogonal Disjoint Subspaces `U_A^T U_B = 0`):**
   - `PR(H_A + H_B)` drops strictly below `PR(A) + PR(B)` on **10/10 orthogonal disjoint pairs**:
     - Equal-dimension pairs `(2,2), (4,4), (6,6), (8,8)`: exact `20.00%` drop (`PR_AB = 3.2, 6.4, 9.6, 12.8` vs `4, 8, 12, 16`).
     - Overall (`v_A = 1.0, v_B = 3.0`): `exact OLS R2 = 0.987409`, `slope = 0.84242`, `mean_rel_err = 0.1596`, `max_rel_err = 0.2000` (`emp mean = 0.1596`, `max = 0.2026`). Even with ZERO subspace correlation, a 3x per-mode variance difference produces a **15.96% mean violation** (larger than the 15% correlated-control bar!).
   - **Variance-ratio sweep `r = v_B / v_A`:** `max_rel_err` crosses `2%` at `r_crit = 1.335` (`r = 1.25`: `0.01220` pass; `r = 1.35`: `0.02170` FAIL; `r = 1.50`: `0.03846` FAIL; `r = 2.00`: `0.10000` FAIL; `r = 5.00`: `0.30769` FAIL; `r = 10.00`: `0.40099` FAIL).
   - **Exact algebraic scope condition:** For any orthogonal PSD blocks (`H_A H_B = 0`), `PR(A) + PR(B) - PR(A + B) = (tr(H_A) tr(H_B^2) - tr(H_B) tr(H_A^2))^2 / (tr(H_A^2) tr(H_B^2) (tr(H_A^2) + tr(H_B^2))) >= 0`. Additivity holds iff `tr(H_A^2)/tr(H_A) == tr(H_B^2)/tr(H_B)` (verified on anisotropic spectra: matched scale `rel_err = 0.0000e+00`; mismatched scale `rel_err = 0.2112`).
   - **Honest P-003 scope verdict:** `P-003` **explicitly scoped C2** to *"10 orthogonal equal-mode-variance disjoint spectral fragment pairs"*, so unequal-variance collapse does **not** falsify C2's literal preregistered criteria, though it proves PR additivity is fragile outside that narrow equal-scale manifold.

3. **Weak Spectral Overlap Sweep (`rho in {0.0, 0.1, 0.15, 0.3, 0.5, 0.7, 0.85}`):**

| Overlap `rho` | Exact OLS `R2` | Exact Mean Rel Err | Exact Max Rel Err | Emp (`N=4000`) Mean Rel Err | Emp Max Rel Err | Passes C2 (`<= 2%`) | Passes Ctrl (`> 15%`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0.00` | `1.0000000` | `0.000000` | `0.000000` | `0.001402` | `0.002301` | `True` | `False` |
| `0.10` | `0.9999745` | `0.007719` | `0.009901` | `0.009336` | `0.014229` | `True` | `False` |
| `0.15` | `0.9998730` | `0.017190` | `0.022005` | `0.017604` | `0.023728` | `False` | `False` |
| `0.30` | `0.9981483` | `0.065169` | `0.082569` | `0.068265` | `0.090654` | `False` | `False` |
| `0.50` | `0.9883816` | `0.161230` | `0.200000` | `0.163282` | `0.208630` | `False` | `True` |
| `0.70` | `0.9662384` | `0.271891` | `0.328859` | `0.271069` | `0.331998` | `False` | `True` |
| `0.85` | `0.9423040` | `0.353527` | `0.419448` | `0.352820` | `0.420056` | `False` | `True` |

Analytic degradation thresholds: `max_rel_err` crosses C2's `2%` bound at `rho_crit = sqrt(0.02 / 0.98) = 0.1429` (meaning weak correlations up to `rho = 0.14` still pass C2), and `mean_rel_err` crosses the `15%` control violation bound near `rho = 0.483`.

---

## Verbatim Run Output Excerpts (`exit code 0`)

```text
==============================================================================
SECTION 0: BASELINE EXACT REPRODUCTION & HIDDEN SEQUENTIAL FAILURE CHECK
==============================================================================
Parallel seed=20261908: reproduced Df_hat slope=1.00963542, intercept=-0.04829407, K_12=11/51200 (E=12.5), residual_bytes=0
  Max abs diff vs q07_metrics.json: slope_diff=0.00e+00, intercept_diff=0.00e+00
  Margin to P-003 abs(intercept)<=0.05 bound: 0.001706 (only 3.41% of bound!)
  Single-byte perturbation (K_12: 11 -> 10 out of 51,200): Df_hat_12=6.1610, OLS slope=1.016511, intercept=-0.070065 -> FAILS abs(intercept)<=0.05!
Sequential seed=20261909 (ALREADY IN q07_metrics.json!): Df_hat_seq slope=1.02790472 (limit [0.98, 1.02]), intercept=-0.09753073 (limit [-0.05, +0.05]), K_12=8/51200 (z=-1.27)
  Max abs diff vs q07_metrics.json: slope_diff=0.00e+00, intercept_diff=0.00e+00
  Sequential C1 gate status: PASSED=False (df_slope_ok=False, df_int_ok=False)

1B. Exact Binomial(51200, sigma^Df) Null Monte Carlo (100,000 draws, exact law true):
  Zero-survival (K=0 -> NaN) draws: 0/100000
  Pair 12 Df_hat: mean=6.03141 (exact Jensen bias=+0.03141), sd=0.21807
  OLS Df_hat slope: mean=1.00359 (bias=+0.00359), sd=0.02314, pass [0.98, 1.02]=63.65%
  OLS Df_hat intercept: mean=-0.01063, sd=0.07326, pass abs<=0.05=52.84%
  OLS Df_hat R2>=0.99=97.52%, ALL 3 Df_hat OLS bounds jointly=52.54%
  Null failure rate of P-003 Df_hat OLS gate EVEN WHEN LAW IS 100% EXACT: 47.46%

  Exact C1 sub-criterion pass rates across 25 fresh parallel seeds:
    surv_r2_ok (R2 >= 0.99)         : 25/25 (100.0%)
    surv_slope_ok ([0.98, 1.02])    : 25/25 (100.0%)
    surv_int_ok (|int| <= 0.01)     : 25/25 (100.0%)
    out_th_prod <= 1                : 25/25 (100.0%)
    out_emp_prod <= 1               : 25/25 (100.0%)
    out_th_theory <= 1              : 25/25 (100.0%)
    out_emp_theory <= 1             : 25/25 (100.0%)
    outliers_ok (all 4 <= 1)        : 25/25 (100.0%)
    df_r2_ok (R2 >= 0.99)           : 25/25 (100.0%)
    df_slope_ok ([0.98, 1.02])      : 16/25 ( 64.0%)
    df_int_ok (|int| <= 0.05)       : 13/25 ( 52.0%)
    OVERALL C1 PASS (all bounds)    : 13/25 ( 52.0%)

1E. Finite-Sample Noise vs Law Failure Diagnostics (Same 25 Parallel Seeds):
  Unweighted OLS (P-003 spec) : slope=0.99788+/-0.01931 (16/25), int=+0.00433+/-0.05797 (13/25), both=13/25 ( 52.0%)
  Empirical Inverse-Var WLS   : slope=0.99728+/-0.00580 (25/25), int=+0.00525+/-0.01471 (25/25), both=25/25 (100.0%)
  Theoretical Inverse-Var WLS : slope=0.99799+/-0.00592 (25/25), int=+0.00379+/-0.01490 (25/25), both=25/25 (100.0%)
  Exact Binomial MLE          : slope=0.99763+/-0.00587 (25/25), int=+0.00454+/-0.01480 (25/25), both=25/25 (100.0%)

==============================================================================
FINAL ADVERSARIAL AUDIT SUMMARY
==============================================================================
C1 25-seed parallel pass rate (pinned B=256, T=200): 13/25 (52.0%), df_int_ok=13/25 (52.0%)
C1 25-seed sequential pass rate (pinned B=256, T=200): 12/25 (48.0%)
Exact Binomial null P(all Df_hat OLS bounds pass at B=256, T=200): 52.54% (P(|int|<=0.05)=52.84%)
Pooled 25-seed Feistel law goodness-of-fit (N=1,280,000/pair): p=0.2116
C1 high-power T=1000 OLS pass rate: 9/10
C1 permutation controls: Mode A=0/500, Mode B=0/500; 1-round shared key C1_PASS=False
C2 25-seed empirical (N=4000) pass rate: 25/25 (worst max_rel_err=0.003260 <= 0.02); unequal variance (v_A=1, v_B=3) max_rel_err=0.2000 (scoped out by P-003)
VERDICT: REFUTATION
```

---

## Remediation Guidance (If Q7 Is Re-Run Under a Corrected Spec)

Because the underlying Feistel law holds cleanly (`p = 0.2116` at `N = 1.28M`, `25/25` under WLS/MLE), fixing Q7 requires amending the statistical protocol rather than abandoning the composition hypothesis:
1. **Increase `T` to `>= 2000` (ideally `T = 3000`, `N = 768,000`, `E[K_12] = 187.5`)** if keeping unweighted OLS on `Df_hat` (raising null pass rate from `52.5%` to `97.8%`-`99.4%`), **OR** replace unweighted OLS on `Df_hat` with **Inverse-Variance WLS or Exact Binomial MLE** (achieving `25/25` = `100%` pass rate even at `T = 200`, eliminating both heteroscedasticity amplification and Jensen's-inequality log bias).
2. Gate the sequential composition check (`ols_df_hat_seq_vs_sum`) symmetrically with the parallel check.
3. Explicitly note C2's algebraic additivity manifold `tr(H_A^2)/tr(H_A) == tr(H_B^2)/tr(H_B)` and Wishart finite-sample bias `-2 d_A d_B / N` (`N >> 480`).
