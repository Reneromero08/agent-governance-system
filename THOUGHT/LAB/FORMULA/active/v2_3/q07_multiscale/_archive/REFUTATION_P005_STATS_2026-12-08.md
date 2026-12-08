# Adversarial Refutation Report #1: Q7 (`q07_multiscale`, P-005)

- **Date:** 2026-12-08
- **Question / Prediction:** Q7 (`q07_multiscale`) under preregistration `P-005` (Living Formula v2.3)
- **Refuter Lens:** Statistical, Seed Sensitivity, Delta-Method WLS & Spectral Variance
- **Independent Refutation Script:** `THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/refute_q07_p005_stats.py`
- **Verdict:** **UNREFUTED**

---

## 1. Executive Summary

Every statistical, seed-sensitivity, heteroscedastic-weighting, permutation,
key-coupling, and spectral-variance attack against Q7 (`P-005`, claims C1 and C2)
**failed to falsify either claim**.

An independent from-scratch implementation (zero imports from
`run_q07_multiscale.py`) reproduced all reported numerical metrics to machine
precision (`max_recomputed_discrepancy = 8.550e-16`, `metrics_sha256` verified)
and subjected C1 and C2 to a full adversarial stress battery:

1. **C1 Seed Sensitivity & Exact Null Robustness (Zero Seed-Lottery Defect):**
   - **15/15 fresh parallel Feistel seeds** and **10/10 fresh sequential Feistel
     seeds** at pinned `B=256, T=1000` (`256,000` slots/pair; `480,000` total
     Feistel evaluations with `0` invertibility residual bytes) passed EVERY
     preregistered `P-005` C1 sub-criterion (and 25/25 also passed the stricter
     exact-variance `z_prod_exact` 3-SE check).
   - Across **100,000 exact Multinomial/Binomial(`256,000`, `sigma^Df`) null
     draws**, full `P-005` C1 passes **99.9530%** (only 47/100,000 failures,
     all solely from random binomial `> 1/12` 3-SE outlier coincidences). Every
     individual regression criterion (`ols_surv`, `wls_emp`, `wls_th`, and
     exact `binomial_mle`) passed **100.0000%** (100,000/100,000).
   - Across **10,000 trial-level exact `Binomial(256, p) x 1000`-trial null
     draws**, `out_emp <= 1` passed **99.960%** (4/10,000 failures).
   - By direct contrast, naive **unweighted OLS on `Df_hat`** failed on **4/25
     fresh Feistel seeds** (`13/15` parallel, `8/10` sequential) and passed only
     **89.2300%** (`10,770` failures) on the 100,000 exact null draws, proving
     that `P-005`'s switch to delta-method WLS at `B=256, T=1000` cleanly
     eliminated heteroscedasticity-driven seed lottery.
   - Mask-split WLS checks passed **25/25** on `0x01` alone (`100.0000%` on
     100k null) and **25/25** on `0x03` alone (`99.6430%` on 100k null).
   - Pooling all 25 fresh Feistel seeds (**6,400,000 byte slots per pair**,
     76.8M total slots) yielded `max|z_th| = 2.3531`,
     `max|z_prod_exact| = 1.8738`, `chi2_id_th = 275.81 / 300`, and
     `mle_deviance = 237.58 / 250`, ruling out even sub-`1e-3` systematic bias
     or intra-trial slot correlation (`mean(SE_emp/SE_th) = 0.9957`).

2. **Empirical-Variance WLS Weight-Residual Bias Quantification:**
   - Because `w_delta_emp = N * (log(sigma))^2 * S_AB / (1 - S_AB)` correlates
     positively with upward `S_AB` fluctuations (which push `Df_hat` downward),
     empirical-variance WLS does possess a real, analytically derivable
     second-order bias of `-7.5e-5` on slope (analytical prediction `-6.9e-5`,
     SE `9e-6` over 100k draws) and `+1.57e-4` on intercept (predicted `+1.31e-4`,
     SE `2.6e-5`), opposite in sign to theoretical-variance WLS's Jensen bias
     (`+5.6e-5` slope, `-1.09e-4` intercept), while exact Binomial MLE sits
     unbiased between them (`-9e-6` slope, `+2.5e-5` intercept).
   - The same paired shift appeared identically across the 25 real Feistel
     seeds (`WLS_emp - WLS_th`: `d_slope = -0.000128`, `d_int = +0.000264`, vs
     null `-0.000131` and `+0.000266`).
   - However, this `O(1/N)` bias is **~260x smaller than the slope tolerance
     (`+/- 0.02`)**, **~318x smaller than the intercept tolerance (`+/- 0.05`)**,
     and **~39x smaller than single-seed sampling SD (`0.00290` / `0.00832`)**.
     It is practically negligible and causes zero pass-rate degradation.

3. **Permutation & Partial Key-Coupling Controls:**
   - **500 unrestricted non-identity 12-pair shuffles:** `0/500` (0.0%) passed
     C1 (`0/500` OLS, `0/500` WLS_emp).
   - **500 within-mask `Df_sum`-breaking shuffles** (hardest shuffle class
     preserving mask identity): `0/500` (0.0%) passed C1 (`0/500` OLS, `0/500`
     WLS_emp).
   - **Exact `(1,3) <-> (2,2)` partition-swap invariance** (preserving
     `Df_sum = 4`): passed C1 (`True`), confirming invariance to equal-sum
     factorization.
   - **Shared-key and partial key-coupling controls:** 3 fresh full shared-key
     seeds (`930001..930003`) plus 4 partial-coupling regimes
     (`round0_only_shared`, `trial_mix_50pct`, `trial_mix_10pct`,
     `half_slots_shared`) ALL failed BOTH OLS survival (`12/12` 3-SE outliers
     even at 10% trial contamination) AND delta-method WLS `Df_hat` cleanly.
     Notably, `round0_only_shared` shifted WLS intercept to `-1.002054` (exact
     `-1.0` round collapse, 20x outside `+/- 0.05`).

4. **Spectral C2 Stress Tests & Scope Boundaries:**
   - **25/25 fresh seeds at `N_samples = 4000`** (fresh QR orthonormal basis
     and fresh Gaussian samples per seed) passed both exact analytical (`25/25`)
     and finite-sample empirical C2 (`25/25`, `min(OLS_R2) = 0.99999616`,
     `max_rel_err` range `[0.001961, 0.003557]`, 5.6x below the `0.02` cap),
     while the `rho = 0.85` overlap control exceeded 15% mean relative error on
     **25/25** seeds.
   - Every single empirical pair evaluation (`250/250`) exhibited the exact
     Wishart finite-sample downward cross-covariance bias
     `PR_AB_emp - (PR_A_emp + PR_B_emp) ~ -2 * d_A * d_B / (N - 1)` (observed /
     theory ratio mean `1.0309`). Sweeping `N_samples` confirmed breakdown
     (`max_rel_err > 0.02`) occurs only for `N_samples <= 500`, placing pinned
     `N = 4000` safely ~8x above the finite-sample breakdown boundary.
   - Scope boundaries (explicitly required by C2's statement, hence non-falsifying
     when violated outside scope):
     * **Equal-mode-variance boundary:** Breaking `v_B / v_A = 1.0` exceeds 2%
       max relative error starting at `v_B / v_A = 1.35` (`0.0217` exact,
       `0.0243` empirical), reaching `10.0%` at `2x` and `40.1%` at `10x`.
       Algebraically, for general orthogonal PSD spectra, exact PR additivity
       holds iff the trace-weighted effective per-mode variances match:
       `tr(H_A^2) / tr(H_A) == tr(H_B^2) / tr(H_B)` (`matched_v_eff` rel err
       `4.239e-16` vs `mismatched_v_eff` rel err `0.125000`).
     * **Non-orthogonal overlap `rho` sweep:** Matched closed-form
       `2 * m * rho^2 / (d_A + d_B + 2 * m * rho^2)` to `<= 5.83e-16` across
       `rho in [0, 1]`, breaking 2% max error at `rho = 0.15` and exceeding 15%
       mean error at `rho >= 0.48` (`35.35%` at pinned `rho = 0.85`).
     * **Orthogonal-subspace latent sample correlation (`rho = 0, c = 0.85`):**
       Broke additivity by `35.28%` mean relative error (`> 15%`), confirming
       both geometric overlap and statistical cross-fragment correlation break
       PR additivity identically.

---

## 2. Non-Falsifying Audit Observations (Logged for Completeness)

None of these break C1 or C2, but each is worth documenting transparently:

1. **Omitted `c1_seq_outliers_3se` test in `evidence_q07.json`:**
   `results/evidence_q07.json` includes `c1_par_outliers_3se` in its 25
   `NumericalTestSpec` checks, and `run_q07_multiscale.py` enforces
   `out_th <= 1`, `out_emp <= 1`, `out_prod_th <= 1`, `out_prod_emp <= 1` on
   `c1_sequential` inside `c1_pass`, where seed `20260702` recorded `1/12`
   3-SE outliers (`0x03 (2,3)`, `z_th = -3.1005`, `z_emp = -3.4408`). However,
   no separate `c1_seq_outliers_3se` `NumericalTestSpec` entry was emitted to
   `evidence_q07.json`. Since `1/12 <= 1/12` passes and 10/10 fresh sequential
   seeds pass, this is a minor reporting omission, not a refutation.
2. **Sparse-count lower-tail asymmetry in `z_emp`:**
   On the sparsest pair `0x03 (3,3)` (`E[k_AB] = 62.5`), downward fluctuations
   in `k_AB` simultaneously shrink the trial-level sample SD `SE_emp`, making
   `P(z_emp < -3) = 0.530%` vs `P(z_emp > +3) = 0.030%` (10,000-draw trial-level
   null). Even with this asymmetry, `out_emp <= 1` across all 12 pairs holds
   `99.960%` of the time.
3. **Shared-key negative control requires shared inputs:**
   Our ablation `shared_keys_distinct_inputs` (identical round keys on
   `min(Df_A, Df_B)` rounds, independent initial states `(L_A, R_A) != (L_B, R_B)`)
   passed C1 (`OLS R2 = 0.999990`, `WLS_emp slope = 1.003242`, `0/12` outliers)
   because `SHA256(K_r || R_r || ctr)` yields computationally independent
   streams on distinct inputs. Both the `P-005` brief and `run_q07_multiscale.py`
   correctly specify shared inputs AND shared keys for Control 1.

---

## 3. Verbatim Command, Exit Code, and Output

### Command
```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/refute_q07_p005_stats.py
```

### Exit Code
`0`

### Verbatim Output
```text
=== ADVERSARIAL REFUTER #1: Q7 (q07_multiscale, P-005) ===
Lens: Statistical, Seed Sensitivity, Delta-Method WLS & Spectral Variance

--- Attack 0: Independent Numerical Audit of q07_metrics.json & evidence_q07.json ---
metrics_sha256_match=True
max_recomputed_discrepancy=8.550e-16
NOTE: Audit observation (non-falsifying): evidence_q07.json omits an explicit c1_seq_outliers_3se NumericalTestSpec (c1_sequential seed 20260702 had 1/12 3-SE outliers on 0x03 (2,3) with z_th=-3.1005, z_emp=-3.4408, which still satisfies <= 1/12 and is enforced in c1_pass).

--- Attack 1A: 15 Independent Fresh Parallel Feistel Seeds (B=256, T=1000) ---
Seed     OLS_R2      OLS_slp   OLS_int    Out(th/em/pt/pe/ex) WLS_e_R2    WLS_e_slp WLS_e_int  WLS_t_slp MLE_slp   UOLS_slp  chi2_e  Pass
910001  0.99998514  0.999434  +0.000040  0/0/0/0/0           0.99992758  0.999869  +0.000427  0.999987  0.999929  0.995848    8.62  True
910002  0.99999351  1.001230  +0.000067  0/0/0/0/0           0.99991293  1.000703  -0.002575  1.000878  1.000790  0.996784   10.48  True
910003  0.99997895  1.001475  -0.000090  0/0/0/0/1           0.99989816  1.001531  -0.003193  1.001658  1.001594  1.002523   12.45  True
910004  0.99999297  1.000706  -0.000093  0/0/0/0/0           0.99997079  0.997468  +0.009230  0.997513  0.997488  0.993776    4.95  True
910005  0.99999346  1.001852  -0.000012  0/0/0/0/0           0.99994199  1.001606  -0.006529  1.001673  1.001642  0.995547    7.85  True
910006  0.99999303  1.000160  -0.000060  0/0/0/0/0           0.99993258  1.001476  -0.004700  1.001606  1.001544  0.992830    8.37  True
910007  0.99999633  1.000842  -0.000010  0/0/0/0/0           0.99997250  0.999587  +0.000450  0.999646  0.999617  0.998295    3.35  True
910008  0.99998670  0.999195  +0.000020  0/0/0/0/0           0.99993522  1.001993  -0.004845  1.002104  1.002045  1.009230    8.18  True
910009  0.99998805  1.000563  -0.000111  0/0/0/0/0           0.99988814  1.003556  -0.007760  1.003657  1.003605  1.006152   15.20  True
910010  0.99997256  1.000014  -0.000064  0/0/0/0/0           0.99991960  1.000801  -0.002024  1.001001  1.000898  1.020377    9.59  True
910011  0.99998482  1.000996  -0.000190  1/1/0/0/0           0.99990162  1.003774  -0.006970  1.004031  1.003899  1.010712   14.62  True
910012  0.99999712  0.998124  -0.000003  0/0/0/0/0           0.99994257  1.001805  -0.003431  1.001895  1.001853  0.999272    7.49  True
910013  0.99999012  0.998329  +0.000002  0/0/0/0/0           0.99992340  1.002746  -0.005786  1.002843  1.002792  1.000338   10.31  True
910014  0.99998515  1.002822  -0.000106  0/1/0/0/0           0.99984949  1.002678  -0.009194  1.002847  1.002752  1.016786   19.15  True
910015  0.99999416  1.001618  -0.000040  0/0/0/0/0           0.99993376  1.000965  -0.003303  1.001020  1.000990  1.009392    8.02  True
Parallel summary: P005_pass=15/15, strict_exact_pass=15/15, unweighted_OLS_pass=13/15, total_residual_bytes=0

--- Attack 1B: 10 Independent Fresh Sequential Feistel Seeds (B=256, T=1000) ---
Seed     OLS_R2      OLS_slp   OLS_int    Out(th/em/pt/pe/ex) WLS_e_R2    WLS_e_slp WLS_e_int  WLS_t_slp MLE_slp   UOLS_slp  chi2_e  Pass
920001  0.99999576  1.000225  -0.000042  0/0/0/0/0           0.99995467  1.000826  -0.003508  1.000890  1.000859  1.001431    5.68  True
920002  0.99997324  1.003086  -0.000097  0/0/0/0/0           0.99991429  1.002728  -0.011000  1.002883  1.002808  1.014658   12.85  True
920003  0.99999577  0.999703  -0.000011  0/0/0/0/0           0.99992519  0.994435  +0.014908  0.994625  0.994538  1.003672   12.50  True
920004  0.99997687  1.000996  +0.000009  0/0/0/0/0           0.99995707  0.995920  +0.008902  0.995974  0.995951  0.998864    7.62  True
920005  0.99997662  0.998597  +0.000104  0/0/0/0/0           0.99990443  0.997639  +0.005179  0.997753  0.997701  0.999286   12.15  True
920006  0.99998433  1.000019  -0.000029  0/0/0/0/0           0.99991966  0.998249  +0.005705  0.998341  0.998295  0.999283   10.00  True
920007  0.99999090  1.000147  -0.000041  0/0/0/0/0           0.99989991  1.002107  -0.008868  1.002217  1.002165  1.006938   13.83  True
920008  0.99998381  1.001190  -0.000175  0/0/0/0/0           0.99992554  1.003902  -0.006936  1.004022  1.003955  1.017495   12.21  True
920009  0.99997477  1.001491  -0.000218  0/0/0/0/1           0.99991124  1.002913  -0.007025  1.002901  1.002900  1.007148   11.62  True
920010  0.99999417  0.996201  +0.000104  0/1/0/1/0           0.99985442  0.994003  +0.016710  0.994508  0.994247  1.025071   21.45  True
Sequential summary: P005_pass=10/10, strict_exact_pass=10/10, unweighted_OLS_pass=8/10, total_residual_bytes=0

--- Attack 1C: 25-Seed Estimator Bias, Dispersion & 6.4M-Slot Pooled Audit ---
WLS_emp   slope: mean=1.000531, sd=0.002784; int: mean=-0.001445, sd=0.007476
WLS_th    slope: mean=1.000659, sd=0.002753; int: mean=-0.001709, sd=0.007388
Binom_MLE slope: mean=1.000594, sd=0.002767; int: mean=-0.001574, sd=0.007428
Unwt_OLS  slope: mean=1.004868, sd=0.008767; int: mean=-0.014851, sd=0.028437
Paired diff (WLS_emp - WLS_th): d_slope=-0.000128 (sd=0.000097), d_int=+0.000264 (sd=0.000237)
Paired diff (WLS_emp - MLE)   : d_slope=-0.000063 (sd=0.000048), d_int=+0.000129 (sd=0.000117)
Dispersion (300 pair-seeds): mean(SE_emp/SE_th)=0.995652, sd=0.031398
Standardized z (300 pair-seeds): z_th mean=-0.0677 sd=0.9456; z_prod_exact mean=-0.1307 sd=0.9516
Goodness-of-fit sum (25 seeds): chi2_id_emp=268.54/300, chi2_id_th=275.81/300, mle_deviance=237.58/250
Pooled 6.4M slots/pair: max|z_th|=2.3531, max|z_prod_exact|=1.8738
Mask-split WLS_emp pass (25 seeds): mask_0x01_only=25/25, mask_0x03_only=25/25

--- Attack 1D: 100,000 Exact Binomial(256000, sigma^Df) Null Draws ---
max_mle_grad_across_100k=3.275e-10
Pass rates (100,000 exact draws): c1_full_p005=99.9530% (47 fails), c1_strict_exact=99.9100%
Sub-criteria pass rates: ols_surv=100.0000%, out_th_pt_le1=99.9530%, out_incl_exact_le1=99.9100%, wls_emp=100.0000%, wls_th=100.0000%, mle=100.0000%
Comparison vs naive unweighted OLS on Df_hat: uols_df_pass=89.2300% (10770 fails)!
Mask-split WLS_emp pass (100k draws): 0x01_only=100.0000%, 0x03_only=99.6430%
Null estimator means (100k draws): WLS_emp(slp=0.999925, int=+0.000157), WLS_th(slp=1.000056, int=-0.000109), MLE(slp=0.999991, int=+0.000025), UOLS(slp=1.000605, int=-0.001787)
Null estimator SDs   (100k draws): WLS_emp(slp=0.002901, int=0.008319), WLS_th(slp=0.002902, int=0.008320), MLE(slp=0.002901, int=0.008319), UOLS(slp=0.009821, int=0.031090)
Weight-residual bias check (WLS_emp - 1 / 0): emp_slope_bias=-0.000075 (pred -0.000069, SE=0.000009), emp_int_bias=+0.000157 (pred +0.000131, SE=0.000026)
Jensen bias check          (WLS_th  - 1 / 0): th_slope_bias=+0.000056 (pred +0.000069), th_int_bias=-0.000109 (pred -0.000135)
Trial-level SE_emp null (10,000 draws x 1000 trials): out_th<=1=99.980%, out_emp<=1=99.960% (4 fails), both<=1=99.960%; 0x03(3,3) P(|z_emp|>3)=0.560% (neg=0.530%, pos=0.030% vs P(|z_th|>3)=0.190%)

--- Attack 2A: Pair-Label Shuffle Controls (500 Shuffles) ---
Unrestricted 12-pair shuffles (500): c1_pass=0/500, ols_pass=0/500, wls_emp_pass=0/500
Within-mask Df_sum-breaking shuffles (500): c1_pass=0/500, ols_pass=0/500, wls_emp_pass=0/500
Exact (1,3)<->(2,2) partition-swap invariance (preserves Df_sum=4): c1_pass=True

--- Attack 2B: Shared-Key & Partial Key-Coupling Controls ---
Control                      Seed    OLS_R2    OLS_slp   OLS_int   Out_th WLS_e_R2  WLS_e_slp WLS_e_int  OLS_pass WLS_pass C1_pass Rev_res
shared_key_full              930001  0.892523  1.862341  +0.051425  12/12  0.877810  0.583405  -0.092978  False    False    False   0
shared_key_full              930002  0.892721  1.858523  +0.051578  12/12  0.875297  0.583525  -0.092542  False    False    False   0
shared_key_full              930003  0.892826  1.859067  +0.051489  12/12  0.877087  0.584678  -0.096005  False    False    False   0
round0_only_shared           930101  0.941446  1.987330  +0.015179  12/12  0.999965  1.001103  -1.002054  False    False    False   0
trial_mix_50pct              930102  0.952590  1.427216  +0.025929  12/12  0.919312  0.678754  +0.080511  False    False    False   0
trial_mix_10pct              930103  0.996488  1.087810  +0.005182  12/12  0.982210  0.886171  +0.094693  False    False    False   0
half_slots_shared            930104  0.952190  1.426836  +0.025669  12/12  0.918232  0.679199  +0.084999  False    False    False   0
shared_keys_distinct_inputs  930105  0.999990  0.998349  -0.000075   0/12  0.999938  1.003242  -0.006096  True     True     True    0

--- Attack 3A: Spectral C2 Stress Tests (25 Fresh Seeds at N_samples=4000) ---
Exact analytical pass: 25/25; Empirical N=4000 pass: 25/25; Correlated rho=0.85 (>15%) pass: 25/25
Empirical N=4000 across 25 seeds: min(OLS_R2)=0.99999616, max_rel_err range=[0.001961, 0.003557] (bound <= 0.02), mean(slope)=0.997100
Wishart finite-sample downward bias: PR_AB_emp < PR_A_emp+PR_B_emp in 250/250 pair-evals, mean(observed / (-2*d_A*d_B/(N-1)))=1.0309

--- Attack 3B: Spectral C2 Finite-Sample N_samples Breakdown Sweep ---
N_samples  OLS_R2      max_rel_err  mean_rel_err  theory_bias(8,12)  pass_C2
      100  0.99903709  0.080922     0.049059      0.096970           False
      200  0.99952042  0.045819     0.026624      0.048241           False
      400  0.99972385  0.028642     0.012918      0.024060           False
      500  0.99967322  0.029004     0.011609      0.019238           False
     1000  0.99997873  0.011134     0.005654      0.009610           True
     2000  0.99999269  0.005264     0.003139      0.004802           True
     4000  0.99999899  0.002471     0.001330      0.002401           True
     8000  0.99999963  0.001352     0.000738      0.001200           True

--- Attack 3C: Spectral C2 Unequal-Variance Scope Boundary (v_B / v_A) ---
v_B/v_A  exact_R2    exact_max_rel  exact_mean_rel  emp_max_rel  pass_2pct
   1.00  1.00000000  0.000000       0.000000        0.002351     True
   1.05  0.99999997  0.000595       0.000534        0.002646     True
   1.10  0.99999949  0.002262       0.002014        0.006052     True
   1.20  0.99999218  0.008197       0.007185        0.010786     True
   1.30  0.99996281  0.016729       0.014472        0.019172     True
   1.35  0.99993368  0.021701       0.018664        0.024281     False
   1.40  0.99989149  0.027027       0.023119        0.029727     False
   1.50  0.99975829  0.038462       0.032583        0.044498     False
   2.00  0.99772996  0.100000       0.082014        0.104831     False
   3.00  0.98740899  0.200000       0.159610        0.200172     False
   5.00  0.96146363  0.307692       0.241742        0.310251     False
  10.00  0.92145868  0.400990       0.312849        0.403426     False
Non-flat spectrum effective-variance theorem: matched_v_eff rel_err=4.239e-16, mismatched_v_eff rel_err=0.125000

--- Attack 3D: Spectral Overlap rho Sweep & Orthogonal Latent Correlation ---
rho   exact_max_rel  exact_mean_rel  emp_mean_rel  formula_err  >2pct  >15pct_mean
0.00  0.000000       0.000000        0.001335      5.329e-16    False  False
0.05  0.002494       0.001942        0.003126      3.300e-16    False  False
0.10  0.009901       0.007719        0.008454      4.666e-16    False  False
0.14  0.019223       0.015010        0.016253      5.412e-16    False  False
0.15  0.022005       0.017190        0.019275      4.510e-16    True   False
0.20  0.038462       0.030128        0.031195      5.829e-16    True   False
0.30  0.082569       0.065169        0.066554      4.163e-16    True   False
0.40  0.137931       0.109934        0.111251      3.747e-16    True   False
0.48  0.187256       0.150598        0.153122      3.053e-16    True   True
0.50  0.200000       0.161230        0.161865      2.776e-16    True   True
0.60  0.264706       0.216054        0.216106      2.776e-16    True   True
0.70  0.328859       0.271891        0.271478      5.829e-16    True   True
0.85  0.419448       0.353527        0.353130      3.331e-16    True   True
0.95  0.474376       0.404792        0.405481      2.776e-16    True   True
1.00  0.500000       0.429206        0.429235      2.776e-16    True   True
Orthogonal subspaces (rho=0) with latent Gaussian corr c=0.85: mean_rel_err=0.352797 (>15%: True)

Elapsed_seconds=14.11
FINAL_VERDICT=UNREFUTED
```

---

## 4. Final Verdict

**UNREFUTED**
