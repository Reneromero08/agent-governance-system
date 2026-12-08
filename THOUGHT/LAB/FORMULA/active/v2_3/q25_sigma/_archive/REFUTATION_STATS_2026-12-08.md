# Adversarial Refutation Audit #1: Q25 (`q25_sigma`)

- **Date:** 2026-12-08
- **Role:** Adversarial Refuter #1 (Statistical, Seed, Hash-Primitive & Mundane-Artifact Lens)
- **Target Claim:** Q25 (`q25_sigma`, Living Formula v2.3) -- C1 (`R2 >= 0.99`, `slope in [0.98, 1.02]`, `|intercept| <= 0.01`) and C2 (`<= 1/10` masks deviating from `2^(-h)` by `> 3 SE`, 200 trials/mask)
- **Independent Refutation Script:** `THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/scripts/refute_q25_stats.py`
- **Allowed Inputs Audited:** `refuter_prompt.md`, `_packets/brief_2026-12-08.md`, `scripts/run_q25_sigma.py`, `results/q25_metrics.json`, `results/evidence_q25.json` (`VERDICT.md` and `v2_2` were NOT read; no original files were edited; no `git` commands were run)
- **Final Verdict:** **UNREFUTED**

---

## Executive Summary

Every attack in the statistical, seed-sensitivity, mask-selection, block-size, heteroscedasticity, hash-primitive, permutation, ablation, and intra-block dispersion battery failed to break C1 or C2 under the pinned Q25 protocol (`B = 256`, `T = 200`, `sigma = 2^(-h)`):

- **Exact Independent Replication (Attack 0):** Independent pure-stdlib re-implementation matched `results/q25_metrics.json` (`seed = 20261208`) to `0.000e+00` across `p_hat`, `z_th`, and OLS metrics.
- **Seed Sensitivity (Attack 1):** Across 25 independent SHA-256-derived fresh seeds (`50,000` trials, `12.8M` bytes), **25/25** passed C1, **25/25** passed C2 (`z_th` and `z_emp`), with `0` reversibility failures. Across all 250 `(seed, mask)` evaluations, `|z_th| > 3` occurred `1/250` times (exact null expectation `0.675`, upper-tail binomial `p = 0.4913`), `|z_emp| > 3` occurred `2/250` times, and pooled `chi2(df=250) = 286.58` (`p = 0.0557`).
- **Mask-Selection & Layout Gaming (Attack 2):** **10/10** random alternative 10-mask sets (`h = 1..8`, including 7 sets with `7/7` strictly non-contiguous masks on `h = 2..7`), **5/5** runs of a maximally sparse non-contiguous mask set, and **5/5** weight-shifted low-leverage mask sets passed both C1 and C2 (`0/200` outliers `> 3 SE`).
- **Block-Size Sensitivity & Heteroscedasticity (Attack 3):** C1 and C2 passed **25/25** at both `B = 256` and `B = 64`. At `B = 1` (`N = 200` Bernoulli trials/mask), C1 failed `21/25` seeds solely due to exact binomial sampling variance (`th_SD(slope) = 0.05156`, `2.58x` wider than C1's `+/- 0.02` tolerance), while exact two-sided binomial tests (`0/250` at `p < 0.0027`, `9/250` at `p < 0.05`) and `C2(z_th)` (`25/25`) confirmed `sigma = 2^(-h)` still holds at `B = 1`. On pinned `B = 256`, despite a `64.25x` linear variance ratio (`h = 1` vs `h = 8`), WLS (`1/SE_th^2`, `1/SE_emp^2`), log2-linear OLS, delta-variance log2-linear WLS, and exact binomial MLE (`beta_hat = 1.000517 +/- 0.002155`, `p = 0.8103`, `deviance = 8.4677`, `p = 0.5833`) all confirmed `sigma = 2^(-h)` across all 8 Hamming weights.
- **Hash-Primitive Ablations, Negative Controls & Intra-Block Dispersion (Attack 4):** Replacing SHA-256 with BLAKE2b-256, BLAKE2b-512, SHA-512, or SHA3-256 passed C1 and C2 cleanly (`0/10` outliers, `0` rev failures). Destructive controls broke C1/C2 as required: `0/1000` random sigma-altering label permutations passed C1 or C2; reversed permutation failed (`R2 = 0.364`, `slope = -0.602`, `8/10` outliers); fixed `(key, L, R)` failed C1 (`slope = 0.9704`) and C2 (`8/10` th, `9/10` emp); counter-stuck-at-0 failed `C2(z_th)` (`8/10` seeds), inflating `SE_emp/SE_th` to `2.8279` (exact `sqrt(8) = 2.8284`) and lag-32 autocorrelation to `+1.0000`; weak non-PRF (`F = R` on ASCII) preserved 100% reversibility yet failed C1 (`R2 = 0.850`, `slope = 1.542`) and C2 (`9/10` outliers). Genuine SHA-256 CTR showed zero hidden intra-block correlation (`mean(VR) = 0.98976 +/- 0.00666`, `p = 0.1241` across 250 runs / `12.8M` bytes; primary 40 lag-1/4/32/64 autocorrelations `sum(z^2) = 52.53`, `df = 40`, `p = 0.0885`).

Four non-refuting diagnostic caveats were discovered and are documented in Section 4 below. None invalidate C1 or C2 under the pinned measurement specification.

---

## 1. Reproducible Execution Record

### Command Executed
```bash
PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMULA/active/v2_3/q25_sigma/scripts/refute_q25_stats.py
```

### Exit Code
`0` (runtime `10.68s` on Python 3.14.4, pure standard library)

### Verbatim Output
```text
==============================================================================
Q25 (q25_sigma) ADVERSARIAL REFUTATION BATTERY #1
Lens: Statistical, Seed, Mask, Block-Size, Hash-Primitive & Mundane Controls
==============================================================================

--- ATTACK 0: Independent Exact Replication of Primary q25_metrics.json ---
Replicated seed=20261208, B=256, T=200
max|p_hat diff| = 0.000e+00, max|z_th diff| = 0.000e+00, max|OLS diff| = 0.000e+00
Primary OLS: R2=0.99998383, slope=0.997425, intercept=+0.000187, C1=True, C2=True
Primary WLS (1/SE_th^2): R2_w=0.99994293, slope=0.997224 +/- 0.002869 (z=-0.968), intercept=+0.000218 +/- 0.000202 (z=+1.082), chi2_id(df=10)=8.4806 (p=0.5820)
Primary WLS (1/SE_emp^2): R2_w=0.99993247, slope=0.997199 +/- 0.002997 (z=-0.935), intercept=+0.000191 +/- 0.000209 (z=+0.916), chi2_id(df=10)=8.7519 (p=0.5558)
Primary Log2 OLS (log2(p_hat) vs -h): R2=0.99958917, slope=0.988946, intercept=-0.033737
Primary Log2 WLS (delta-var): R2_w=0.99988835, slope=0.998254 +/- 0.003771 (z=-0.463), intercept=-0.005153 +/- 0.006835 (z=-0.754)
Primary Binomial MLE (sigma=2^(-beta*h)): beta_hat=1.000517 +/- 0.002155 (z=+0.2400, p=0.8103), deviance(beta=1)=8.4677 (p=0.5833)

--- ATTACK 1: Seed Sensitivity (25 Independent Fresh Seeds, B=256, T=200) ---
C1 pass: 25/25 | C2(th) pass: 25/25 | C2(emp) pass: 25/25 | C2(both) pass: 25/25 | Joint C1&C2 pass: 25/25
Reversibility failures across 50000 trials: 0
OLS R2       : min=0.99981844, mean=0.99995263, max=0.99998799
OLS slope    : min=0.993731, mean=0.999790, sd=0.003218, max=1.005589
OLS intercept: min=-0.000443, mean=+0.000014, sd=0.000283, max=+0.000494
WLS slope    : min=0.992928, mean=0.999881, sd=0.003353, max=1.005756
WLS intercept: min=-0.000312, mean=-0.000001, sd=0.000173, max=+0.000325
Log2 OLS slp : min=0.985503, mean=1.000387, sd=0.007094, max=1.010653
Log2 WLS slp : min=0.994218, mean=1.000016, sd=0.003092, max=1.004973
MLE beta_hat : min=0.995516, mean=1.000044, sd=0.002122, max=1.003468
Pooled 250 z_th: mean=-0.0080, sd=1.0728, max|z_th|=3.6028, max|z_emp|=4.3817
Outliers >3SE across 250 mask runs: theory=1/250 (null expected=0.675, exact upper-tail p=0.4913), empirical=2/250
Pooled chi2(df=250) = 286.58 (two-sided/upper p=0.0557)
Seeds with >=1 mask >3SE or any C1/C2 failure:
  Seed#16 (2520723892745040409): C1=True, C2=True, out_th=1, out_emp=1, masks=[0x03(h=2,p=0.243105,z_th=-3.603,z_emp=-4.382)]
  Seed#24 (9826665828915838628): C1=True, C2=True, out_th=0, out_emp=1, masks=[0x7F(h=7,p=0.006855,z_th=-2.460,z_emp=-3.003)]

--- ATTACK 1B: Multi-round DF-FEISTEL-01 (10 Fresh Seeds + Endpoint XOR-Cancellation) ---
Trajectory survival across 10 seeds x 6 conditions = 60 checks: neg_signs=35/60 (expected 30), mean_z=-0.1479, sd_z=1.0137, >3SE=0/60, chi2(df=60)=61.94 (p=0.4067)
Trajectory non-perturbation (2^(-h*d)) vs Endpoint equality ((L_d,R_d)==swap^d(L0,R0)):
  0x01 (h=1) d=1: traj_p=0.50135 vs 2^(-hd)=0.50000 (z= +0.61) | end_p=0.50135 vs 2^(-hd) (z=  +0.61) vs end_th=0.50000 (z= +0.61)
  0x01 (h=1) d=2: traj_p=0.25016 vs 2^(-hd)=0.25000 (z= +0.08) | end_p=0.25016 vs 2^(-hd) (z=  +0.08) vs end_th=0.25000 (z= +0.08)
  0x01 (h=1) d=3: traj_p=0.12846 vs 2^(-hd)=0.12500 (z= +2.37) | end_p=0.25273 vs 2^(-hd) (z= +87.39) vs end_th=0.25000 (z= +1.43)
  0x01 (h=1) d=4: traj_p=0.06318 vs 2^(-hd)=0.06250 (z= +0.64) | end_p=0.24982 vs 2^(-hd) (z=+175.11) vs end_th=0.25000 (z= -0.09)
  0x03 (h=2) d=1: traj_p=0.25164 vs 2^(-hd)=0.25000 (z= +0.86) | end_p=0.25164 vs 2^(-hd) (z=  +0.86) vs end_th=0.25000 (z= +0.86)
  0x03 (h=2) d=2: traj_p=0.06393 vs 2^(-hd)=0.06250 (z= +1.33) | end_p=0.06393 vs 2^(-hd) (z=  +1.33) vs end_th=0.06250 (z= +1.33)
  0x03 (h=2) d=3: traj_p=0.01648 vs 2^(-hd)=0.01562 (z= +1.57) | end_p=0.06426 vs 2^(-hd) (z= +88.73) vs end_th=0.06250 (z= +1.64)
  0x03 (h=2) d=4: traj_p=0.00371 vs 2^(-hd)=0.00391 (z= -0.71) | end_p=0.06428 vs 2^(-hd) (z=+218.99) vs end_th=0.06250 (z= +1.66)

--- ATTACK 2: Mask-Selection & Layout Gaming (10 Random 10-Mask Sets, h=1..8) ---
  Set#01 (non_contig_h2..7=4/7) [0x80,0x04,0x0A,0x29,0x0F,0xAA,0x3B,0x7E,0x7F,0xFF]: R2=0.999967, slp=1.00186, int=-0.00021, out(th/emp)=0/0, max|z_th|=1.568, chi2=8.98 -> C1=True, C2=True
  Set#02 (non_contig_h2..7=5/7) [0x80,0x04,0x90,0xC8,0x9C,0x5C,0xE5,0xFC,0xFE,0xFF]: R2=0.999978, slp=0.99938, int=-0.00040, out(th/emp)=0/0, max|z_th|=2.008, chi2=8.89 -> C1=True, C2=True
  Set#03 (non_contig_h2..7=6/7) [0x02,0x01,0x90,0x8C,0x36,0x63,0x79,0xBB,0x7F,0xFF]: R2=0.999928, slp=0.99956, int=-0.00085, out(th/emp)=0/0, max|z_th|=2.432, chi2=16.49 -> C1=True, C2=True
  Set#04 (non_contig_h2..7=7/7) [0x01,0x10,0x84,0x98,0xB8,0x71,0xBA,0xAF,0xEF,0xFF]: R2=0.999970, slp=0.99989, int=+0.00005, out(th/emp)=0/0, max|z_th|=1.318, chi2=7.83 -> C1=True, C2=True
  Set#05 (non_contig_h2..7=7/7) [0x08,0x02,0x88,0x16,0xD8,0xB4,0xD3,0x77,0xEF,0xFF]: R2=0.999960, slp=1.00034, int=-0.00009, out(th/emp)=0/0, max|z_th|=1.497, chi2=8.14 -> C1=True, C2=True
  Set#06 (non_contig_h2..7=7/7) [0x40,0x04,0x84,0x64,0x17,0xCA,0xAB,0xAF,0xEF,0xFF]: R2=0.999938, slp=1.00774, int=-0.00082, out(th/emp)=0/0, max|z_th|=2.413, chi2=21.89 -> C1=True, C2=True
  Set#07 (non_contig_h2..7=7/7) [0x10,0x01,0xA0,0x23,0x2E,0x53,0xEA,0xDB,0xDF,0xFF]: R2=0.999943, slp=0.99851, int=-0.00008, out(th/emp)=0/0, max|z_th|=1.661, chi2=11.33 -> C1=True, C2=True
  Set#08 (non_contig_h2..7=7/7) [0x80,0x10,0x44,0xA2,0x66,0x2B,0x4F,0xDB,0xBF,0xFF]: R2=0.999933, slp=1.00069, int=-0.00011, out(th/emp)=0/0, max|z_th|=1.480, chi2=10.48 -> C1=True, C2=True
  Set#09 (non_contig_h2..7=7/7) [0x02,0x08,0x82,0x58,0x8D,0xA3,0xC7,0xBB,0xEF,0xFF]: R2=0.999945, slp=1.00106, int=-0.00014, out(th/emp)=0/0, max|z_th|=1.898, chi2=10.30 -> C1=True, C2=True
  Set#10 (non_contig_h2..7=7/7) [0x01,0x04,0x84,0x32,0x35,0xE1,0x2F,0x5F,0xEF,0xFF]: R2=0.999979, slp=0.99787, int=-0.00005, out(th/emp)=0/0, max|z_th|=1.625, chi2=7.97 -> C1=True, C2=True
Attack 2A summary (10 random layout sets): C1 pass=10/10, C2 pass=10/10

--- ATTACK 2B: Strictly Non-Contiguous Sparse Mask Set (non_contig_h2..7=7/7) x 5 Seeds ---
  Sparse#1: R2=0.9999620, slp=0.998504, int=+0.000241, out(th/emp)=0/0, max|z_th|=1.746, beta_mle=0.99872 -> C1=True, C2=True
  Sparse#2: R2=0.9999614, slp=1.001961, int=-0.000263, out(th/emp)=0/0, max|z_th|=2.409, beta_mle=1.00088 -> C1=True, C2=True
  Sparse#3: R2=0.9999634, slp=0.996303, int=+0.000174, out(th/emp)=0/0, max|z_th|=1.449, beta_mle=1.00105 -> C1=True, C2=True
  Sparse#4: R2=0.9999742, slp=0.999678, int=+0.000152, out(th/emp)=0/0, max|z_th|=2.245, beta_mle=0.99844 -> C1=True, C2=True
  Sparse#5: R2=0.9999659, slp=1.001803, int=-0.000203, out(th/emp)=0/0, max|z_th|=1.803, beta_mle=1.00033 -> C1=True, C2=True
Attack 2B summary (sparse masks): C1 pass=5/5, C2 pass=5/5

--- ATTACK 2C: Weight-Shifted 10-Mask Sets (Single h=1, Reduced OLS Leverage) ---
  WShift#1 (h=[1,2,3,4,5,5,6,6,7,8]): R2=0.9999649, slp=0.992554, int=+0.000589, out(th/emp)=0/0, max|z_th|=2.921 -> C1=True, C2=True
  WShift#2 (h=[1,2,3,4,5,5,6,7,7,8]): R2=0.9999857, slp=1.003902, int=-0.000150, out(th/emp)=0/0, max|z_th|=1.155 -> C1=True, C2=True
  WShift#3 (h=[1,2,3,4,5,5,6,6,7,8]): R2=0.9999631, slp=1.002955, int=-0.000429, out(th/emp)=0/0, max|z_th|=1.350 -> C1=True, C2=True
  WShift#4 (h=[1,2,3,3,4,4,5,6,7,8]): R2=0.9999903, slp=0.999335, int=+0.000165, out(th/emp)=0/0, max|z_th|=0.785 -> C1=True, C2=True
  WShift#5 (h=[1,2,3,4,4,5,6,6,7,8]): R2=0.9999275, slp=0.998695, int=-0.000122, out(th/emp)=0/0, max|z_th|=1.716 -> C1=True, C2=True
Attack 2C summary (weight-shifted): C1 pass=5/5, C2 pass=5/5

--- ATTACK 3A: Block-Size Sensitivity Sweep (B in {1, 4, 16, 64, 256}, T=200, 25 Seeds Each) ---
B    N=T*B  th_SD(slp) emp_SD(slp) C1_pass  C2_th  C2_emp  C2_both  zeroVar_runs  max|slp-1|
1    200    0.05156    0.06219      4/25    25/25  19/25   19/25    14/25         0.13590
4    800    0.02578    0.03253     11/25    25/25  25/25   25/25     2/25         0.06848
16   3200   0.01289    0.01366     22/25    25/25  25/25   25/25     0/25         0.02387
64   12800  0.00645    0.00721     25/25    25/25  25/25   25/25     0/25         0.01389
256  51200  0.00322    0.00297     25/25    25/25  25/25   25/25     0/25         0.00527
B=1 deep diagnosis (25 seeds x 10 masks = 250 Bernoulli-200 tests):
  C1 failure breakdown (out of 25 seeds): R2<0.99=8, slope_out=19, intercept_out=3
  Zero-variance SE_emp collapse (p_hat=0 -> z_emp=-1e12): 20/250 masks
  Exact two-sided binomial test at B=1: p<0.0027 (3-sigma equiv)=0/250 (null expected <=0.675), p<0.05=9/250 (null expected <=12.5)
  B=1 Seed#1 example: R2=0.989252, slope=1.03447, intercept=+0.00127, out_th=0/10, out_emp=0/10

--- ATTACK 3B: Heteroscedasticity Ratio & OLS Tail-Corruption Blindness Stress Test ---
Linear-space variance ratio Var(p_hat|h=1) / Var(p_hat|h=8) = 64.25x (SE ratio = 8.02x)
Log2-space variance ratio Var(log2(p_hat)|h=8) / Var(log2(p_hat)|h=1) = 255.00x (reversed!)
Synthetic corruption (h=6,7,8 zeroed to 0.0, 100% wrong in tail):
  C1 OLS: R2=0.999404, slope=1.00913, intercept=-0.00443 -> C1_PASS=True (OLS IS BLIND!)
  C2 3-SE: outliers_th=3/10, max|z_th|=28.51 -> C2_PASS=False (C2 CATCHES IT!)
  WLS: slope=1.01645, intercept=-0.00606, chi2_id=1422.6 (p=1.30e-299) (WLS CATCHES IT!)

--- ATTACK 4A: Hash-Primitive Universality & Non-Crypto PRNG Control ---
  SHA-256 (pinned baseline)       : R2=0.9999516, slp=1.00029, int=-0.00046, out(th/emp)=0/0, chi2=9.59, mean_VR=1.0504, rev_fail=0 -> C1=True, C2=True
  BLAKE2b-256 (32B digest)        : R2=0.9999296, slp=0.99424, int=-0.00028, out(th/emp)=0/0, chi2=16.13, mean_VR=0.9412, rev_fail=0 -> C1=True, C2=True
  BLAKE2b-512 (64B digest)        : R2=0.9999649, slp=0.99940, int=+0.00020, out(th/emp)=0/0, chi2=13.90, mean_VR=1.0042, rev_fail=0 -> C1=True, C2=True
  SHA-512 (64B digest)            : R2=0.9999589, slp=0.99834, int=+0.00010, out(th/emp)=0/0, chi2=6.22, mean_VR=0.9862, rev_fail=0 -> C1=True, C2=True
  SHA3-256 (32B digest)           : R2=0.9999811, slp=1.00366, int=-0.00010, out(th/emp)=0/0, chi2=9.19, mean_VR=1.0679, rev_fail=0 -> C1=True, C2=True
  MT19937 keyed PRNG (non-crypto) : R2=0.9999796, slp=1.00082, int=-0.00021, out(th/emp)=0/0, chi2=4.87, mean_VR=0.9953, rev_fail=0 -> C1=True, C2=True

--- ATTACK 4B: Destructive Ablations & Permutation Controls (MUST FAIL) ---
  Perm-Reversed (exact reverse): R2=0.364360, slp=-0.60207, int=+0.24948, out_th=8/10 -> C1=False, C2=False
  Perm-Random (1000 sigma-altering shuffles): C1_pass=0/1000, C2_pass=0/1000, Both=0/1000, median_R2=0.0653, max_R2=0.9293
  Ablation Fixed(key+L+R) across 200 trials: R2=0.990573, slp=0.97040, int=-0.00320, out(th/emp)=8/9, max|z_th|=21.91 -> C1=False, C2=False
  Control Fixed(key) + Fresh(L,R): R2=0.9999867, slp=1.00001, int=+0.00000, out(th/emp)=0/0, max|z_th|=1.606 -> C1=True, C2=True
  Control Zero(L=R=0) + Fresh(key): R2=0.9999858, slp=1.00462, int=-0.00017, out(th/emp)=0/0, max|z_th|=1.299 -> C1=True, C2=True
  Ablation Counter-Stuck-0 (10 seeds): C1_pass=10/10, C2_th_pass=2/10, C2_emp_pass=10/10, mean(SE_emp/SE_th)=2.8279 (expected sqrt(8)=2.8284), mean_lag32_r=+1.0000 (detector validated!)
  Ablation Weak-NonPRF (F=R on ASCII): R2=0.849795, slp=+1.54157, int=-0.05181, out(th/emp)=9/9, rev_fail=0 -> C1=False, C2=False

--- ATTACK 4C: Hidden Intra-Block Correlation & Dispersion Audit (SHA-256 CTR) ---
Primary seed (20261208) per-mask dispersion & lag autocorrelation:
Mask  h  SE_emp/SE_th  VR       z_VR(k4)  r(lag1)   r(lag4)   r(lag32)  r(lag64)
0x01  1  1.06769       1.1400     +1.399  +0.00510  +0.00143  +0.01067  +0.00203
0x80  1  1.03404       1.0692     +0.692  -0.00919  +0.00332  -0.00174  -0.00536
0x03  2  1.01490       1.0300     +0.300  -0.00115  -0.00632  +0.00771  -0.00041
0x07  3  1.04598       1.0941     +0.936  -0.00627  +0.00600  -0.00432  -0.00815
0x0F  4  0.98222       0.9648     -0.348  -0.00114  -0.00548  -0.00585  +0.00971
0x55  4  0.98929       0.9787     -0.210  +0.00046  +0.00655  +0.00117  -0.00206
0x1F  5  0.93573       0.8756     -1.210  -0.00253  +0.00545  +0.00045  -0.01065
0x3F  6  0.99633       0.9927     -0.069  +0.00055  +0.00587  -0.00320  +0.00092
0x7F  7  1.02756       1.0559     +0.501  +0.00211  +0.00217  -0.00791  +0.00816
0xFF  8  1.06204       1.1279     +1.046  -0.00437  +0.00472  +0.00597  -0.00428
Primary 40 lag-autocorr checks: worst=0x01 lag=32 r=+0.01067 (z=+2.258), sum(z^2)=52.53 (df=40, p=0.0885)
Pooled 25-seed dispersion (250 mask runs, 50,000 trials, 12.8M bytes):
  mean(VR)=0.98976 +/- 0.00666 (z vs 1.0 = -1.538, p=0.1241)
  min(VR)=0.6711, max(VR)=1.2824, |z_VR|>3=1/250, sum(z_VR^2)=259.04 (df=250, p=0.3338)

==============================================================================
Completed full adversarial statistical battery in 10.68s (exit code 0).
==============================================================================
```

---

## 2. Attack-by-Attack Evaluation

### Attack 0: Independent Exact Replication
- **Test:** Independently implemented SHA-256 CTR, balanced Feistel forward/inverse rounds, OLS, and z-score statistics without importing `run_q25_sigma.py`, and ran `seed = 20261208`, `B = 256`, `T = 200`.
- **Result:** Exact floating-point agreement (`max|p_hat diff| = 0.000e+00`, `max|z_th diff| = 0.000e+00`, `max|OLS diff| = 0.000e+00`) with `results/q25_metrics.json`. Rules out post-hoc tampering or numerical implementation bugs.

### Attack 1: Seed Sensitivity (25 Independent Fresh Seeds) + Multi-Round Check
- **Test:** 25 fresh 64-bit seeds derived via `SHA-256("q25_refute_attack1_seed_XX")` under the exact pinned protocol (`B = 256`, `T = 200`, 10 pinned masks).
- **Result:**
  - `C1`: **25/25 pass** (`R2 in [0.999818, 0.999988]`, `slope in [0.993731, 1.005589]`, `intercept in [-0.000443, +0.000494]`). Observed `SD(slope) = 0.003218` matches the analytical binomial expectation `0.00322` to 3 significant digits.
  - `C2`: **25/25 pass** on both `z_th` and `z_emp`. Across all `250` mask evaluations, only `1/250` exceeded `|z_th| > 3` (`Seed#16`, `0x03`, `z_th = -3.603`, `z_emp = -4.382`) vs null binomial expectation `250 * 0.00270 = 0.675` (exact upper-tail binomial `p = 0.4913`), and `2/250` exceeded `|z_emp| > 3` (`Seed#16` `0x03` and `Seed#24` `0x7F` at `z_emp = -3.003`). Neither seed exceeded C2's `<= 1/10` outlier limit.
  - Pooled `chi2(df=250) = 286.58` (`p = 0.0557`), mean `z_th = -0.0080`, `SD = 1.0728`, `0/50,000` reversibility failures.
  - **Attack 1B (Multi-round Control 3 sign check):** In `results/q25_metrics.json`, all 6 multi-round conditions on `seed = 20261212` had negative `z_theory`. Re-running across 10 independent fresh seeds (`60` conditions) yielded `35/60` negative signs (expected `30`), `mean_z = -0.1479`, `SD = 1.0137`, `0/60` outliers `> 3 SE`, `chi2(df=60) = 61.94` (`p = 0.4067`), ruling out any systematic negative bias.
- **Why attack failed:** The original seed `20261208` was not cherry-picked; C1 and C2 hold across 100% of independent seeds with error distributions matching theoretical binomial sampling.

### Attack 2: Mask-Selection & Bit-Layout Gaming
- **Test:** Because 8/10 pinned masks are contiguous low-bit prefixes (`0x01, 0x03, ..., 0xFF`), tested:
  - **2A:** 10 independent random 10-mask sets covering `h = 1..8` (7 of 10 sets containing `7/7` non-contiguous masks for `h = 2..7`).
  - **2B:** A maximally sparse strictly non-contiguous mask set `(0x04, 0x40, 0x81, 0x92, 0xAA, 0x99, 0xD5, 0xDB, 0xEF, 0xFF)` across 5 fresh seeds.
  - **2C:** 5 weight-shifted 10-mask sets with only ONE `h = 1` mask (extra weight placed at `h = 3..7`, reducing OLS leverage at `x = 0.5`).
- **Result:** **20/20 sweeps passed C1 and 20/20 passed C2** (`0/200` outliers `> 3 SE`; `R2 >= 0.999928`; `slope in [0.992554, 1.00774]`; `|intercept| <= 0.00085`).
- **Why attack failed:** Bit-position invariance and Hamming-weight dependence hold identically on sparse, non-contiguous, and weight-shifted masks.

### Attack 3: Block-Size Sensitivity (`B = 1..256`) & Heteroscedasticity Audit
- **Test 3A (`B in {1, 4, 16, 64, 256}`, `T = 200`, 25 seeds each):**
  - `B = 256` (`N = 51,200`) and `B = 64` (`N = 12,800`): **25/25 pass C1**, **25/25 pass C2**, `0/25` zero-variance collapses.
  - `B = 16` (`N = 3,200`): `22/25` pass C1 (`th_SD(slope) = 0.01289`), `25/25` pass C2.
  - `B = 4` (`N = 800`): `11/25` pass C1 (`th_SD(slope) = 0.02578`), `25/25` pass C2, `2/25` seeds hit zero-variance collapse.
  - `B = 1` (`N = 200` pure single-byte Bernoulli trials/mask): **C1 passes only `4/25` seeds** (`slope` fails `19/25`, `R2` fails `8/25`, `intercept` fails `3/25`), and **`C2(z_emp)` passes only `19/25` seeds** (while `C2(z_th)` passes **`25/25`**).
  - **Root cause at `B = 1`:** Pure statistical underpowering and small-count `SE_emp` collapse, NOT failure of `sigma = 2^(-h)`. Under the exact null `Binomial(200, 2^(-h))`, `th_SD(slope) = 0.05156` (2.58x larger than C1's `0.02` margin), and `P(0 hits at h=8) = (255/256)^200 = 45.7%`, producing `20/250` zero-variance masks (`14/25` seeds) where `run_q25_sigma.py`'s `se_empirical == 0 -> -1e12` fallback creates false `> 3 SE` flags. Under an **exact two-sided binomial test** on all `250` `B = 1` mask runs, **`0/250`** have `p < 0.0027` (3-sigma equivalent) and **`9/250`** have `p < 0.05` (null expected `<= 12.5`), confirming `sigma = 2^(-h)` holds exactly at `B = 1`. Moreover, `_packets/brief_2026-12-08.md` Measurement Spec Section 1 explicitly pinned `B = 256` bytes per trial for the primary verdict statistic.
- **Test 3B (Heteroscedasticity, WLS, Log2-Linear, Binomial MLE):**
  - Linear variance ratio `Var(p_hat | h=1) / Var(p_hat | h=8) = 64.25x` (`SE` ratio `8.02x`); log2 variance ratio reverses to `255.00x` (`h = 8` vs `h = 1`).
  - On primary `seed = 20261208`, every heteroscedasticity-corrected model confirms `sigma = 2^(-h)`:
    - `WLS (1/SE_th^2)`: `slope = 0.997224 +/- 0.002869` (`z = -0.968`), `intercept = +0.000218 +/- 0.000202` (`z = +1.082`), `chi2_id(df=10) = 8.4806` (`p = 0.5820`).
    - `WLS (1/SE_emp^2)`: `slope = 0.997199 +/- 0.002997` (`z = -0.935`), `intercept = +0.000191 +/- 0.000209` (`z = +0.916`), `chi2_id(df=10) = 8.7519` (`p = 0.5558`).
    - `Log2 OLS (log2(p_hat) vs -h)`: `R2 = 0.999589`, `slope = 0.988946`, `intercept = -0.033737`.
    - `Log2 WLS (delta-var)`: `R2_w = 0.999888`, `slope = 0.998254 +/- 0.003771` (`z = -0.463`), `intercept = -0.005153 +/- 0.006835` (`z = -0.754`).
    - `Exact Binomial MLE (p = 2^(-beta*h))`: `beta_hat = 1.000517 +/- 0.002155` (`z = +0.2400`, `p = 0.8103`), `deviance(beta=1) = 8.4677` (`df = 10`, `p = 0.5833`).
  - Across all 25 fresh seeds in Attack 1: `WLS slope = 0.999881 +/- 0.003353`, `Log2 WLS slope = 1.000016 +/- 0.003092`, `MLE beta_hat = 1.000044 +/- 0.002122`.
- **Why attack failed:** Heteroscedasticity is real (64.25x), but does not mask any deviation in the actual data; optimal WLS, log-linear, and exact binomial MLE fits all agree with `sigma = 2^(-h)` at `p > 0.55`.

### Attack 4: Hash-Primitive Ablation, Mundane Controls & Intra-Block Dispersion
- **4A (Hash universality & non-crypto control):**
  - `BLAKE2b-256`, `BLAKE2b-512`, `SHA-512`, and `SHA3-256` all passed C1 and C2 (`R2 >= 0.999930`, `slope in [0.99424, 1.00366]`, `0/10` outliers, `0` rev failures).
  - Non-cryptographic keyed `MT19937` also passed C1 and C2 (`R2 = 0.999980`, `slope = 1.00082`, `0/10` outliers, `0` rev failures), confirming the load-bearing premise is uniform i.i.d. round bits rather than SHA-256 specifically (consistent with the hypothesis statement).
- **4B (Destructive ablations & permutation controls):**
  - **Label permutation:** Reversed labels failed (`R2 = 0.364360`, `slope = -0.60207`, `8/10` outliers). Across `1,000` random sigma-altering shuffles, **`0/1000` passed C1 and `0/1000` passed C2** (`median R2 = 0.0653`, `max R2 = 0.9293`).
  - **Fixed `(key, L, R)` reused across all 200 trials:** Failed C1 (`slope = 0.97040`) and C2 (`8/10` th, `9/10` emp, `max|z_th| = 21.91`).
  - **Fixed `key` with fresh `(L, R)`** and **Zero `L = R = 0` with fresh `key`:** Both passed C1 and C2 (`0/10` outliers), verifying that either fresh `R` or fresh `key` suffices to drive SHA-256 CTR and confirming the brief's algebraic identity `1[R_out[j] == L[j]] == 1[(F(R, key)[j] & M) == 0]` is independent of `L`.
  - **Counter-mode ablation (`counter = 0` stuck across 8 x 32-byte blocks, 10 seeds):** Failed `C2(z_th)` in `8/10` seeds, inflated `SE_emp / SE_th` from `1.0` to `2.8279` (exact theoretical `sqrt(8) = 2.8284`), and produced exact `+1.0000` lag-32 Pearson autocorrelation (validating our intra-block correlation detector).
  - **Weak non-PRF (`F(R, key) = R` on structured ASCII):** Retained `0` reversibility failures yet failed C1 (`R2 = 0.849795`, `slope = +1.54157`, `intercept = -0.05181`) and C2 (`9/10` outliers), proving reversibility alone does not produce `sigma = 2^(-h)`.
- **4C (Hidden intra-block correlation & dispersion audit on SHA-256 CTR):**
  - Primary seed `20261208`: `SE_emp / SE_th in [0.93573, 1.06769]`, variance ratios `VR in [0.8756, 1.1400]`, all kurtosis-adjusted `|z_VR| <= 1.399`. Across 40 lag-autocorrelation checks (lags `1, 4, 32, 64` bytes across 10 masks), the worst was `0x01` lag `32` (`r = +0.01067`, `z = +2.258`), with joint `sum(z^2) = 52.53` (`df = 40`, `p = 0.0885`).
  - Pooled across 25 fresh seeds (`250` mask runs, `50,000` trials, `12,800,000` bytes): `mean(VR) = 0.98976 +/- 0.00666` (`z vs 1.0 = -1.538`, `p = 0.1241`), `|z_VR| > 3` occurred `1/250` times, `sum(z_VR^2) = 259.04` (`df = 250`, `p = 0.3338`).
- **Why attack failed:** All negative/destructive controls failed cleanly, all universal uniform-bit primitives passed, and 12.8M bytes of SHA-256 CTR output showed zero detectable intra-block or digest-boundary correlation.

---

## 3. Summary Matrix of All Attacks

| Attack | Target Flaw Tested | Outcome | Key Quantitative Evidence | Breaks C1/C2? |
|---|---|---|---|---|
| 0. Exact Replication | Hidden code/JSON discrepancy | Exact match | `max diff = 0.000e+00` vs `q25_metrics.json` | No |
| 1. Seed Sensitivity | Cherry-picked seed | Passes 25/25 | `25/25` C1 & C2; `1/250` `>3SE_th` (`p=0.4913`); `chi2(250)=286.58` | No |
| 1B. Multi-round Sign Check | Negative bias in Control 3 | Passes 10/10 seeds | `35/60` neg signs; `0/60` `>3SE`; `chi2(60)=61.94` (`p=0.4067`) | No |
| 2A/2B/2C. Mask Gaming | Prefix bias / OLS leverage | Passes 20/20 sets | `20/20` C1 & C2 across non-contiguous, sparse, and weight-shifted masks | No |
| 3A. Block-Size (`B=1..256`) | `P-001` wording vs `B=256` | `B=64,256`: 25/25; `B=1`: underpowered | `B=1` C1 `4/25` (`th_SD(slp)=0.0516`), exact binom `0/250` at `p<0.0027` | No (pinned `B=256`) |
| 3B. Heteroscedasticity | OLS hides high-`h` failure | WLS/Log2/MLE pass | WLS `chi2(10)=8.48` (`p=0.582`); MLE `beta=1.00052 +/- 0.00216` | No (C2 load-bearing) |
| 4A. Hash Swap | SHA-256 artifact | All 5 hashes pass | BLAKE2b-256/512, SHA-512, SHA3-256, MT19937 all `0/10` outliers | No |
| 4B. Destructive Controls | Artifact survives ablation | All break cleanly | Perms `0/1000`; Fixed(k,L,R) fails; Stuck-ctr `8/10` C2 fail; Weak-F fails | No (controls work) |
| 4C. Intra-Block Dispersion | Hidden byte correlation | Zero correlation | `mean(VR)=0.98976 +/- 0.00666` (`p=0.1241`); 40 lag checks `p=0.0885` | No |

---

## 4. Non-Refuting Diagnostic Caveats (For Future Hardening)

While none of the following break C1 or C2 under the pinned Q25 protocol, they should be recorded honestly:

1. **`P-001` summary wording omits pinned `B = 256` and small-`B` `SE_emp = 0` fallback bug:** `P-001` writes `"(200 trials per mask)"`, which is only statistically powered for C1 (`slope in [0.98, 1.02]`) because Measurement Spec Section 1 pins `B = 256` bytes/trial (`N = 51,200` bytes/mask; `B = 64` is also powered, whereas `B = 1` and `B = 4` fail C1 from pure binomial noise). Additionally, `run_q25_sigma.py` line 243 maps `se_empirical == 0` with `p_hat != sigma` to `z_empirical = +/- 1e12`, which causes spurious `C2(z_emp)` failures at `B = 1` (`6/25` seeds, `20/250` zero-hit masks at `h = 7, 8`). At pinned `B = 256`, `P(0 hits at h = 8) ~ 10^(-87)`, so this bug cannot fire in the primary verdict.
2. **OLS C1 alone is blind to high-`h` tail breakdown (`h >= 6`):** Because `Var(p_hat | h=1) / Var(p_hat | h=8) = 64.25x` and `x = 2^(-h)` concentrates leverage at `h = 1, 2`, zeroing out `p_hat = 0.0` for all `h in {6, 7, 8}` (100% error in the tail) still passes C1 OLS (`R2 = 0.999404`, `slope = 1.00913`, `intercept = -0.00443`). C2 (`3/10` outliers, `max|z_th| = 28.51`) and WLS (`chi2 = 1422.6`, `p = 1.30e-299`) catch it immediately. C2 is therefore strictly load-bearing for `h >= 5`.
3. **Scope of the round-function premise:** Keyed `MT19937` (non-cryptographic) passes C1, C2, and bit-identical reversibility just like SHA-256/BLAKE2b/SHA-512/SHA3-256. Thus Q25 verifies the combinatorial consequence of uniform independent masked round bits, not a cryptographic security property unique to SHA-256.
4. **Multi-round `DF-FEISTEL-01` trajectory vs endpoint distinction (`d >= 3`):** Control 3 accurately measures *trajectory non-perturbation survival* (`all_{r=1..d} (m_r == 0)`), which follows `2^(-h*d)` at `d = 1..4`. By contrast, *endpoint full-state equality* `(L_d, R_d) == swap^d(L_0, R_0)` saturates at `2^(-2h)` for all `d >= 2` due to XOR self-cancellation (`m_1 XOR m_3 = 0` when `m_1 == m_3 != 0`; at `d = 3, 4` endpoint match exceeds `2^(-h*d)` by `+87.4` to `+219.0` SE while matching `2^(-2h)` within `1.66` SE). Downstream consumers of `DF-FEISTEL-01` should preserve this distinction.

---

## Final Verdict

**UNREFUTED**
