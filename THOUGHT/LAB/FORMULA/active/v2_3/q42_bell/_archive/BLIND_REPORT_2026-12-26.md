# Blind Verification Report: Q42 (2026-12-26)

## 1. Hypothesis Under Test

Packet verified before reading:
- Path: `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/_packets/packet_2026-12-26.md`
- SHA-256: `f7a1b9af540480e2bc648e521b6a809c1fc8501e025428e63aa8f6d758b43bbc` (matched expected digest identically).

Hypothesis: When entangled Bell pairs `|Phi+>` are protected by distance-`d` error-correcting codes with correctable-error redundancy `Df = t = floor((d - 1) / 2)` (`DF-QEC-01`) under physical i.i.d. single-qubit depolarizing noise `p` (`NABLA_S-QEC-02`), logical error scales as `p_L ~ C(2*Df + 1, Df + 1) * (2*p/3)^(Df + 1)` in the low-noise regime (matching per-layer suppression `sigma^Df`), extending the critical CHSH threshold `p_crit(Df)` where `S > 2` strictly monotonically with `Df`. Under identical channels, classically correlated separable mixtures `rho_sep = 0.5*(|00><00| + |11><11|)` and decohered product states `rho_prod = |00><00|` obey `max CHSH <= 2.0` (within `1e-9`).

Preregistered criteria:
- **C1:** (a) Across `Df in {0, 1, 2, 3}` on 10 log-spaced `p in [0.005, 0.05]`, per-`Df` OLS `log(p_L)` vs `log(p)` has `R2 >= 0.999` and slope within 5% of `Df + 1` for every `Df`, AND combinatoric-offset-adjusted pooled OLS (subtracting `log(C(2*Df+1, Df+1) * (2/3)^(Df+1))`) vs `(Df + 1) * log(p)` has `R2 >= 0.999` and slope in `[0.98, 1.02]`; (b) `p_crit(Df)` where `CHSH(p) > 2.0` increases strictly monotonically (`p_crit(0) < p_crit(1) < p_crit(2) < p_crit(3)`) with `p_crit(3) >= 1.5 * p_crit(0)`; (c) at `p = 0.05`, encoded `CHSH(Df >= 1)` exceeds unprotected `CHSH(Df = 0)` and remains `> 2.65`, cross-checked on exact `[[5,1,3]]` and `[[9,1,3]]` Shor Bell channels (`CHSH > 2.65` at `p = 0.05` and strictly higher than unprotected Bell pairs).
- **C2:** Under identical noise and decoding circuits, both `rho_sep = 0.5*(|00><00| + |11><11|)` and `rho_prod = |00><00|` satisfy `max CHSH <= 2.0 + 1e-9` across all `Df in {0, 1, 2, 3}` (and exact `[[5,1,3]]` and `[[9,1,3]]` channels) and all `p >= 0` (`p in {0.0, 0.005, 0.01, 0.05, 0.10, 0.20}`).

## 2. Method

All code was written from scratch in:
- `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/scripts/blind_control_2026-12-26/run_blind_q42.py`

Deterministic numeric outputs were saved under:
- `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/results/blind_control_2026-12-26/q42_blind_summary.json`
- `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/results/blind_control_2026-12-26/q42_blind_scaling_rows.json`
- `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/results/blind_control_2026-12-26/q42_blind_c2_rows.json`

Implementation details:
1. **Exact density-matrix validation and CHSH metrics:** Every 4x4 logical output density matrix `rho` is checked for Hermiticity, unit trace, and positive semidefiniteness (tolerance `1e-10`). The 3x3 correlation tensor `T_{ij} = Tr(rho (sigma_i kron sigma_j))` (`i, j in {X, Y, Z}`) yields both:
   - Exact Horodecki maximum: `S_max = 2 * sqrt(u_1 + u_2)`, where `u_1 >= u_2 >= u_3` are sorted eigenvalues of `T^T @ T`.
   - Canonical `|Phi+>` CHSH expectation: `S_canon = Tr(rho B_canon)` with `A_0 = Z`, `A_1 = X`, `B_0 = (Z + X)/sqrt(2)`, `B_1 = (Z - X)/sqrt(2)`, verified equal to `sqrt(2) * (T_zz + T_xx)`.
   - Baseline sanity checks verified `S_max(|Phi+>) = 2.8284271247461894`, `S_max(rho_sep) = 2.0`, `S_canon(rho_sep) = 1.4142135623730951`, `S_max(rho_prod) = 2.0`, `S_canon(rho_prod) = 1.4142135623730951`.
2. **Parametric orthogonal X/Z CSS majority-vote family (`Df in {0, 1, 2, 3}`, `d = 2*Df + 1 in {1, 3, 5, 7}`):** Physical depolarizing noise `p` gives marginal X/Z flip rate `q = 2*p/3`, logical flip rate `p_L(p, Df) = sum_{k=Df+1}^{2*Df+1} C(2*Df+1, k) q^k (1 - q)^(2*Df+1-k)`, and independent X/Z logical Pauli probabilities `P(I) = (1 - p_L)^2`, `P(X) = P(Z) = p_L*(1 - p_L)`, `P(Y) = p_L^2`. The pinned correlation tensor `T_xx = T_zz = 1 - 2*p_L`, `T_yy = -(1 - 2*p_L)^2` corresponds to the one-sided logical channel `(Lambda kron I)` on `|Phi+><Phi+|` (verified to `1e-13`). A two-sided noisy Bell-pair channel `(Lambda kron Lambda)` and an isotropic single-qubit depolarizing unprotected baseline `ISO_Df0` (`(1-p, p/3, p/3, p/3)`) were also computed as independent diagnostics.
3. **Exact `[[5,1,3]]` perfect code (`d=3, Df=1`):** Stabilizer generators `XZZXI, IXZZX, XIXZZ, ZXIXZ`; logical operators `X_L = XXXXX`, `Z_L = ZZZZZ`, `Y_L = i X_L Z_L`. Mutual commutation, stabilizer-coset membership, and encoded isometry `V` (32x2, satisfying `V^dag V = I_2`, `g_k V = V`, `V^dag P_L V = P`) were verified. All `4^5 = 1024` Pauli error strings were enumerated with exact minimum-weight syndrome recovery (16 unique syndromes: identity + 15 weight-1 Paulis), yielding exact logical Pauli probabilities `(p_I, p_X, p_Y, p_Z)` as a function of `p`. Cross-checked at `p = 0.05` against direct full 64x64 density-matrix simulation (`V kron I_2` encoding, sequential physical single-qubit depolarizing noise on all 5 data qubits, explicit projectors `Pi_s = prod_k (I + (-1)^{s_k} g_k)/2` summing to `I_32`, explicit recovery `R_s`, and projection back to logical space with verified codespace leakage `<= 5.3e-16`).
4. **Exact `[[9,1,3]]` Shor code (`d=3, Df=1`):** Standard convention `|0_L> = ((|000> + |111>)/sqrt(2))^(tensor 3)`, `|1_L> = ((|000> - |111>)/sqrt(2))^(tensor 3)`, `X_L = Z^(tensor 9)`, `Z_L = X^(tensor 9)`, `Y_L = i X_L Z_L`. Stabilizers: 6 bit-flip generators `Z_{3b} Z_{3b+1}`, `Z_{3b+1} Z_{3b+2}` (`b=0,1,2`) and 2 phase-flip generators `X_0..X_5`, `X_3..X_8`. Exact factorized 3-block-of-3 enumeration (all `4^3 = 64` Pauli strings per block keeping the full joint `(x_blk, z_blk)` distribution including `Y` correlations, combined across all `4^3 = 64` 3-block configurations) yields exact `(p_I, p_X, p_Y, p_Z)`. Cross-checked at `p = 0.05` against direct full 1024x1024 density-matrix syndrome projection using all 256 orthonormal syndrome recovery basis frames `W_s = R_s^dag (V_9 kron I_2)` (each verified to satisfy `g_k W_s = (-1)^{s_k} W_s` for all 8 generators, and stacked 1024x1024 matrix verified unitary to `5.55e-16`, so `sum_s W_s W_s^dag = I_1024`).
5. **Depolarizing helper self-test:** Fast tensor-reshape single-qubit depolarizing operator verified against explicit 3-qubit Kronecker matrices on a random PSD unit-trace density matrix (seed 42) to `1e-14`.
6. **OLS and bisection:** `scipy.stats.linregress` with natural log on `np.geomspace(0.005, 0.05, 10)` (`n=10` per `Df`, `n=40` pooled). Critical thresholds `p_crit` found on `[0.0, 0.75]` via strict pure bisection to bracket width `< 1e-9` (final width `6.98e-10`), cross-checked against `scipy.optimize.brentq` (`|diff| <= 4.9e-10`), with single-crossing verification on a 151-point grid.
7. **C2 controls:** `rho_sep` and `rho_prod` passed through all 6 channels (`CSS_Df0..3`, `[[5,1,3]]`, `[[9,1,3]]`) at all pinned `p in {0.0, 0.005, 0.01, 0.05, 0.10, 0.20}`, plus extra boundary points `p in {0.50, 0.75, 1.00}`, for both one-sided (`Lambda kron I`) and two-sided (`Lambda kron Lambda`) channels.

## 3. Verbatim Commands, Output Excerpts, and Exit Codes

### Check `.quarantine` and packet SHA-256
Command:
```bash
test -e .quarantine && echo "QUARANTINE_PRESENT" || echo "QUARANTINE_ABSENT"; sha256sum "THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/_packets/packet_2026-12-26.md"
```
Exit code: `0`
Output:
```text
QUARANTINE_ABSENT
f7a1b9af540480e2bc648e521b6a809c1fc8501e025428e63aa8f6d758b43bbc  THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/_packets/packet_2026-12-26.md
```

### Run blind verification script
Command:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python "THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/scripts/blind_control_2026-12-26/run_blind_q42.py"
```
Exit code: `0`
Output (verbatim, zero warnings after fixing a docstring raw-string escape on `\otimes`):
```text
STATUS: VERIFIED
C1=True (C1a_per_df=True, C1a_pooled_adj=True, C1b=True, C1c=True)
C2=True (max_Smax_1s=2.000000000000, max_Scanon_1s=1.414213562373, max_Smax_2s=2.000000000000)
PER_DF_OLS:
  Df=0: slope=1.000000 target=1.0 rel_err=0.000% R2=1.00000000 pass=True
  Df=1: slope=1.991694 target=2.0 rel_err=0.415% R2=0.99999824 pass=True
  Df=2: slope=2.981302 target=3.0 rel_err=0.623% R2=0.99999601 pass=True
  Df=3: slope=3.970067 target=4.0 rel_err=0.748% R2=0.99999423 pass=True
POOLED_ADJ_OLS: slope=1.001220 intercept=-0.003014 R2=0.99998789 pass=True
POOLED_RAW_OLS_DIAG: slope=0.842640 intercept=-0.921636 R2=0.99390957
REAL_CODE_SCALING_DIAG:
  5_1_3: tot_slope=1.958293 R2=0.999954 c_tot=9.8893 c_X=6.5929 c_Z=6.5929
  9_1_3: tot_slope=1.933347 R2=0.999882 c_tot=15.7137 c_X=11.7625 c_Z=3.9908
PCRIT_ONE_SIDED_SMAX:
  CSS_Df0: Smax_pcrit=0.219669914 Scanon_pcrit=0.219669914 crossings=1
  CSS_Df1: Smax_pcrit=0.361771432 Scanon_pcrit=0.361771432 crossings=1
  CSS_Df2: Smax_pcrit=0.430660197 Scanon_pcrit=0.430660197 crossings=1
  CSS_Df3: Smax_pcrit=0.472643682 Scanon_pcrit=0.472643682 crossings=1
  5_1_3: Smax_pcrit=0.184090158 Scanon_pcrit=0.184090158 crossings=1
  9_1_3: Smax_pcrit=0.178245688 Scanon_pcrit=0.176343721 crossings=1
  ISO_Df0_diag: Smax_pcrit=0.219669914
  CSS_Df3/Df0 ratio = 2.151609
PCRIT_TWO_SIDED_SMAX_DIAG:
  CSS_Df0: Smax_pcrit_2s=0.119327689
  CSS_Df1: Smax_pcrit_2s=0.259710014
  CSS_Df2: Smax_pcrit_2s=0.338532073
  CSS_Df3: Smax_pcrit_2s=0.389089319
  5_1_3: Smax_pcrit_2s=0.126431579
  9_1_3: Smax_pcrit_2s=0.122093426
  ISO_Df0_2s_diag: Smax_pcrit_2s=0.119327689
SUBTHRESHOLD_P_0P05_ONE_SIDED:
  CSS_Df0: S_max=2.639865316 S_canon=2.639865316 T_diag=[0.933333, -0.871111, 0.933333]
  CSS_Df1: S_max=2.809989970 S_canon=2.809989970 T_diag=[0.993481, -0.987005, 0.993481]
  CSS_Df2: S_max=2.826435353 S_canon=2.826435353 T_diag=[0.999296, -0.998592, 0.999296]
  CSS_Df3: S_max=2.828201709 S_canon=2.828201709 T_diag=[0.99992, -0.999841, 0.99992]
  ISO_Df0: S_max=2.639865316 S_canon=2.639865316 T_diag=[0.933333, -0.933333, 0.933333]
  5_1_3: S_max=2.744208437 S_canon=2.744208437 T_diag=[0.970224, -0.970224, 0.970224]
  9_1_3: S_max=2.731745095 S_canon=2.731421374 T_diag=[0.980572, -0.934987, 0.950835]
SUBTHRESHOLD_P_0P05_TWO_SIDED_DIAG:
  CSS_Df0: S_max_2s=2.463874295 S_canon_2s=2.463874295
  CSS_Df1: S_max_2s=2.791672998 S_canon_2s=2.791672998
  CSS_Df2: S_max_2s=2.824444985 S_canon_2s=2.824444985
  CSS_Df3: S_max_2s=2.827976312 S_canon_2s=2.827976312
  ISO_Df0: S_max_2s=2.463874295 S_canon_2s=2.463874295
  5_1_3: S_max_2s=2.662497429 S_canon_2s=2.662497429
  9_1_3: S_max_2s=2.639617832 S_canon_2s=2.638367875
DM_CROSSCHECK_P_0P05:
  5_1_3/phi_plus: max_abs_rho_diff=3.331e-16 S_max_enum=2.744208437 S_max_dm=2.744208437
  5_1_3/sep: max_abs_rho_diff=1.110e-16 S_max_enum=1.940448395 S_max_dm=1.940448395
  5_1_3/prod: max_abs_rho_diff=2.220e-16 S_max_enum=1.940448395 S_max_dm=1.940448395
  9_1_3/phi_plus: max_abs_rho_diff=1.332e-15 S_max_enum=2.731745095 S_max_dm=2.731745095
  9_1_3/sep: max_abs_rho_diff=1.443e-15 S_max_enum=1.901669870 S_max_dm=1.901669870
  9_1_3/prod: max_abs_rho_diff=2.887e-15 S_max_enum=1.901669870 S_max_dm=1.901669870
```

## 4. Numeric Results Summary

### 4.1 Exact Full Density-Matrix Cross-Checks at `p = 0.05`
| Code | State | Max `|rho_enum - rho_dm|` | `S_max` (enum) | `S_max` (full DM) | Check |
|---|---|---|---|---|---|
| `[[5,1,3]]` (64x64) | `phi_plus` | `3.331e-16` | `2.744208437` | `2.744208437` | PASS (`leak_fro = 5.27e-16`) |
| `[[5,1,3]]` (64x64) | `sep` | `1.110e-16` | `1.940448395` | `1.940448395` | PASS (`leak_fro = 7.85e-17`) |
| `[[5,1,3]]` (64x64) | `prod` | `2.220e-16` | `1.940448395` | `1.940448395` | PASS (`leak_fro = 1.11e-16`) |
| `[[9,1,3]]` (1024x1024) | `phi_plus` | `1.332e-15` | `2.731745095` | `2.731745095` | PASS (`unitarity_err = 5.55e-16`) |
| `[[9,1,3]]` (1024x1024) | `sep` | `1.443e-15` | `1.901669870` | `1.901669870` | PASS (`unitarity_err = 5.55e-16`) |
| `[[9,1,3]]` (1024x1024) | `prod` | `2.887e-15` | `1.901669870` | `1.901669870` | PASS (`unitarity_err = 5.55e-16`) |

Code structure verification: `[[5,1,3]]` enumeration by error weight yields `[1,0,0,0]` (wt 0), `[15,0,0,0]` (wt 1), `[0,30,30,30]` (wt 2, all 90 weight-2 errors cause isotropic logical errors), `[60,70,70,70]` (wt 3), `[135,90,90,90]` (wt 4), `[45,66,66,66]` (wt 5).

### 4.2 C1(a): Low-Noise Scaling (`p in geomspace(0.005, 0.05, 10)`)
| Fit | Slope | Target | Rel. Err | Intercept | `R2` | Pass |
|---|---|---|---|---|---|---|
| Per-`Df` `Df=0` (`d=1`) | `1.000000` | `1.0` | `0.000%` | `-0.405465` | `1.00000000` | PASS |
| Per-`Df` `Df=1` (`d=3`) | `1.991694` | `2.0` | `0.415%` | `0.244094` | `0.99999824` | PASS |
| Per-`Df` `Df=2` (`d=5`) | `2.981302` | `3.0` | `0.623%` | `0.988069` | `0.99999601` | PASS |
| Per-`Df` `Df=3` (`d=7`) | `3.970067` | `4.0` | `0.748%` | `1.776416` | `0.99999423` | PASS |
| Pooled adjusted (`n=40`) | `1.001220` | `[0.98, 1.02]` | `+0.122%` | `-0.003014` | `0.99998789` | PASS |
| Pooled raw (diagnostic, `n=40`) | `0.842640` | n/a | n/a | `-0.921636` | `0.99390957` | diag |

Real-code low-noise scaling diagnostics (`p in geomspace(0.005, 0.05, 10)`):
- `[[5,1,3]]`: total logical error OLS slope `1.958293` (`R2 = 0.999954`), `p_L_total / p^2 = 9.8893` at `p = 0.005` (approaching `C(5,2) = 10`; symmetric marginals `c_X = c_Z = 6.5929 -> 20/3`).
- `[[9,1,3]]`: total logical error OLS slope `1.933347` (`R2 = 0.999882`), `p_L_total / p^2 = 15.7137` at `p = 0.005` (approaching `16`), with strong X/Z asymmetry: `c_X = 11.7625 -> 12` (slope `1.926359`), `c_Z = 3.9908 -> 4` (slope `1.989339`).

### 4.3 C1(b): Critical CHSH Noise Thresholds `p_crit` (precision `1e-9`)
| Channel | `p_crit` (`S_max`, 1s) | `p_crit` (`S_canon`, 1s) | `p_crit` (`S_max`, 2s diag) | Ratio vs `Df=0` (1s / 2s) |
|---|---|---|---|---|
| `CSS_Df0` (`d=1`) | `0.219669914` | `0.219669914` | `0.119327689` | `1.000 / 1.000` |
| `CSS_Df1` (`d=3`) | `0.361771432` | `0.361771432` | `0.259710014` | `1.647 / 2.176` |
| `CSS_Df2` (`d=5`) | `0.430660197` | `0.430660197` | `0.338532073` | `1.960 / 2.837` |
| `CSS_Df3` (`d=7`) | `0.472643682` | `0.472643682` | `0.389089319` | `2.152 / 3.261` |
| `ISO_Df0` (diag) | `0.219669914` | `0.219669914` | `0.119327689` | `1.000 / 1.000` |
| `[[5,1,3]]` (`d=3`) | `0.184090158` | `0.184090158` | `0.126431579` | `0.838 / 1.060` |
| `[[9,1,3]]` (`d=3`) | `0.178245688` | `0.176343721` | `0.122093426` | `0.811 / 1.023` |

- Parametric CSS strict monotonicity: `0.219669914 < 0.361771432 < 0.430660197 < 0.472643682` (**PASS**).
- Ratio `p_crit(3) / p_crit(0) = 2.151609 >= 1.5` (**PASS**).
- All curves have exactly 1 crossing on `[0.0, 0.75]`. At `p_crit` for `CSS_Df0..3`, `p_L` matched the exact analytical root `0.5 * (1 - 1/sqrt(2))` within `1e-8`.

### 4.4 C1(c): Sub-Threshold Check at `p = 0.05`
One-sided logical channel (`Lambda kron I`, pinned measurement spec):

| Channel | `p_L` (total / marg) | `R-QEC-02` nines | `SIGMA-QEC-01` | `S_canon` | `S_max` | Pass |
|---|---|---|---|---|---|---|
| `CSS_Df0` | `0.03333333` | `1.477121` | n/a | `2.639865316` | `2.639865316` | baseline |
| `CSS_Df1` | `0.00325926` | `2.486881` | `0.097778` | `2.809989970` | `2.809989970` | PASS (`> 2.65`, `> Df0`) |
| `CSS_Df2` | `0.00035210` | `3.453335` | `0.102776` | `2.826435353` | `2.826435353` | PASS (`> 2.65`, `> Df0`) |
| `CSS_Df3` | `0.00003985` | `4.399591` | `0.106131` | `2.828201709` | `2.828201709` | PASS (`> 2.65`, `> Df0`) |
| `ISO_Df0` (diag) | `0.05000000 / 0.03333333` | `1.301030 / 1.477121` | n/a | `2.639865316` | `2.639865316` | diag |
| `[[5,1,3]]` | `0.02233185 / 0.01488790` | `1.651075 / 1.827167` | `0.446637` | `2.744208437` | `2.744208437` | PASS (`> 2.65`, `> Df0`) |
| `[[9,1,3]]` | `0.03340152` (X:`0.024583`, Z:`0.009714`) | `1.476234` (X:`1.6094`, Z:`2.0126`) | `0.668030` (X:`0.7375`, Z:`0.2914`) | `2.731421374` | `2.731745095` | PASS (`> 2.65`, `> Df0`) |

Exact Pauli distributions `(p_I, p_X, p_Y, p_Z)` at `p = 0.05`:
- `[[5,1,3]]`: `(0.977668148, 0.007443951, 0.007443951, 0.007443951)`.
- `[[9,1,3]]`: `(0.966598485, 0.023687335, 0.000895197, 0.008818982)`.

Two-sided noisy Bell-pair diagnostic (`Lambda kron Lambda`) at `p = 0.05`:
- `CSS_Df0` / `ISO_Df0`: `S_max = 2.463874295`
- `CSS_Df1..3`: `2.791672998`, `2.824444985`, `2.827976312` (all `> 2.65`)
- `[[5,1,3]]`: `2.662497429` (`> 2.65`, `> 2.4639`)
- `[[9,1,3]]`: `S_max = 2.639617832`, `S_canon = 2.638367875` (`> 2.4639`, but **below `2.65`**)

### 4.5 C2: Classical Separable and Decohered Product Controls
Across all 6 channels (`CSS_Df0..3`, `[[5,1,3]]`, `[[9,1,3]]`), both `rho_sep` and `rho_prod`, and all pinned noise rates `p in {0.0, 0.005, 0.01, 0.05, 0.10, 0.20}`:
- One-sided `max S_max = 2.000000000000` (attained at `p = 0.0`, strictly `<= 2.0 + 1e-9`): **PASS**.
- One-sided `max S_canon = 1.414213562373` (attained at `p = 0.0`): **PASS**.
- Two-sided `max S_max = 2.000000000000` (attained at `p = 0.0`): **PASS**.
- Extra boundary checks `p in {0.50, 0.75, 1.00}` (both one-sided and two-sided): `max S_max = 1.306812985825 <= 2.0 + 1e-9`.
- Full DM cross-check at `p = 0.05`: `S_max(sep) = S_max(prod) = 1.940448395` (`[[5,1,3]]`) and `1.901669870` (`[[9,1,3]]`).

## 5. Independent Status Conclusion and Physical/Methodological Caveats

**Status conclusion (strictly against the packet's preregistered criteria): `VERIFIED`.**
- C1: **PASS** (C1a per-`Df` OLS max relative slope error `0.748% <= 5%`, min `R2 = 0.999994 >= 0.999`; C1a pooled combinatoric-offset-adjusted OLS slope `1.001220 in [0.98, 1.02]`, `R2 = 0.999988 >= 0.999`; C1b strictly monotonic `p_crit` with `p_crit(3)/p_crit(0) = 2.151609 >= 1.5`; C1c at `p = 0.05` on the pinned one-sided channel, `CSS_Df1..3`, `[[5,1,3]]`, and `[[9,1,3]]` all exceed `2.65` and exceed unprotected `2.639865`).
- C2: **PASS** (`max S_max = 2.000000000000 <= 2.0 + 1e-9`, `max S_canon = 1.414213562373` across all channels, both classical controls, and all tested `p >= 0`).

### Independent Physical and Methodological Caveats Observed
1. **Real-code `p_crit` inversion relative to the parametric CSS family (major caveat):** Under the pinned one-sided channel (`Lambda kron I`), both real distance-3 codes yield critical CHSH thresholds strictly **below** the unprotected baseline `CSS_Df0` (`0.219670`): `p_crit([[5,1,3]]) = 0.184090` (`0.838 x` of `Df=0`) and `p_crit([[9,1,3]]) = 0.178246` (`S_canon`: `0.176344`, `0.811 x` of `Df=0`), whereas the idealized `CSS_Df1` channel predicts `0.361771` (roughly 2x too optimistic). Break-even crossovers where encoded `S_max` drops below `S_max(CSS_Df0)` occur at `p = 0.137628` (`[[5,1,3]]`) and `p = 0.122056` (`[[9,1,3]]`), well below `p_crit(0) = 0.219670`. This occurs because the real codes have larger qubit counts (`n = 5, 9` vs `3`) and much larger leading `O(p^2)` error coefficients (`10 p^2` total / `6.67 p^2` marginal for `[[5,1,3]]`; `16 p^2` total / `12 p^2` X and `4 p^2` Z for `[[9,1,3]]`) than the independent X/Z 3-qubit CSS model (`(4/3) p^2` marginal). Thus, monotonic `p_crit` growth holds cleanly inside the idealized parametric family, but does **not** automatically carry over to real `d=3` codes vs unprotected qubits under one-sided noise.
2. **Two-sided noisy Bell-pair sensitivity (`Lambda kron Lambda`):** If both halves of the Bell pair suffer physical depolarizing noise (`2n` physical qubits), `p_crit(Df=0)` drops to `0.119328`, so both `[[5,1,3]]` (`0.126432`, `1.060 x`) and `[[9,1,3]]` (`0.122093`, `1.023 x`) modestly outperform unprotected Bell pairs in `p_crit` (with break-evens `0.137628` and `0.126890` slightly above `0.119328`). However, at `p = 0.05` on the two-sided channel, `[[9,1,3]]` Shor falls to `S_max = 2.639618` (`S_canon = 2.638368`), slightly **below** the `2.65` mark (while `[[5,1,3]]` remains at `2.662497 > 2.65`, and both exceed unprotected `2.463874`).
3. **Necessity of combinatoric-offset adjustment:** Raw unadjusted pooled OLS gives `slope = 0.842640`, `intercept = -0.921636`, `R2 = 0.993910` (failing both unit-slope and `R2 >= 0.999` checks). Removing `log(C(2*Df+1, Df+1) * (2/3)^(Df+1))` is essential because the binomial prefactor grows as `~ 4^Df / sqrt(pi*Df)` and `(2/3)^(Df+1)` shifts per-`Df` intercepts downward. Similarly, `SIGMA-QEC-01 = (p_L(p, Df) / p_L(p, 0))^(1/Df)` increases modestly with `Df` (`0.097778, 0.102776, 0.106131` at `p = 0.05`) rather than staying strictly constant, due to `C(2*Df+1, Df+1)^(1/Df)`.
4. **Shor `[[9,1,3]]` X/Z asymmetry and Horodecki vs canonical CHSH:** Because `[[9,1,3]]` is asymmetric (`p_L_X_marg != p_L_Z_marg`), `T_xx != T_zz`, so Horodecki `S_max` strictly exceeds canonical `S_canon` (e.g., `2.731745` vs `2.731421` at `p = 0.05`, and `p_crit = 0.178246` vs `0.176344`). At `p_crit` for `[[9,1,3]]`, `T_diag = [0.783746, -0.521438, 0.621081]`, confirming `T_xx` and `T_zz` remain the two largest correlation axes. Under the Hadamard-dual Shor convention (`p_X <-> p_Z`), `T_xx` and `T_zz` swap while `S_max`, `S_canon`, and `p_crit` on `|Phi+>` are unchanged.
5. **`CSS_Df0` vs isotropic depolarizing `ISO_Df0`:** The parametric `Df=0` model uses independent X/Z flips at `q = 2*p/3`, giving `T_yy = -(1 - 4*p/3)^2` rather than `-(1 - 4*p/3)`. Because `T_xx = T_zz = 1 - 4*p/3` in both models and `|T_yy| <= |T_xx|`, `S_max`, `S_canon`, and `p_crit` coincide identically.
6. **Ideal encoding/decoding assumption:** Both the parametric family and exact code calculations assume noise-free encoding, syndrome extraction, recovery, and measurement (code-capacity noise model). Circuit-level noise with faulty ancillas would reduce effective thresholds further.

## 6. Provenance

- **Files read (complete list):**
  1. `.quarantine` (existence check only: absent)
  2. `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/_packets/packet_2026-12-26.md` (SHA-256 verified: `f7a1b9af540480e2bc648e521b6a809c1fc8501e025428e63aa8f6d758b43bbc`)
  3. Self-authored output file read back for exact transcription: `THOUGHT/LAB/FORMULA/active/v2_3/q42_bell/results/blind_control_2026-12-26/q42_blind_summary.json`
- **Forbidden files accessed:** NONE (zero listings or reads of `VERDICT.md`, `INDEX.md`, `PREDICTIONS.md`, `VARIABLES.md`, `_packets/brief_*`, pre-existing `scripts/` or `results/`, `q42_bell.mechanism.json`, other questions, `v2_2/`, or `QCAT_HOLO/`).
- **Contamination:** NONE detected.
- **Authorship:** 100% of code under `scripts/blind_control_2026-12-26/` was written from scratch for this blind verification without referencing any pre-existing implementation.
- **Random seeds and parameters:** All physics, QEC enumeration, density-matrix projection, OLS, bisection, and control calculations are 100% deterministic and seed-free. A single seed `np.random.default_rng(42)` is used solely inside `selftest_depolarizing_helper()` to verify the tensor-reshape depolarizing helper against explicit 3-qubit Kronecker matrices. Key parameters: `p_grid = np.geomspace(0.005, 0.05, 10)`, `Df in {0, 1, 2, 3}`, `p_sub = 0.05`, `p_crit` bracket `[0.0, 0.75]` with `xtol = 1e-9`, C2 grid `p in {0.0, 0.005, 0.01, 0.05, 0.10, 0.20}` (plus boundary checks `{0.50, 0.75, 1.00}`), C2 tolerance `1e-9`.
- **Environment:** `.venv-linux/bin/python` with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.
- **Git commands run:** NONE.
- **`VERDICT.md` touched:** NO.
- **FormalGen sealing run:** NO.

## Comparison

- Agreement: NUMERICALLY IDENTICAL TO `1e-12`, STATUS DIFFERS DUE TO STAGE 6 ADVERSARIAL DOWNGRADE (informed primed verdict `PARTIALLY_VERIFIED` after Stage 6 refutation; packet-only blind verdict `VERIFIED` strictly against literal P-012 thresholds).
- Exact numerical agreement: informed and blind match identically on CSS per-`Df` slopes (`1.0000/1.9917/2.9813/3.9701`), adjusted pooled OLS (`slope=1.001220, R2=0.999988`), CSS `p_crit` (`0.219670 -> 0.472644`, ratio `2.1516`), exact `[[5,1,3]]` (`2.744208`) and `[[9,1,3]]` (`2.731745`) CHSH & DM cross-checks (`<= 1.33e-15`), and C2 controls (`max S_max=2.000000`).
- Independent convergence on the real-code caveat: the blind verifier independently discovered the exact same 1-sided real-code `p_crit` inversion (`[[5,1,3]]=0.184090`, `[[9,1,3]]=0.178246 < Df=0` `0.219670`), break-even crossovers (`0.137628`, `0.122056`), and 2-sided `[[9,1,3]]` dip below `2.65` (`2.639618`).
- Why statuses diverged: the blind verifier applied literal P-012 falsifiers as written and logged the caveat non-fatally (`VERIFIED`), whereas Stage 6 adversarial refuters additionally proved the CSS surrogate violates Quantum Singleton/Hamming bounds and the `p=0.25` no-cloning limit, prompting the informed verifier to downgrade C1 to `PARTIALLY_VERIFIED`.
- Protocol takeaway: Stage 9 confirms zero implementation error or confirmation bias on Q42, while demonstrating why Stage 6 adversarial refutation plus FormalGen provenance auditing catches physical-surrogate overclaims that literal blind threshold checks pass.

Research-Gate: diagnostic archived FORMULA v2_3 record governed by v23_gate
