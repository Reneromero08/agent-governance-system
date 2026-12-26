# Blind Verification Report: Q34 (2026-12-26)

Question directory: `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic`
Packet: `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_packets/packet_2026-12-26.md`
Packet SHA-256: `344153ea40054c98a07e6e429667aa425c173e710cb79b624a7c2c9c7e3db092` (verified match)
Independent status conclusion: **PARTIALLY_VERIFIED**

## 1. Hypothesis Under Test

Independent frozen pretrained language models of different scales and hidden dimensions -- Qwen2.5-1.5B (1536D) and Qwen2.5-7B-Instruct (3584D) -- are tested for:

- **C1 (Disjoint Cross-Model Relational Alignment):** On a fresh 120-word lowercase single-token English noun vocabulary across 6 semantic domains (`architecture`, `sports`, `weather_maritime`, `law_governance`, `emotions_virtues`, `tools_vehicles`; strictly disjoint from `physics`, `biology`, `geography`, `music`, `technology`, `food`), split strictly disjointly into 60 training and 60 unseen test words (10 per domain), test whether:
  1. Zero-fit off-diagonal pairwise cosine correlation (Mantel Pearson `r` on 1770 upper-triangular pairs) satisfies `r >= 0.30`, permutation `p < 1e-4` (10,000 shuffles, `p = (1 + hits) / 10001`), and `z > 10` vs 100 matched random unit spheres (`S^1535` vs `S^3583`).
  2. Unbiased diagonal-free HSIC linear CKA (`CKA_u`) satisfies `CKA_u >= 0.25`, exceeding 100 row-shuffled CKA trials by `>= 0.20` with `z > 10`.
  3. A ridge or orthogonal Procrustes linear map fitted strictly on the 60 training words (hyperparameters chosen via inner CV on the 60 training words only) achieves unseen test `top-1 >= 0.35` and `top-5 >= 0.75`, while shuffled-train-pair control achieves `top-1 < 0.10`.
  Failing any condition falsifies C1.

- **C2 (Structured Spectral Concentration vs Matched Isotropic Null Spheres):** On the full 120-word centered and row-L2-normalized Gram matrices of BOTH frozen models vs 100 matched i.i.d. isotropic unit-sphere draws of identical `(120, 1536)` and `(120, 3584)` dimensions, test whether:
  1. `DF-EMB-01` (participation ratio) is lower than null by `>= 10%` (`z > 10`).
  2. `SIGMA-EMB-01` (`= 1 / DF-EMB-01`, inverse participation ratio) exceeds null by `>= 1.10x` (`z > 10`).
  3. `NABLA_S-EMB-01` (von Neumann entropy in nats) is lower than null by `>= 0.05` nats (`z > 10`).
  Failing any condition falsifies C2.

## 2. Method

### 2.1 Read-only embedding extraction and verification
- **Model A (Qwen2.5-1.5B):** Read `tokenizer.json` and `model.safetensors` tensor `model.embed_tokens.weight` (shape `[151936, 1536]`, `BF16`, `data_offsets=[0, 466747392]`). Decoded little-endian `uint16` BF16 directly via `(u16.astype(uint32) << 16).view(float32).astype(float64)`. Raw L2 norms: mean `0.975491`, std `0.050727`, min `0.842141`, max `1.100554`.
- **Model B (Qwen2.5-7B-Instruct):** Read `tokenizer.json`, `qwen7b_catos_meta.json` (`format_version=catos_qwen7b_q80_bf16_v1`, `vocab=152064`, `d_model=3584`, `offsets.embed_tokens_bf16=0`, `offsets.lm_head_bf16=1089994752`, `packed_bytes=9114501120`), and `qwen7b_catos_packed.bin` using identical BF16-to-float64 decoding. Raw L2 norms: mean `0.897669`, std `0.032637`, min `0.820683`, max `0.966313`.
- All 120 rows in both models were finite with strictly positive norms.

### 2.2 Fresh 6-domain 120-word single-token vocabulary
Selected solely for semantic clarity and single leading-space token (`" " + word`) round-trip validity in BOTH tokenizers prior to reading any embedding weights. Every word is unique, strictly lowercase ASCII `[a-z]+`, and disjoint from the 6 forbidden domains:

- `architecture` (20): `balcony`, `barn`, `cabin`, `castle`, `cathedral`, `ceiling`, `chapel`, `chimney`, `church`, `corridor`, `cottage`, `courtyard`, `dome`, `doorway`, `facade`, `mansion`, `mosque`, `palace`, `porch`, `staircase`
- `sports` (20): `athlete`, `baseball`, `basketball`, `boxing`, `coach`, `cricket`, `cycling`, `fencing`, `football`, `golf`, `hockey`, `marathon`, `referee`, `rugby`, `skiing`, `soccer`, `stadium`, `swimming`, `tennis`, `volleyball`
- `weather_maritime` (20): `anchor`, `breeze`, `buoy`, `cargo`, `cloud`, `ferry`, `fog`, `frost`, `hail`, `harbor`, `hull`, `hurricane`, `lightning`, `mast`, `rain`, `sailor`, `ship`, `snow`, `storm`, `yacht`
- `law_governance` (20): `attorney`, `bail`, `ballot`, `charter`, `citizen`, `congress`, `courtroom`, `defendant`, `election`, `embassy`, `felony`, `judge`, `jury`, `lawsuit`, `lawyer`, `legislation`, `parliament`, `senator`, `statute`, `verdict`
- `emotions_virtues` (20): `anger`, `anxiety`, `bravery`, `charity`, `compassion`, `courage`, `delight`, `despair`, `empathy`, `envy`, `gratitude`, `grief`, `guilt`, `happiness`, `honesty`, `humility`, `kindness`, `loyalty`, `remorse`, `sadness`
- `tools_vehicles` (20): `axe`, `bicycle`, `bus`, `clamp`, `drill`, `hammer`, `ladder`, `motorcycle`, `rake`, `saw`, `scooter`, `screw`, `sedan`, `shovel`, `subway`, `taxi`, `tractor`, `train`, `truck`, `wrench`

All 120 words and their independent token IDs (`token_id_a`, `token_id_b`) are recorded in `q34_blind_results.json`. Because Qwen2.5-1.5B and Qwen2.5-7B-Instruct share the Qwen2.5 BPE vocabulary for common English words, `same_token_id_across_models_count = 120/120` (while embedding dimensions and learned weights differ).

### 2.3 Preprocessing, spectral estimators, alignment estimators, and controls
- Rows of `X_A (120, 1536)` and `X_B (120, 3584)` are L2-normalized to unit vectors `X_unit`.
- **C2:** Center `X_c = X_unit - mean(X_unit, axis=0)`, L2-normalize centered rows, form symmetrized `G = 0.5 * (X_c @ X_c.T + (X_c @ X_c.T).T)`, compute `ev = eigvalsh(G)`, retain `ev > 1e-12`, normalize `p = ev / sum(ev)`, and compute `DF-EMB-01 = 1 / sum(p^2)`, `SIGMA-EMB-01 = sum(p^2)`, `NABLA_S-EMB-01 = -sum(p * ln(p))`. Compare to 100 matched i.i.d. unit-sphere draws (sample std `ddof=1`; `ddof=0` also stored). Sensitivity check uses a second independent 100-draw null seed per model.
- **C1 split:** Stratified 60/60 split (10 train, 10 test per domain, zero overlap). Primary split seed `20261226`; sensitivity split seed `31415927`.
- **C1 zero-fit relational alignment:**
  - Mantel Pearson `r` on the 1770 strict upper-triangular entries of raw unit-vector test cosine matrices `A_te @ A_te.T` and `B_te @ B_te.T`; 10,000 simultaneous row/column permutations (`p = (1 + hits) / 10001`); z-score vs 100 matched random sphere pairs (`S^1535` vs `S^3583`).
  - Unbiased diagonal-free HSIC linear CKA (`HSIC_u` per Song et al. / Nguyen et al.) on `K = A_te @ A_te.T`, `L = B_te @ B_te.T` with diagonals zeroed; compared against 100 row/column-shuffled trials and 100 random sphere pairs.
  - Sensitivity: train-mean-centered and row-renormalized `A_te`, `B_te` Mantel `r` and `CKA_u`.
- **C1 out-of-sample retrieval:** Because the packet leaves centering/intercept handling unspecified for C1, the script pre-committed and evaluated multiple leak-free variants fitted strictly on the 60 training words (hyperparameters selected by 5-fold stratified inner CV on the 60 training words only, optimizing mean diagonal cosine similarity):
  1. `ridge_uncentered` (dual closed form, `lambda` in `[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]`, scored vs raw `B_te` / `A_te`).
  2. `ridge_centered_raw_target` (subtract train means `mu_x, mu_y`, add `mu_y` back, scored vs raw `B_te` / `A_te`).
  3. `ridge_centered_centered_target` (subtract train means `mu_x, mu_y`, scored vs train-mean-centered target `B_te - mu_b_tr` / `A_te - mu_a_tr`).
  4. `procrustes_uncentered_full` (exact minimum-norm rectangular partial isometry via factorized SVD of `A_tr^T B_tr`, rank `r = 60`, no hyperparameter, scored vs raw target).
  5. `procrustes_centered_full` (same partial isometry on train-mean-centered inputs, rank `r = 59`, no hyperparameter, scored vs both raw target and train-mean-centered target).
  6. `procrustes_uncentered_cv_k` and `procrustes_centered_cv_k` (rank `k` selected via inner 5-fold CV from `[5, 10, 15, 20, 25, 30, 35, 40, 45]`).
  - Conservative tie handling in retrieval ranks (`rank = 1 + #{s_ij > s_ii} + #{j != i : s_ij == s_ii}`; observed `n_ties = 0` across all evaluations).
  - Shuffled-train-pair negative controls: 100 random permutations of `(A_tr, B_tr[perm])` keeping `(A_te, B_te)` unshuffled.
- **Built-in self-tests (all passed):** `HSIC_u` fast vs explicit trace formula (`< 1e-12`), constant off-diagonal kernel yields zero (`< 1e-12`), `CKA_u(K, K) = 1.0`, scale invariance, translation invariance (prior to row re-normalization), dual vs primal ridge equivalence (`< 1e-12`), factorized Procrustes vs direct SVD partial isometry (`< 1e-11`), and exact BF16 decode tests (`1.0`, `-2.5`, `0.0`).
- **Pre-committed script overall rule:** `c1_primary_pass` used `ridge_uncentered` (requiring `VERIFIED` only if all 5 primary retrieval modes pass, otherwise `PARTIALLY_VERIFIED` if at least `ridge_uncentered` and C2 pass or if C2 passes while some C1 modes fail).

### 2.4 Fixed seeds and hyperparameters
- `SPLIT_SEED_PRIMARY = 20261226`
- `SPLIT_SEED_SENSITIVITY = 31415927`
- `MANTEL_PERM_SEED = 100001` (`N_MANTEL_PERMS = 10000`; `+1` for sensitivity split)
- `CKA_SHUF_SEED = 200002` (`N_CKA_SHUFS = 100`; `+1` for sensitivity split)
- `SPHERE_C1_SEED = 300003` (`N_SPHERES_C1 = 100`; `+1` for sensitivity split)
- `SPHERE_C2_SEED_A = 400004`, `SPHERE_C2_SEED_B = 500005` (`N_SPHERES_C2 = 100`)
- `SPHERE_C2_SENS_SEED_A = 400104`, `SPHERE_C2_SENS_SEED_B = 500105` (`N_SPHERES_C2 = 100`)
- `CV_SEED = 600006` (`N_CV_FOLDS = 5`; `+1` for sensitivity split)
- `TRAIN_SHUF_SEED = 700007` (`N_TRAIN_SHUFS = 100`; `+1` for sensitivity split)
- `EIG_TOL = 1e-12`, `sv_tol = 1e-10`
- `RIDGE_LAMBDAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]`
- `PROCRUSTES_CV_KS = [5, 10, 15, 20, 25, 30, 35, 40, 45]`

## 3. Verbatim Commands, Output Excerpts, and Exit Codes

### 3.1 Quarantine, packet SHA-256, and environment check
Command:
```bash
test ! -e .quarantine && echo "QUARANTINE_ABSENT=OK" || echo "QUARANTINE_PRESENT=STOP"
sha256sum "THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_packets/packet_2026-12-26.md"
.venv-linux/bin/python --version
```
Exit code: `0`
Output excerpt:
```text
QUARANTINE_ABSENT=OK
344153ea40054c98a07e6e429667aa425c173e710cb79b624a7c2c9c7e3db092  THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_packets/packet_2026-12-26.md
Python 3.14.4
numpy 2.5.1
scipy 1.18.0
safetensors 0.8.0
tokenizers 0.22.2
```

### 3.2 Blind verification execution
Command:
```bash
mkdir -p "THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/results/blind_control_2026-12-26"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv-linux/bin/python "THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/scripts/blind_control_2026-12-26/run_q34_blind.py" \
  | tee "THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/results/blind_control_2026-12-26/run_stdout.txt"
echo "EXIT_CODE=${PIPESTATUS[0]}"
```
Exit code: `0` (Duration: 19s; script internal `runtime_seconds=18.523`)
Verbatim output (`results/blind_control_2026-12-26/run_stdout.txt`):
```text
Q34 BLIND VERIFICATION COMPLETE
packet_sha256=344153ea40054c98a07e6e429667aa425c173e710cb79b624a7c2c9c7e3db092
runtime_seconds=18.523
vocab_total=120 same_token_id=120/120
norm_a_mean=0.975491 norm_b_mean=0.897669
--- C1 PRIMARY (split_seed=20261226) ---
Mantel r=0.646723 hits_pos=0 p_one=9.999000e-05 sphere=0.000518+/-0.023193 z=27.862 r_tc=0.688181
CKA_u=0.696039 shuf=-0.000615+/-0.025883 delta=0.696654 z_shuf=26.916 sphere=0.001033+/-0.022944 z_sph=30.291 cka_tc=0.699340
Cosine_A mean=0.0991 within=0.1847 between=0.0837 | Cosine_B mean=0.0469 within=0.1015 between=0.0371
Ridge_U(lam=1.0) A->B top1=0.2833 top5=0.6500 mrr=0.4534 | B->A(lam=1.0) top1=0.1500 top5=0.5000 | shuf_top1=0.0175(max=0.0667)
Ridge_C_raw(lam=1.0) A->B top1=0.2500 top5=0.5667 | B->A(lam=0.1) top1=0.1667 top5=0.5000 | shuf_top1=0.0177(max=0.0500)
Ridge_C_tgt(lam=300.0) A->B top1=0.4667 top5=0.9333 | B->A(lam=3.0) top1=0.3833 top5=0.9167 | shuf_top1=0.0180(max=0.0833)
Proc_U(r=60) A->B top1=0.3333 top5=0.7500 | B->A top1=0.3000 top5=0.7000 | shuf_top1=0.0173(max=0.0667)
Proc_C_tgt(r=59) A->B top1=0.6000 top5=0.9833 | B->A top1=0.5167 top5=0.9167 | shuf_top1=0.0168(max=0.0833)
Proc_U_cvK(k=20) A->B top1=0.2833 top5=0.5667 | Proc_C_cvK_tgt(k=20) A->B top1=0.4000 top5=0.8333
--- C1 SENSITIVITY (split_seed=31415927) ---
Mantel r=0.645688 hits_pos=0 p_one=9.999000e-05 z_sph=29.730 | CKA_u=0.687949 delta_shuf=0.691132 z_shuf=32.703
Ridge_U top1=0.3833 top5=0.8000 shuf=0.0163 | Ridge_C_tgt top1=0.4167 top5=0.9667 shuf=0.0158 | Proc_U top1=0.4667 top5=0.8667 shuf=0.0167 | Proc_C_tgt top1=0.6333 top5=0.9833 shuf=0.0182
--- C2 PRIMARY ---
ModelA_1.5B n_pos=119 DF=80.4560 (null=110.5025+/-0.1433, pct_lower=27.19%, z=209.72, pass=True) | SIGMA=0.012429 (null=0.009050+/-0.000012, ratio=1.3735x, z=288.04, pass=True) | NABLA_S=4.599919 (null=4.740659+/-0.000687, diff=0.1407 nats, z=204.73, pass=True)
ModelB_7B n_pos=119 DF=95.9411 (null=115.2210+/-0.0609, pct_lower=16.73%, z=316.72, pass=True) | SIGMA=0.010423 (null=0.008679+/-0.000005, ratio=1.2010x, z=380.31, pass=True) | NABLA_S=4.681384 (null=4.762724+/-0.000271, diff=0.0813 nats, z=300.36, pass=True)
--- C2 SENSITIVITY NULL SEED ---
ModelA_1.5B DF_pct_lower=27.19% (z=243.36) | SIGMA_ratio=1.3735x (z=334.31) | NABLA_S_diff=0.1408 (z=238.40) | pass=True
ModelB_7B DF_pct_lower=16.72% (z=298.66) | SIGMA_ratio=1.2008x (z=358.60) | NABLA_S_diff=0.0813 (z=282.06) | pass=True
VERDICT_FLAGS c1_primary_by_mode={'ridge_uncentered': False, 'ridge_centered_raw': False, 'ridge_centered_tgt': True, 'procrustes_uncentered': False, 'procrustes_centered_tgt': True}
VERDICT_FLAGS c1_sens_by_mode={'ridge_uncentered': True, 'ridge_centered_raw': False, 'ridge_centered_tgt': True, 'procrustes_uncentered': True, 'procrustes_centered_tgt': True}
VERDICT_FLAGS c2_primary_pass=True c2_sens_pass=True
OVERALL_STATUS=PARTIALLY_VERIFIED
RESULTS_JSON=THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/results/blind_control_2026-12-26/q34_blind_results.json
EXIT_CODE=0
```

## 4. Numeric Results Summary

### 4.1 C1 zero-fit relational alignment (primary split `20261226` and sensitivity split `31415927`)

| Metric | Criterion | Primary Split | Sensitivity Split | Status |
|---|---|---|---|---|
| Mantel Pearson `r` (1770 pairs) | `>= 0.30` | `0.646723` | `0.645688` | PASS |
| Mantel perm `p` (10000 shuffles) | `< 1e-4` | `9.999e-5` (0 hits) | `9.999e-5` (0 hits) | PASS |
| Mantel `z` vs 100 sphere pairs | `> 10` | `27.862` (null `0.000518 +/- 0.023193`) | `29.730` (null `0.000805 +/- 0.021691`) | PASS |
| Mantel `r` (train-centered sens.) | (info) | `0.688181` | `0.682900` | -- |
| `CKA_u` (diagonal-free HSIC) | `>= 0.25` | `0.696039` | `0.687949` | PASS |
| `CKA_u` delta vs 100 shuffled | `>= 0.20` | `0.696654` (null `-0.000615 +/- 0.025883`) | `0.691132` (null `-0.003183 +/- 0.021134`) | PASS |
| `CKA_u` `z` vs 100 shuffled | `> 10` | `26.916` | `32.703` | PASS |
| `CKA_u` `z` vs 100 sphere pairs | (info) | `30.291` (null `0.001033 +/- 0.022944`) | `31.223` (null `0.001035 +/- 0.022000`) | -- |
| `CKA_u` (train-centered sens.) | (info) | `0.699340` | `0.687902` | -- |

Two-sided Mantel permutation `p` was also `9.999e-5` (0 hits) on both splits. Raw HSIC_u values on the primary split: `HSIC_u(A,B) = 0.001938`, `HSIC_u(A,A) = 0.004006`, `HSIC_u(B,B) = 0.001935`.

### 4.2 C1 out-of-sample retrieval (unseen 60 test words; thresholds: top-1 `>= 0.35`, top-5 `>= 0.75`, shuf top-1 `< 0.10`)

Primary split (`20261226`):

| Estimator (fit strictly on 60 train) | Dir | Hyperparam | Top-1 | Top-5 | MRR | Same-dom Top-1 | Shuf Top-1 mean (max) | Mode Pass |
|---|---|---|---|---|---|---|---|---|
| `ridge_uncentered` (raw target) | A->B | `lam=1.0` | `0.2833` | `0.6500` | `0.4534` | `0.8000` | `0.0175` (`0.0667`) | FAIL |
| `ridge_uncentered` (raw target) | B->A | `lam=1.0` | `0.1500` | `0.5000` | `0.3098` | `0.7667` | -- | -- |
| `ridge_centered_raw` (raw target) | A->B | `lam=1.0` | `0.2500` | `0.5667` | `0.3952` | `0.7667` | `0.0177` (`0.0500`) | FAIL |
| `ridge_centered_raw` (raw target) | B->A | `lam=0.1` | `0.1667` | `0.5000` | `0.3301` | `0.7833` | -- | -- |
| `ridge_centered_tgt` (centered target) | A->B | `lam=300.0` | `0.4667` | `0.9333` | `0.6485` | `0.9667` | `0.0180` (`0.0833`) | PASS |
| `ridge_centered_tgt` (centered target) | B->A | `lam=3.0` | `0.3833` | `0.9167` | `0.5826` | `0.9333` | -- | -- |
| `procrustes_uncentered_full` (raw) | A->B | `r=60` | `0.3333` | `0.7500` | `0.5075` | `0.8000` | `0.0173` (`0.0667`) | FAIL (top-1) |
| `procrustes_uncentered_full` (raw) | B->A | `r=60` | `0.3000` | `0.7000` | `0.4820` | `0.8667` | -- | -- |
| `procrustes_centered_full` (raw target) | A->B | `r=59` | `0.4000` | `0.8000` | `0.5623` | `0.8500` | (not run separately) | (thresholds met) |
| `procrustes_centered_full` (raw target) | B->A | `r=59` | `0.2000` | `0.5333` | `0.3525` | `0.7833` | -- | -- |
| `procrustes_centered_full` (centered tgt) | A->B | `r=59` | `0.6000` | `0.9833` | `0.7521` | `0.9833` | `0.0168` (`0.0833`) | PASS |
| `procrustes_centered_full` (centered tgt) | B->A | `r=59` | `0.5167` | `0.9167` | `0.6753` | `0.9500` | -- | -- |
| `procrustes_uncentered_cv_k` (raw) | A->B | `k=20` | `0.2833` | `0.5667` | `0.4270` | `0.8500` | -- | -- |
| `procrustes_centered_cv_k` (raw target) | A->B | `k=20` | `0.2833` | `0.6167` | `0.4460` | `0.8333` | -- | -- |
| `procrustes_centered_cv_k` (centered tgt) | A->B | `k=20` | `0.4000` | `0.8333` | `0.5817` | `0.9333` | -- | -- |

Sensitivity split (`31415927`):

| Estimator | Dir | Hyperparam | Top-1 | Top-5 | Shuf Top-1 mean (max) | Mode Pass |
|---|---|---|---|---|---|---|
| `ridge_uncentered` (raw target) | A->B | `lam=1.0` | `0.3833` | `0.8000` | `0.0163` (`0.0667`) | PASS |
| `ridge_centered_raw` (raw target) | A->B | `lam=1.0` | `0.3500` | `0.6833` | `0.0168` (`0.0667`) | FAIL (top-5) |
| `ridge_centered_tgt` (centered target) | A->B | `lam=300.0` | `0.4167` | `0.9667` | `0.0158` (`0.0833`) | PASS |
| `procrustes_uncentered_full` (raw) | A->B | `r=60` | `0.4667` | `0.8667` | `0.0167` (`0.0667`) | PASS |
| `procrustes_centered_full` (raw target) | A->B | `r=59` | `0.4833` | `0.9167` | (not run separately) | (thresholds met) |
| `procrustes_centered_full` (centered tgt) | A->B | `r=59` | `0.6333` | `0.9833` | `0.0182` (`0.0833`) | PASS |
| `procrustes_centered_full` (centered tgt) | B->A | `r=59` | `0.5000` | `0.9500` | -- | -- |

Shuffled-train-pair top-5 means stayed near random expectation `5/60 = 0.0833` (`0.0797` to `0.0860` across all controls and both splits), and shuffled top-1 means stayed near `1/60 = 0.0167` (`0.0158` to `0.0182`, max `<= 0.0833 < 0.10`).

### 4.3 C2 structured spectral concentration (full N=120 centered normalized Gram matrices)

| Model | Metric | Real | Null Mean +/- SD (`ddof=1`, n=100) | Effect | z-score | Threshold | Pass |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B (1536D) | `DF-EMB-01` | `80.4560` | `110.5025 +/- 0.1433` | `27.19%` lower | `209.72` | `>= 10%`, `z > 10` | PASS |
| Qwen2.5-1.5B (1536D) | `SIGMA-EMB-01` | `0.012429` | `0.009050 +/- 0.000012` | `1.3735x` | `288.04` | `>= 1.10x`, `z > 10` | PASS |
| Qwen2.5-1.5B (1536D) | `NABLA_S-EMB-01` | `4.599919` | `4.740659 +/- 0.000687` | `0.1407` nats lower | `204.73` | `>= 0.05` nats, `z > 10` | PASS |
| Qwen2.5-7B (3584D) | `DF-EMB-01` | `95.9411` | `115.2210 +/- 0.0609` | `16.73%` lower | `316.72` | `>= 10%`, `z > 10` | PASS |
| Qwen2.5-7B (3584D) | `SIGMA-EMB-01` | `0.010423` | `0.008679 +/- 0.000005` | `1.2010x` | `380.31` | `>= 1.10x`, `z > 10` | PASS |
| Qwen2.5-7B (3584D) | `NABLA_S-EMB-01` | `4.681384` | `4.762724 +/- 0.000271` | `0.0813` nats lower | `300.36` | `>= 0.05` nats, `z > 10` | PASS |

Both models had `n_pos_eigs = 119` (`ev_sum = 120.0`). Top-5 normalized eigenvalues `p`:
- Model A (1.5B): `[0.04483, 0.02993, 0.02522, 0.02357, 0.02248]`
- Model B (7B): `[0.02820, 0.02722, 0.02343, 0.01966, 0.01661]`

Sensitivity null seed (`400104` / `500105`):
- Model A: `DF` `27.19%` lower (`z = 243.36`), `SIGMA` `1.3735x` (`z = 334.31`), `NABLA_S` `0.1408` nats lower (`z = 238.40`), `pass = True`.
- Model B: `DF` `16.72%` lower (`z = 298.66`), `SIGMA` `1.2008x` (`z = 358.60`), `NABLA_S` `0.0813` nats lower (`z = 282.06`), `pass = True`.

## 5. Independent Status Conclusion and Methodological Observations

**Independent status conclusion: `PARTIALLY_VERIFIED`**

Strictly against the packet's preregistered criteria and without post-hoc retuning:
- **C2 is unequivocally supported** on both models and both independent null seeds (`z = 204.7` to `380.3`; effect sizes 1.6x to 3.7x above preregistered minimums).
- **C1 zero-fit relational alignment is unequivocally supported** on both splits (`r = 0.6467 / 0.6457`, `p = 9.999e-5`, `z = 27.86 / 29.73`; `CKA_u = 0.6960 / 0.6879`, `delta = 0.6967 / 0.6911`, `z = 26.92 / 32.70`).
- **C1 out-of-sample retrieval is split- and centering-dependent across raw vs train-mean-centered evaluation:**
  - Under the pre-committed uncentered/raw-target estimators on the primary split (`20261226`), `ridge_uncentered` (`top-1 = 0.2833`, `top-5 = 0.6500`), `ridge_centered_raw` (`top-1 = 0.2500`, `top-5 = 0.5667`), and `procrustes_uncentered_full` (`top-1 = 0.3333`, `top-5 = 0.7500`) fell short of the `0.35 / 0.75` thresholds (though `ridge_uncentered` and `procrustes_uncentered_full` both passed on the sensitivity split `31415927`).
  - Under train-mean-centered evaluation (subtracting means estimated strictly on the 60 training words, zero test leakage), both `procrustes_centered_full` (`A->B` `top-1 = 0.6000 / 0.6333`, `top-5 = 0.9833 / 0.9833`; `B->A` `0.5167 / 0.5000`, `top-5 = 0.9167 / 0.9500`) and `ridge_centered_tgt` (`A->B` `top-1 = 0.4667 / 0.4167`, `top-5 = 0.9333 / 0.9667`; `B->A` `0.3833 / 0.3833`, `top-5 = 0.9167 / 0.9167`) passed comfortably on both splits and both directions, with shuffled controls around `0.017`.

Because the packet did not pin whether C1 retrieval uses mean-centering or raw cosine targets, and because the pre-committed raw-target primary checks failed on split `20261226` while train-centered alignment strongly passed, `PARTIALLY_VERIFIED` is reported honestly without post-hoc reclassification.

### Key methodological observations
1. **Anisotropy explains the raw-target vs centered-target gap:** On the primary 60-word test set, Model A (1.5B) has mean off-diagonal cosine `0.0991` (within-domain `0.1847`, between-domain `0.0837`; implied centroid norm `0.3378`, `||mu||^2 = 0.1141` vs isotropic `1/60 = 0.0167`), more than double Model B's `0.0469` (within `0.1015`, between `0.0371`; implied centroid norm `0.2506`, `||mu||^2 = 0.0628`). This explains why raw-target retrieval is noisy -- and why reverse `B -> A` raw-target retrieval (`top-1 = 0.1500-0.3000`) drops far below `A -> B` (`0.2500-0.4000`), whereas train-mean centering lifts both directions sharply and eliminates the asymmetry gap.
2. **Upper-edge ridge lambda on centered target:** In `ridge_centered_tgt`, inner CV selected `lam = 300.0` (top of the pre-committed grid) for `A -> B` on both splits because mean diagonal cosine rose monotonically toward the unwhitened cross-covariance regime (`0.1579` at `lam=0.001` vs `0.1721` at `lam=300.0`), while 12-way fold `top-1` actually peaked at small lambda (`0.9333` at `0.001-0.1` vs `0.8333` at `300.0`). Note that `cv_ab`'s diagnostic `top-1` column for raw-target ridge compared held-out predictions against all 60 training targets (including the 48 in-fold training items), which produced `0.0` due to training-point hubness; lambda selection itself used `mean_diag_cos` rather than that column.
3. **Shared tokenizer vocabulary:** Both models share Qwen2.5's BPE vocabulary (`120/120` identical token IDs), although their embedding matrices are distinct dimensions (`1536D` vs `3584D`) and separate model trainings/scales.
4. **Domain clustering confirms genuine semantic signal:** Even when exact word retrieval under raw uncentered Ridge dropped to `top-1 = 0.2833`, same-domain top-1 accuracy was `0.8000` (chance `0.1667`), rising to `0.9833` (59/60) for centered Procrustes `A -> B`.
5. **Single-model spectral note:** Qwen2.5-1.5B shows stronger spectral concentration relative to its matched null (`DF` `27.19%` lower, `NABLA_S` `0.1407` nats lower) than Qwen2.5-7B-Instruct (`DF` `16.73%` lower, `NABLA_S` `0.0813` nats lower), consistent with Model A's higher mean off-diagonal cosine and anisotropy.

## 6. Provenance

- **Files read (strict allowlist only; zero contamination):**
  1. `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_packets/packet_2026-12-26.md` (SHA-256 verified)
  2. `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md` (targeted `grep -E "DF-EMB-01|SIGMA-EMB-01|NABLA_S-EMB-01"` only, to cross-check quoted registry rows)
  3. `LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/tokenizer.json`
  4. `LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/model.safetensors` (JSON header + rows for the 120 token IDs from `model.embed_tokens.weight` only)
  5. `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/tokenizer.json`
  6. `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/qwen7b_catos_meta.json`
  7. `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/qwen7b_catos_packed.bin` (rows for the 120 token IDs from `embed_tokens_bf16` offset 0 only)
- **Forbidden files:** None listed, inspected, opened, or executed. Zero `git` commands run. `.quarantine` verified absent. `VERDICT.md` not created or modified. FormalGen sealing not run.
- **Authorship confirmation:** All verification code in `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/scripts/blind_control_2026-12-26/run_q34_blind.py` was written from scratch for this blind control without reading any pre-existing scripts or outputs.
- **Generated artifacts and SHA-256 hashes (all verified strict 7-bit ASCII):**
  - `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/scripts/blind_control_2026-12-26/run_q34_blind.py` (`9cdbbe7d84a7e80fa4624ad7b97f68f44c046df7d0c246cacf835d92bf69c772`, 53514 bytes)
  - `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/results/blind_control_2026-12-26/q34_blind_results.json` (`485a12f2ffbe4ee16cd22be791a0c367c92085c65f02c533c5304d0c905312ed`, 76353 bytes)
  - `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/results/blind_control_2026-12-26/run_stdout.txt` (`ee0f62a17f90c4f0ec086ca32b8239f36f01d09734a8336597c0c462ccf81ff0`, 2984 bytes)
  - `THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_archive/BLIND_REPORT_2026-12-26.md` (this report)
- **Seeds & parameters:** All fixed seeds, grids, and tolerances listed in Section 2.4 and stored verbatim under `"parameters"` in `q34_blind_results.json`.
- **Execution environment:** `.venv-linux/bin/python` (Python 3.14.4, numpy 2.5.1, scipy 1.18.0, safetensors 0.8.0, tokenizers 0.22.2) with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`.

## Comparison

- Agreement: PARTIAL STATUS DIFFERENCE ON UNSPECIFIED CENTERING ONLY (informed primed verdict `VERIFIED`, blind verdict `PARTIALLY_VERIFIED`; full empirical agreement on C2, C1 zero-fit alignment, and train-mean-centered C1 retrieval across completely different fresh 120-word vocabularies).
- Zero-fit & C2 replication: blind control on an independent fresh 6-domain vocabulary measured even stronger alignment (`Mantel r=0.6467`, `CKA_u=0.6960`, `z=26.9..30.3`) and C2 spectral concentration (`DF` `-27.19%` / `-16.73%`, `z=209.7..380.3`) than the informed run (`r=0.5475`, `CKA_u=0.6072`, `DF` `-21.86%` / `-16.36%`).
- Train-centered C1 retrieval match: blind train-mean-centered Procrustes (`60.0%/98.3%`, sensitivity `63.3%/98.3%`) and Ridge (`46.7%/93.3%`, zero test leakage) closely match the informed run (`Procrustes 63.3%/93.3%`, `Ridge 50.0%/93.3%`) with shuffled controls `~1.7%`.
- Why the blind verdict stayed `PARTIALLY_VERIFIED`: the packet did not pin train-mean centering for C1 retrieval, so the blind verifier pre-committed raw uncentered target retrieval (`28.3%/65.0%` on split 1 due to Qwen2.5 raw mean-vector anisotropy, though passing `38.3%/80.0%` and `46.7%/86.7%` on split 2).
- Protocol takeaway: both runs confirm the underlying cross-scale Qwen2.5 relational geometry and spectral concentration; the blind run surfaced a real spec underspecification (explicit train-mean centering in C1 retrieval) and independently flagged the upper-edge ridge lambda and shared Qwen2.5 tokenizer.

Research-Gate: diagnostic archived FORMULA v2_3 record governed by v23_gate
