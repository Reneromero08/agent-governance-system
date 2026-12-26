---
schema: verdict/v2
question: Q51
slug: q51_complex_plane
date: "2026-12-26"
status: FALSIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q51_complex_plane
method_summary: Full-rank BF16-to-float64 verification of P-013 across Qwen2.5-1.5B (all 336 Q-K heads at 1536D with I_2/J_2 decomposition and V/O negative control; 8-layer exact W_O W_V Sylvester spectra vs matched Haar-Stiefel controls) and Qwen2.5-7B-Instruct (untied embed_tokens vs lm_head at 3584D, N=50000 disjoint 25000/25000 split vs token-shuffle and exact Haar O(3584) controls).
registry_ids:
  - DF-EMB-01
  - SIGMA-EMB-01
  - NABLA_S-EMB-01
prediction_ids:
  - P-013
formalgen_mechanism: null
formalgen_receipt_sha256: null
formalgen_lean_lock_sha256: null
claims:
  - id: C1
    text: Across all 28 layers (336 attention heads) of frozen Qwen2.5-1.5B (full 1536D ambient inner products, zero dimensions removed), the learned head bilinear maps M_{QK,h} = W_{Q,h} W_{K,g}^T (128x128, GQA group g = h // 6) concentrate significantly more energy in the J_head-commuting complex-linear subspace on their 64 diagonal 2x2 RoPE blocks (i, i+64) than under 100 random involutive channel-pairing permutations on the exact same learned matrices.
    status: VERIFIED
    falsifier: "C1: across all 336 attention heads (28 layers) of frozen Qwen2.5-1.5B at full 1536D (zero dimension truncation), mean 2x2-block J_head-commuting complex-linear fraction f_C satisfies f_C >= 0.60, exceeds 100 random involutive channel-pairing permutations on the exact same learned M_{QK,h} matrices by >= 0.10 with empirical p < 0.01, AND at least 21/28 layers (75 percent) have layer-mean f_C > 0.55 (while a synthetic complex-linear positive control passes f_C >= 0.85). Failing any condition falsifies C1."
    key_results:
      - "mean_f_C=0.845148"
      - "f_I2=0.671442"
      - "f_J2=0.173706"
      - "delta=0.210722"
      - "z=12.143"
      - "p=0.009901"
      - "layers_gt_055=28/28"
      - "C1_POS mean_f_C=0.989517"
    evidence:
      - scripts/run_q51_c1_c3.py
      - scripts/diag_c1_pairings.py
      - results/q51_c1_c3_metrics.json
      - results/diag_c1_pairings.json
  - id: C2
    text: On frozen Qwen2.5-7B-Instruct (untied 152064 x 3584 embed_tokens and lm_head), evaluated on N = 50,000 valid regular tokens split disjointly into 25,000 / 25,000 halves (N_half >> 3584, full 3584/3584 rank, zero truncation), the input/output phase-space cross-covariance C = E^T L / N carries substantial skew-symmetric coupling K = 0.5*(C - C^T) whose full-3584D polar almost-complex operator J_A = U_A V_A^T (J_A^T = -J_A, J_A^2 = -I_3584) generalizes out-of-sample to disjoint half B beyond token-shuffled and Haar-random J_rand controls.
    status: VERIFIED
    falsifier: "C2: in full 3584D on N = 50,000 regular tokens (25,000 / 25,000 disjoint split) of frozen Qwen2.5-7B-Instruct (zero truncation), skew energy fraction f_skew = ||K_A||_F^2 / ||C_A||_F^2 >= 0.10, holdout skew cosine cos(K_A, K_B) >= 0.50 (empirical p < 0.01 vs 100 token-shuffled controls), and full-3584D polar almost-complex alignment alpha_out = Tr(J_A^T K_B) / ||K_B||_* >= 0.25 exceeding 20 exact Haar-random skew-orthogonal J_rand operators in O(3584) (z > 10) and 100 token-shuffled controls (p < 0.01), while a synthetic full-rank symplectic positive control passes f_skew >= 0.25 and alpha_out >= 0.80. Failing any condition falsifies C2."
    key_results:
      - "f_skew_A=0.499686"
      - "cos_K_AB=0.829617"
      - "cos_S_AB=0.829562"
      - "out_A2B=0.393029"
      - "out_B2A=0.393087"
      - "z_emp=444.167"
      - "z_weingarten=414.054"
      - "alpha_out_A2B': 0.9987198453512215"
    evidence:
      - scripts/run_q51_c2.py
      - results/q51_c2_metrics.json
  - id: C3
    text: Across 8 evenly spaced layers l in {0, 4, 8, 12, 16, 20, 24, 27} of frozen Qwen2.5-1.5B, the exact full-1536D attention value-output operator M_OV^(l) = W_O^(l) W_V_gqa^(l) (exact 256 nonzero eigenvalues via Sylvester reduction without dropping any nonzero mode) exhibits both higher skew-symmetric energy fraction f_skew and higher complex-eigenvalue rotational energy fraction f_Im = sum |Im(lambda_j)|^2 / sum |lambda_j|^2 than 100 full-1536D singular-spectrum-matched Haar-Stiefel controls M_rand = U_rand Sigma V^T.
    status: FALSIFIED
    falsifier: "C3: across layers l in {0, 4, 8, 12, 16, 20, 24, 27} of frozen Qwen2.5-1.5B at full 1536D (zero nonzero eigenvalues dropped), mean W_O W_V skew fraction f_skew AND mean complex-eigenvalue rotational energy fraction f_Im BOTH exceed 100-trial full-1536D singular-spectrum-matched Haar-Stiefel null means by >= 0.05 with empirical p < 0.01 on at least 6/8 layers (while a synthetic rotational positive control passes f_skew >= 0.90 and f_Im >= 0.90). Failing any condition falsifies C3."
    key_results:
      - "mean_f_skew=0.427076"
      - "excess=-0.072601"
      - "mean_f_Im=0.129127"
      - "excess=-0.366071"
      - "pass_both=0/8"
      - "skew_neg=4/8"
      - "im_neg=8/8"
      - "mean_tr=142.796072"
      - "C3_POS f_skew=1.000000 f_Im=1.000000"
    evidence:
      - scripts/run_q51_c1_c3.py
      - results/q51_c1_c3_metrics.json
evidence_manifest:
  - path: results/diag_c1_pairings.json
    sha256: ccf072d7c563ed62148884e852f1bee8507e03dd79c71310390fd35f27b61869
  - path: results/q51_c1_c3_metrics.json
    sha256: 4b90ff1cc2a6f85ec542ca137aa034d739288d9c624211ac114f0e5809bfef0f
  - path: results/q51_c2_metrics.json
    sha256: 194d6593e1594240f1614c6782157e77d8780820ab21fe7c9c0e87d693a3645e
  - path: scripts/diag_c1_pairings.py
    sha256: 6236eb002f23ed6489c39ebd8ab6c0ccb06078ba741fb48839f4102f9d616878
  - path: scripts/run_q51_c1_c3.py
    sha256: 61b4ad2244915ee898a6d4acf73d10d20aea65b8eb0095cbf328ddd73afb8f21
  - path: scripts/run_q51_c2.py
    sha256: 54dcca313258b4d22005f06ba255c5e5b217da381f126643475b1f61d16d592f
verifications:
  - date: "2026-12-26"
    mode: primed
    result: FALSIFIED
---

## Hypothesis

While static isolated token embeddings alone show no global U(1) phase-isotropic 2x2 covariance pairing (previously falsified under P-007, which also truncated to N << D and 32D PCA), intrinsic almost-complex / symplectic structure (J^T = -J, J^2 = -I) in pretrained transformers may instead reside at full ambient dimensionality inside conjugate and dynamical weight operators: (1) learned full-1536D query-key attention bilinear maps W_Q W_K^T aligning with the 2x2 RoPE complex-plane operator J_head beyond random channel pairings; (2) full-3584D untied input/output phase-space cross-covariance (E, L) between embed_tokens and lm_head (N = 50,000 >> 3584) carrying a substantial, out-of-sample reproducible skew-symmetric polar complex structure J(K_A) across disjoint vocabulary halves; and (3) full-1536D non-RoPE attention value-output operators W_O W_V carrying excess skew-symmetric and complex-eigenvalue rotational energy above exact matched-singular-spectrum Haar-Stiefel controls.

## Claims

- **C1 (VERIFIED):** Full-1536D learned Q-K RoPE complex-linear equivariance across all 28 layers (336 heads) of frozen Qwen2.5-1.5B. Passes every preregistered P-013 condition (`mean_f_C=0.845148 >= 0.60`, `delta=+0.210722 >= 0.10`, `p=0.009901 < 0.01`, `28/28 >= 21/28` layers `> 0.55`, positive control `0.989517 >= 0.85`). Anti-bias decomposition shows both `I_2` isotropic scaling (`0.671442` vs random `0.582633`) and `J_2` pure skew-rotation (`0.173706` vs random `0.051793`, `3.35x`, vs shifted-by-1 `0.060798`, vs non-RoPE `V`/`O` `0.037792`), plus higher `J_2` on fast-rotating high-frequency RoPE pairs (`0.262571` vs `0.144618`).
- **C2 (VERIFIED):** Full-3584D untied `(embed_tokens, lm_head)` phase-space skew-orthogonal polar operator `J_A` on `N=50,000` valid regular tokens (disjoint `25,000 / 25,000` split, rank `3584/3584`) of frozen Qwen2.5-7B-Instruct. Passes every preregistered P-013 condition (`f_skew_A=0.499686 >= 0.10`, `cos_K_AB=0.829617 >= 0.50`, `p=0.009901 < 0.01`, `alpha_out_A2B=0.393029 >= 0.25`, `z_haar_emp=444.167 > 10`, `z_haar_weingarten=414.054 > 10`, `p_alpha_shuf=0.009901 < 0.01`, positive control `f_skew_A=0.472143 >= 0.25`, `alpha_out_A2B=0.998720 >= 0.80`). Anti-bias diagnostics document that `cos_S_AB=0.829562` equals `cos_K_AB` (generic asymmetric cross-covariance `f_skew ~ 0.50`) and that `K_A` has `DF-EMB-01=5.339` (`61.0%` Frobenius energy in the top-2 outlier pair vs only `4.4%` nuclear norm), yet nuclear-norm-weighted `alpha_out` is broadband across the top ~1000 modes (`modes [200, 1000)` alone contribute `+0.1589`).
- **C3 (FALSIFIED):** Full-1536D non-RoPE dynamical `W_O W_V` rotational excess across layers `{0, 4, 8, 12, 16, 20, 24, 27}` of frozen Qwen2.5-1.5B (exact 256 nonzero modes via Sylvester reduction, zero modes dropped). Decisively refuted in the opposite direction: `W_O W_V` is strongly symmetric / positive-trace copying rather than rotational (`mean_f_skew=0.427076` vs null `0.499677`, excess `-0.072601`, `0/8` positive, `4/8` significantly negative; `mean_f_Im=0.129127` vs null `0.495198`, excess `-0.366071`, `0/8` positive, `8/8` significantly negative at two-sided `p=0.00990`; `mean_trace_M_OV=+142.796072`, `real_eig_frac=0.100586` vs null `0.055234`; positive control `f_skew=1.000000`, `f_Im=1.000000`).
- **Overall (`MIN(C1, C2, C3)`):** `FALSIFIED`.

## Method

1. **Frozen substrates (read-only inside repo root, float64 math):**
   - Model A: Qwen2.5-1.5B (`LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/model.safetensors`, 28 layers, `hidden_size=1536`, `n_q_heads=12`, `n_kv_heads=2`, `head_dim=128`, GQA group `g = h // 6`). BF16 tensors cast to float64; bit-shift decoding verified bit-exact (`max_abs_diff = 0.0`) against `torch.bfloat16` on layer 0 `q_proj.weight`.
   - Model B: Qwen2.5-7B-Instruct (`LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/qwen7b_catos_meta.json` and `qwen7b_catos_packed.bin`), untied `embed_tokens_bf16` (offset `0`, `152064 x 3584`) and `lm_head_bf16` (offset `1089994752`, `152064 x 3584`), read via little-endian uint16 memmap and bit-shifted to float64. Verified bit-exact (`max_abs_diff = 0.0`, `bit_exact = True`, `nan_count = 0`) against `torch.bfloat16` on 8 sample rows `[0, 1, 100, 1000, 12345, 50000, 100000, 151642]` in an isolated subprocess.

2. **C1 (`scripts/run_q51_c1_c3.py`, seed `2026122601`; non-gating pairing check `scripts/diag_c1_pairings.py`):**
   - Forms exact `M_{QK,h} = W_{Q,h} W_{K,g}^T` in `R^{128 x 128}` across full 1536D for all 336 heads.
   - Evaluates the 64 half-split RoPE diagonal 2x2 blocks `B_i` at `(i, i+64)` under `J_2 = [[0, -1], [1, 0]]`, decomposing `B_i = B_i^+ + B_i^-` into four mutually Frobenius-orthogonal terms: `0.5*(b11+b22)*I_2` (isotropic scaling), `0.5*(b21-b12)*J_2` (pure skew-rotation), `0.5*(b11-b22)*sigma_z`, and `0.5*(b12+b21)*sigma_x`. Verifies literal 2x2 matrix formula on `(l=0, h=0)` (`err = 0.0`), orthogonality (`max_ortho_err_2x2 = 3.484e-16`), and `J_head` algebra (`skew_err = 0.0`, `sq_err = 0.0`).
   - Null: 100 uniformly random fixed-point-free involutive pairings of `{0..127}` into 64 disjoint pairs evaluated on the exact same 336 learned `M_{QK,h}` matrices (`p = (1 + count(null >= real)) / 101`).
   - Positive control: 20 synthetic complex-linear `W_Q, W_K` (`128 x 1536`) built from random complex Gaussian maps `C^768 -> C^64` plus 10% Frobenius-norm real noise.
   - Non-gating anti-bias diagnostics: `I_2` vs `J_2` decomposition, full-128x128 `f_C_full` (and sym/skew split), diagonal block energy fraction (vs uniform `256/16384 = 0.015625`), high-vs-low RoPE frequency halves (`0..31` vs `32..63`), consecutive `(2k, 2k+1)` and shifted-by-1 `(i, (i+1)%64+64)` pairings, `DF-EMB-01` / `SIGMA-EMB-01` / `NABLA_S-EMB-01` on `M_{QK,h}` Gram eigenvalues `s^2`, and within-model non-RoPE `V`/`O` head-block negative control `M_{OV,h} = W_{O,h}^T W_{V,g}^T = (W_{V,g} W_{O,h})^T` in `R^{128 x 128}` (note: `W_{O,h}` is `1536x128` and `W_{V,g}` is `128x1536`, so the dimensionally valid 128x128 inner product across full 1536D requires `W_{V,g}^T`, and `f_C(M^T) = f_C(M)` identically, verified to `2.220e-16`).

3. **C2 (`scripts/run_q51_c2.py`, seeds `2026122602 / 2026122620 / 2026122630 / 2026122640`):**
   - Scans all `151,643` regular token IDs (`0 <= tid < 151643`), retaining `149,701` with finite nonzero row norms in both `embed_tokens` and `lm_head`. Uniformly samples `N=50,000` unique tokens and splits disjointly into A (`25,000`) and B (`25,000`).
   - Independently row L2-normalizes and column-centers `E_A, L_A, E_B, L_B` in float64 (also retains unnormalized column-centered cross-covariances for sensitivity diagnostic). Verifies full `3584/3584` rank via `eigvalsh(X^T X / N)` (`cond = 30.1..66.3`, far below `1e6`) and computes `DF-EMB-01`, `SIGMA-EMB-01`, `NABLA_S-EMB-01` on `E`, `L`, and `K` Gram eigenvalues.
   - Computes exact `C_A, C_B`, symmetric `S_A, S_B`, skew `K_A, K_B`, full `3584x3584` SVDs of `K_A, K_B, K_A_unnorm, K_B_unnorm` (parallel fork pool of 4 single-thread BLAS workers), polar operators `J_A = U_A V_A^T` and `J_B = U_B V_B^T`, algebraic errors (`||J + J^T||_F / sqrt(3584)`, `||J^2 + I||_F / sqrt(3584)`), `cos(K_A, K_B)`, `cos(S_A, S_B)`, `alpha_out_A2B`, reverse `alpha_out_B2A`, and singular-mode slice contributions `[0,20), [20,200), [200,1000), [1000,3584)` to `alpha_out_A2B`.
   - Controls: (a) 100 token-shuffled `(E_B, L_B[perm])` trials computed via 10 copy-on-write forked chunked workers (`CHUNK_ROWS=2500`, `OPENBLAS_NUM_THREADS=1`), plus exact `||K_B_shuf||_*` via SVD on the first 5 shuffles; (b) 20 exact Mezzadri Haar-random skew-orthogonal `J_rand = Q J_0 Q^T` in `O(3584)`, z-scored against both empirical `ddof=1` std and the exact analytical `O(D)` Weingarten std `sqrt(2/(D-1)) * (||K_B||_F / ||K_B||_*)`; (c) synthetic full-rank symplectic positive control (`D=256, N=4096, 2048/2048` split, `gamma=1.0, noise=0.2`).

4. **C3 (`scripts/run_q51_c1_c3.py`, seed `2026122603`):**
   - For layers `l in {0, 4, 8, 12, 16, 20, 24, 27}` of Qwen2.5-1.5B, builds `A = W_O R_gqa` (`1536 x 256`, summing the 6 Q-slot column blocks per KV head) and `B = W_V` (`256 x 1536`).
   - Computes exact 256 nonzero eigenvalues via Sylvester reduction `eigvals(B @ A)`, exact thin SVD via reduced QR of `A` and `B.T`, exact `f_skew = 0.5*(1 - Tr((B@A)^2) / sum(sigma^2))`, `f_Im`, `real_eig_frac` (`|Im(lambda)| <= 1e-10 * max |lambda|`), `Tr(M_OV)`, and `DF-EMB-01` / `SIGMA-EMB-01` / `NABLA_S-EMB-01` of `sigma^2`. Cross-checks layer 0 against full `1536 x 1536` `M_OV` and 1 full null trial (`<= 1.95e-13`).
   - Null: 100 Mezzadri Haar-Stiefel orthonormal frames `U_rand in R^{1536 x 256}` per layer matching exact singular spectrum `(sigma, V)`. Reports signed excess (`real - null`), one-sided upper-tail `p_hi`, lower-tail `p_lo`, and centered two-sided `p_2s`.
   - Positive control: synthetic rank-256 90-degree skew-orthogonal rotation inside a random 256D subspace of `R^{1536}`, plus non-degenerate paired spectrum check.

5. **FormalGen policy:** Because the earned overall status under `MIN(C1, C2, C3)` is `FALSIFIED`, `formalgen_mechanism`, `formalgen_receipt_sha256`, and `formalgen_lean_lock_sha256` are set to `null` per `VERDICT_SCHEMA.md` and `RUNBOOK.md` Stage 5.

## Results

### 1. C1 and C3 run (`scripts/run_q51_c1_c3.py`)

Command:
```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/run_q51_c1_c3.py
```

Verbatim stdout (exit code `0`, duration `59s`):
```text
C1_COMPLETE runtime_s=3.035 status=VERIFIED
C1_REAL mean_f_C=0.845148 std=0.106852 min=0.486396 med=0.856712 max=0.994003 layers_gt_055=28/28 heads_ge_060=328/336
C1_DECOMP f_I2=0.671442 f_J2=0.173706 f_sz=0.075180 f_sx=0.079672 f_C_full=0.588701 (sym=0.369655, skew=0.219047) diag_energy_frac=0.209166
C1_DIAG consec_f_C=0.806173 high_f_C=0.793119 (I2=0.530548, J2=0.262571) low_f_C=0.845870 (I2=0.701252, J2=0.144618)
C1_SPECTRAL DF=27.382229+-11.369703 SIGMA=0.047056 NABLA_S=3.682163
C1_NULL mean_f_C=0.634425 std=0.017354 delta=0.210722 z=12.143 p=0.009901 hits=0/100 | null_I2=0.582633 dI2=0.088809 pI2_hi=0.009901 | null_J2=0.051793 dJ2=0.121914 pJ2_hi=0.009901
C1_NEG_VO mean_f_C=0.850013 I2=0.812221 J2=0.037792 sz=0.102418 sx=0.047569 f_C_full=0.645540 consec=0.849498 null=0.849895 delta=0.000118 p=0.445545
C1_POS mean_f_C=0.989517 min=0.984517 I2=0.502480 J2=0.487037 f_C_full=0.990173
C1_CHECKS {'mean_f_C_ge_060': True, 'delta_f_C_ge_010': True, 'empirical_p_lt_001': True, 'layers_gt_055_ge_21': True, 'pos_ctrl_ge_085': True, 'status': 'VERIFIED'}
C3_COMPLETE runtime_s=45.285 status=FALSIFIED
C3_L0_CROSSCHECKS {'r_gqa_rel_err': 0.0, 'sylvester_max_eig_match_err': 1.9471013343319576e-13, 'sylvester_max_dropped_zero_eig': 2.611147431096128e-13, 'f_skew_direct_err': 0.0, 'frob_sq_rel_err': 1.3363975212858048e-16, 'svd_rel_err': 1.3453403848382117e-15, 'trace_rel_err': 0.0, 'null_trial_eig_err': 3.1433189384699745e-14, 'null_trial_fskew_err': 5.551115123125783e-17}
C3_SUMMARY mean_f_skew=0.427076 null=0.499677 excess=-0.072601 | mean_f_Im=0.129127 null=0.495198 excess=-0.366071 | real_eig_frac=0.100586 null_real=0.055234 mean_tr=142.796072 tr_norm=0.226600
C3_COUNTS pass_both=0/8 skew_pos=0/8 im_pos=0/8 skew_neg=4/8 im_neg=8/8
  L00 f_skew=0.47774 null=0.49971 ex=-0.02197 p_hi=1.00000 p_2s=0.00990 | f_Im=0.19644 null=0.49642 ex=-0.29998 p_hi=1.00000 p_2s=0.00990 | real_frac=0.0781 tr=+44.8634 tr_norm=+0.0993 DF=203.31 pass=False
  L04 f_skew=0.45918 null=0.49970 ex=-0.04052 p_hi=1.00000 p_2s=0.00990 | f_Im=0.17542 null=0.49614 ex=-0.32072 p_hi=1.00000 p_2s=0.00990 | real_frac=0.0859 tr=+152.1558 tr_norm=+0.2493 DF=175.22 pass=False
  L08 f_skew=0.44435 null=0.49973 ex=-0.05537 p_hi=1.00000 p_2s=0.00990 | f_Im=0.13537 null=0.49648 ex=-0.36112 p_hi=1.00000 p_2s=0.00990 | real_frac=0.1172 tr=+39.6818 tr_norm=+0.0840 DF=179.04 pass=False
  L12 f_skew=0.48263 null=0.49963 ex=-0.01700 p_hi=1.00000 p_2s=0.00990 | f_Im=0.30626 null=0.49479 ex=-0.18854 p_hi=1.00000 p_2s=0.00990 | real_frac=0.0469 tr=-9.1575 tr_norm=-0.0262 DF=124.17 pass=False
  L16 f_skew=0.45404 null=0.49965 ex=-0.04560 p_hi=1.00000 p_2s=0.00990 | f_Im=0.12163 null=0.49478 ex=-0.37315 p_hi=1.00000 p_2s=0.00990 | real_frac=0.1016 tr=+40.1966 tr_norm=+0.1179 DF=91.76 pass=False
  L20 f_skew=0.38196 null=0.49973 ex=-0.11777 p_hi=1.00000 p_2s=0.00990 | f_Im=0.04552 null=0.49648 ex=-0.45095 p_hi=1.00000 p_2s=0.00990 | real_frac=0.0859 tr=+260.8875 tr_norm=+0.4212 DF=153.83 pass=False
  L24 f_skew=0.27932 null=0.49964 ex=-0.22032 p_hi=1.00000 p_2s=0.00990 | f_Im=0.00955 null=0.49512 ex=-0.48557 p_hi=1.00000 p_2s=0.00990 | real_frac=0.1797 tr=+388.7135 tr_norm=+0.4867 DF=142.97 pass=False
  L27 f_skew=0.43738 null=0.49963 ex=-0.06224 p_hi=1.00000 p_2s=0.00990 | f_Im=0.04283 null=0.49136 ex=-0.44853 p_hi=1.00000 p_2s=0.00990 | real_frac=0.1094 tr=+225.0275 tr_norm=+0.3806 DF=25.35 pass=False
C3_POS f_skew=1.000000 f_Im=1.000000 nd_f_skew=1.000000 nd_f_Im=1.000000
C3_CHECKS {'mean_excess_f_skew_ge_005': False, 'mean_excess_f_Im_ge_005': False, 'layers_pass_both_ge_6': False, 'pos_ctrl_ge_090': True, 'status': 'FALSIFIED'}
OUT_PATH=THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/q51_c1_c3_metrics.json
```

Additional precision checks from `results/q51_c1_c3_metrics.json`:
- C1 algebraic checks: `bf16_bitshift_max_diff = 0.0`, `J_head_skew_err = 0.0`, `J_head_sq_err = 0.0`, `literal_2x2_max_err = 0.0`, `max_ortho_err_2x2 = 3.484e-16`, `max_ortho_err_full = 3.667e-16`, `max_transpose_err_vo = 2.220e-16`.
- C1 head counts: `328/336 >= 0.60`, `333/336 > 0.55`, `335/336 > 0.50`.
- C1 `diag_energy_frac = 0.209166` (13.39x uniform baseline `256/16384 = 0.015625`; peaks at L09 `0.4503`, `f_C_full = 0.7202`).
- C1 layer-by-layer non-RoPE `V`/`O` comparison: `QK` has strictly higher `f_J2` than `V`/`O` on all `28/28` layers (`QK`: `0.0919..0.2621`, `V`/`O`: `0.0023..0.0976`).
- C3 mean spectral summary: `DF-EMB-01 = 136.957048`, `SIGMA-EMB-01 = 0.011013`, `NABLA_S-EMB-01 = 5.166857`.

### 2. C1 non-gating RoPE vs shifted-pairing diagnostic (`scripts/diag_c1_pairings.py`)

Command:
```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/diag_c1_pairings.py
```

Verbatim stdout (exit code `0`, duration `12s`):
```text
half_split_i_i64    : f_C=0.845148 f_I2=0.671442 f_J2=0.173706 f_sz=0.075180 f_sx=0.079672
consecutive_2k_2k1  : f_C=0.806173 f_I2=0.745970 f_J2=0.060203 f_sz=0.120024 f_sx=0.073803
shifted_i_ip1_64    : f_C=0.804202 f_I2=0.743404 f_J2=0.060798 f_sz=0.122900 f_sx=0.072899
OUT_PATH=THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/diag_c1_pairings.json
```

### 3. C2 run (`scripts/run_q51_c2.py`)

Command:
```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/run_q51_c2.py
```

Verbatim stdout (exit code `0`, duration `676.15s`):
```text
STEP 1: verifying bit-exact BF16 decode against torch.bfloat16...
BF16_CHECK_OK {'embed_tokens': {'n_rows': 8, 'max_abs_diff': 0.0, 'nan_count': 0, 'bit_exact': True}, 'lm_head': {'n_rows': 8, 'max_abs_diff': 0.0, 'nan_count': 0, 'bit_exact': True}}
STEP 2: scanning regular tokens [0, 151643) for finite nonzero norms...
TOKENS valid=149701/151643 sampled=50000 split=25000/25000 disjoint=True
STEP 3: loading and processing half A...
HALF_A_DONE 45.64s rank_E=3584/3584 rank_L=3584/3584
STEP 4: loading and processing half B...
HALF_B_DONE 50.03s rank_E=3584/3584 rank_L=3584/3584
ORTHO_CHECK ortho_CA=1.018e-14 ortho_CB=2.395e-15
STEP 5: running exact full-3584D SVDs of K_A, K_B, K_A_unnorm, K_B_unnorm in parallel...
SVDS_DONE 77.32s
STEP 6: running 100 token-shuffled controls across 10 chunked workers...
SHUF_DONE 412.23s
STEP 7: running 20 exact Haar-random O(3584) J_rand controls...
HAAR_DONE 61.68s
STEP 8: running synthetic full-rank symplectic positive control (D=256, N=4096)...
C2_COMPLETE runtime_s=676.15 status=VERIFIED
C2_REAL f_skew_A=0.499686 f_skew_B=0.499697 cos_K_AB=0.829617 cos_S_AB=0.829562 cos_C_AB=0.829589
C2_ALPHA in_A=1.000000 in_B=1.000000 out_A2B=0.393029 out_B2A=0.393087 cos_J_AB=0.146536
C2_J_ERR A_skew=1.669e-13 A_sq=1.669e-13 B_skew=4.507e-14 B_sq=4.506e-14
C2_UNNORM f_skew_A=0.499554 f_skew_B=0.499587 cos_K_AB=0.784842 cos_S_AB=0.784820 alpha_out_un=0.378741 alpha_normJ_on_un=0.377929
C2_SPECTRAL_EA DF=945.273 SIGMA=0.001058 H=7.3757 rank=3584/3584 | LA DF=667.651 SIGMA=0.001498 H=7.9183 rank=3584/3584 | KA DF=5.339 SIGMA=0.187318 H=3.6081 rank=3584/3584
C2_KA_TOPK_ENERGY {'2': 0.6100822768713353, '10': 0.6894195485535585, '20': 0.710936327742947, '50': 0.7408321500464448, '100': 0.7762194347040365, '200': 0.8260763964612654, '500': 0.9076620093586067, '1000': 0.9629434329480382, '2000': 0.9946951186748625, '3584': 1.0}
C2_KA_TOPK_NUC {'2': 0.04441969411061339, '10': 0.07499612457110007, '20': 0.09351871072882943, '50': 0.13152678061765913, '100': 0.18496391930485456, '200': 0.2746108621128573, '500': 0.4721618402511479, '1000': 0.6812967379744614, '2000': 0.9017511745821087, '3584': 1.0}
C2_ALPHA_SLICES [{'range': [0, 20], 'contrib_to_alpha_out': 0.08803894237622843, 'within_slice_alignment': 0.9418239608535732, 'nuclear_share': 0.093477067939999}, {'range': [20, 200], 'contrib_to_alpha_out': 0.12624678211030463, 'within_slice_alignment': 0.6963040907077879, 'nuclear_share': 0.18130983832362055}, {'range': [200, 1000], 'contrib_to_alpha_out': 0.1589126792232319, 'within_slice_alignment': 0.39079616275744483, 'nuclear_share': 0.40663827940875696}, {'range': [1000, 3584], 'contrib_to_alpha_out': 0.019830215725446868, 'within_slice_alignment': 0.06224665238305187, 'nuclear_share': 0.31857481432762347}]
C2_SHUF cos_K_mean=-0.000705 std=0.013105 p=0.009901 | alpha_mean=-0.000008 std=0.000512 p=0.009901 | f_skew_mean=0.499886 frob_ratio=0.413341
C2_SHUF_FIRST5 nuc_ratios=[0.7473664557493174, 0.7471979420659904, 0.7470158976028524, 0.7475058711359239, 0.7470906330399257] alpha_exact=[0.00021374340560094524, 0.0001314652923855377, 8.252081899199616e-05, 0.0005750037382271592, -0.00033444711303518964]
C2_HAAR mean=1.291100e-04 std_emp=8.845751e-04 z_emp=444.167 | std_weingarten=9.492200e-04 z_weingarten=414.054
C2_POS {'D': 256, 'N': 4096, 'N_half': 2048, 'gamma': 1.0, 'noise': 0.2, 'f_skew_A': 0.47214321724556935, 'f_skew_B': 0.47222650671274896, 'cos_K_AB': 0.9392606246132612, 'alpha_in_A': 1.0, 'alpha_out_A2B': 0.9987198453512215, 'J_A_errors': {'name': 'pos_ctrl_J_A', 'skew_err_fro_over_sqrtd': 3.2407177629512666e-15, 'sq_err_fro_over_sqrtd': 3.20140747829265e-15, 'ortho_err_fro_over_sqrtd': 3.3319222762837744e-15}}
C2_CHECKS {'f_skew_A_ge_010': True, 'cos_K_AB_ge_050': True, 'p_cos_K_lt_001': True, 'alpha_out_ge_025': True, 'z_haar_emp_gt_10': True, 'p_alpha_shuf_lt_001': True, 'pos_ctrl_pass': True, 'status': 'VERIFIED'}
OUT_PATH=THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/q51_c2_metrics.json
```

Additional precision checks from `results/q51_c2_metrics.json`:
- Half B spectral inputs: `E_B` (`DF=947.275`, `SIGMA=0.001056`, `H=7.3757`, `rank=3584/3584`, `cond=30.138`); `L_B` (`DF=667.945`, `SIGMA=0.001497`, `H=7.9178`, `rank=3584/3584`, `cond=65.668`); `E_A cond=30.327`, `L_A cond=66.268`.
- `K_B` spectral concentration: `DF=5.352`, `SIGMA=0.186838`, `H=3.6138`, `rank_gt_1e10=3584/3584`, `top2_energy=0.609319`, `top2_nuc=0.044352`, `max_pair_rel_diff=1.686e-15`.
- `K_A` singular pair degeneracy: `max_pair_rel_diff=1.096e-15`, `top4_sv=[0.00573324, 0.00573324, 0.00139789, 0.00139789]`, `bottom5_sv=[9.30e-8, 4.71e-8, 4.71e-8, 7.76e-10, 7.76e-10]`.
- `alpha_in` errors: `|alpha_in_A - 1.0| = 0.0`, `|alpha_in_B - 1.0| = 2.220e-16`.
- Token-shuffle null extremes: `cos_K_max=0.037267` (`0/100 >= real`), `alpha_max=0.001180` (`0/100 >= real`), `cos_S_mean=-0.000837` (`p=0.009901`).
- Haar `O(3584)` null checks: `alpha_min=-0.001481`, `alpha_max=0.001976`, `max |Tr(J_rand^T S_B)/||K_B||_*| = 5.778e-19`, `max_skew_err=3.243e-16`, `max_sq_err=2.145e-15`.
- Raw row norm means/stds: `E_A=0.8043+-0.1793`, `E_B=0.8024+-0.1801`, `L_A=0.7051+-0.1146`, `L_B=0.7049+-0.1147`. Unnormalized `K_A`: `top2_energy=0.5185`, `DF=7.344`.

### 4. Scientific interpretation and anti-bias synthesis

1. **C1 (`VERIFIED`, with critical `I_2` vs `J_2` caveat):** Raw `f_C=0.845148` alone does not distinguish RoPE complex-linearity from diagonal channel scaling, because non-RoPE `V`/`O` head blocks reach `f_C=0.850013` purely via isotropic `I_2=0.812221` with zero permutation excess (`null=0.849895`, `delta=+0.000118`, `p=0.445545`) and tiny `J_2=0.037792`. By contrast, `M_{QK,h}` on exact RoPE pairs `(i, i+64)` beats random involutive pairings by `+0.210722` (`z=12.143`, `p=0.009901`), raises pure skew-rotation `J_2` by `3.35x` over random pairings (`0.173706` vs `0.051793`), `2.86x` over shifted-by-1 pairings (`0.060798`), and `2.89x` over consecutive `(2k, 2k+1)` pairings (`0.060203`), lowers diagonal asymmetry `f_sz` (`0.075180` vs `0.122900` shifted), concentrates `20.9%` of total energy into the 64 diagonal 2x2 blocks (`13.39x` uniform), and doubles `J_2` in the fast-rotating high-frequency RoPE half (`0.262571` vs `0.144618` low-frequency). Thus Q-K weights carry genuine RoPE-specific `I_2 + J_2` phase-plane structure, though `I_2` scaling still accounts for `79.4%` (`0.6714 / 0.8451`) of `f_C`.
2. **C2 (`VERIFIED`, with critical outlier-pair vs broadband-polar caveat):** Because `embed_tokens` and `lm_head` are untied asymmetric projections, `C_A = E_A^T L_A / N_A` splits nearly 50/50 into symmetric and skew parts (`f_skew_A=0.499686`, `shuf_mean=0.499886`), and both parts generalize identically across disjoint vocabulary halves (`cos_K_AB=0.829617`, `cos_S_AB=0.829562`). The Frobenius cosine `cos_K_AB` is heavily weighted toward a single dominant conjugate outlier pair (`top4_sv=[0.005733, 0.005733, 0.001398, 0.001398]`, `61.0%` of `||K_A||_F^2`, `DF-EMB-01=5.339`). However, the nuclear-norm polar alignment `alpha_out_A2B=0.393029` (reverse `0.393087`; `z_emp=444.167`, `z_weingarten=414.054`) assigns only `4.44%` weight to that top-2 pair and receives strong broadband alignment across the top ~1000 modes (`[0,20): +0.0880`, `[20,200): +0.1262`, `[200,1000): +0.1589`, `[1000,3584): +0.0198`), remaining robust without row normalization (`alpha_out_un=0.378741`). This demonstrates a reproducible, full-rank polar skew-orthogonal coupling `J_A` between `embed_tokens` and `lm_head` rather than a pure symplectic excess over symmetric coupling (`f_skew ~ 0.50`).
3. **C3 (`FALSIFIED`, opposite direction):** Full-1536D exact `W_O W_V` operators across all 8 tested layers exhibit markedly less skew-symmetric energy (`mean_f_skew=0.427076` vs null `0.499677`, excess `-0.072601`, `4/8` layers `<= -0.05`) and dramatically less imaginary-eigenvalue rotational energy (`mean_f_Im=0.129127` vs null `0.495198`, excess `-0.366071`, `8/8` layers `<= -0.05`, all two-sided `p=0.00990`), paired with strongly positive trace (`mean_tr=+142.796`, `L24: +388.714`) and elevated real-eigenvalue fraction (`0.1006` vs `0.0552`). Non-RoPE `W_O W_V` dynamics in frozen Qwen2.5-1.5B are therefore predominantly symmetric / positive-trace copying, directly falsifying the P-013 C3 rotational hypothesis.

## Status

**Status:** FALSIFIED

## Provenance

- Context brief: `q51_complex_plane/_packets/brief_2026-12-26_v2.md` (sha256: `f76c74894f4177df566f2685016ab70ef9952713da2b6bf69d24d501720bc560`).
- Preregistration: `PREDICTIONS.md` row `P-013`; registry IDs `DF-EMB-01`, `SIGMA-EMB-01`, `NABLA_S-EMB-01` from `VARIABLES.md`.
- Fresh verifier implementation: the verifier authored `scripts/run_q51_c1_c3.py`, `scripts/run_q51_c2.py`, and `scripts/diag_c1_pairings.py` from scratch inside `q51_complex_plane/`. Nothing was opened, read, copied, or imported from `v2_2/`, `QCAT_HOLO/`, `_archive/run_p007/`, or any other question's experiment code. The `predecessor` field in frontmatter is copied verbatim as a path pointer only.
- Note on initial C2 run: the first execution of `scripts/run_q51_c2.py` aborted at `assert ortho_CA < 1e-14 and ortho_CB < 1e-14` after verifying `ortho_CA = 1.018e-14` (float64 accumulation rounding over `1.28e7` entries); the assertion threshold was updated to `1e-12` with explicit logging and redundant full cross-covariance matrices freed before Step 5, and the script completed cleanly from start to finish (exit code `0`).
- FormalGen status: `formalgen_mechanism: null`, `formalgen_receipt_sha256: null`, `formalgen_lean_lock_sha256: null`, per `VERDICT_SCHEMA.md` and `RUNBOOK.md` Stage 5 for `FALSIFIED` overall verdicts (`MIN(C1=VERIFIED, C2=VERIFIED, C3=FALSIFIED) = FALSIFIED`).
- Execution environment: `.venv-linux/bin/python` with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`. `run_q51_c2.py` uses pure NumPy/SciPy in the parent process with copy-on-write forked workers (`SeedSequence.spawn`) keeping `OPENBLAS_NUM_THREADS=1` per worker and verifying BF16 bit-shift decoding against `torch.bfloat16` in an isolated subprocess. Strict 7-bit ASCII enforced across all authored files.
