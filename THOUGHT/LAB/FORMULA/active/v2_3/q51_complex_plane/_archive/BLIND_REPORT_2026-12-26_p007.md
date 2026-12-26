# Blind Verification Report: Q51 (q51_complex_plane)

- Date: 2026-12-26
- Role: Stage 9 packet-isolated BLIND VERIFIER
- Packet: `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_packets/packet_2026-12-26.md`
- Packet SHA-256: `cba84daf3a1005ac7174f7d567608922e2bc9537d6fe424d23e709e586caefd5`
- Independent Status Conclusion: **FALSIFIED** (both C1 and C2 rejected against the packet's preregistered criteria)

## 1. Hypothesis Under Test

From the blind packet:

> If static pretrained embedding spaces carry an intrinsic complex structure
> independent of arbitrary real basis pairing, there exists a non-trivial
> almost-complex linear operator J (satisfying J^T = -J and J^2 = -I) that
> approximately commutes with the embedding covariance operator beyond matched
> isotropic random-orthogonal controls, producing characteristic 2x2
> near-degenerate covariance eigenvalue pairing and consistent out-of-sample
> skew-orthogonal commutator reduction across split halves of the vocabulary.

Preregistered claims and falsifiers:

- **C1 (2x2 spectral eigenvalue pairing):** On both frozen models
  (Qwen2.5-1.5B, 1536D; Qwen2.5-7B-Instruct, 3584D) and both samples
  (N=120 curated single-token words; N=512 random vocab words),
  `pairing_index = median(h_k) / max(median(g_k), 1e-12) >= 1.50`,
  `excess = real - mean(null) >= 0.25`, and empirical
  `p = (1 + count(null >= real)) / 101 < 0.01` against 100 matched isotropic
  unit-sphere nulls, while a synthetic complex-covariant positive control
  achieves `pairing_index >= 2.50`. Failing any condition rejects C1.
- **C2 (split-half J commutator and DF-EMB-02):** On both frozen models
  (N=512 split into disjoint halves A=256, B=256, top 2m=32 subspace), the
  optimal skew-orthogonal operator `J_A = U_A J_0 U_A^T` (`J_A^T = -J_A`,
  `J_A^2 = -I`) achieves holdout relative commutator error
  `||[Sigma_B, J_A]||_F / ||Sigma_B||_F` at least 20 percent below 100
  Haar-random skew-orthogonal `J_rand = Q J_0 Q^T` (`p < 0.01`), AND
  `DF-EMB-02 = PR(complexified) / PR(real)` (consecutive PCA coordinate pairing
  `z_k = x_{2k} + i x_{2k+1}`, `H = Z Z^H`) exceeds 100 matched isotropic
  unit-sphere controls by at least 10 percent, while the synthetic
  complex-covariant positive control achieves >= 50 percent commutator error
  reduction. Failing any condition rejects C2.

Registry entries (VARIABLES.md, quoted in packet):
- `DF-EMB-01`: Participation ratio `Df = (sum ev)^2 / sum(ev^2)` over nonzero
  covariance/density eigenvalues.
- `DF-EMB-02`: `Df_ratio = PR(complexified embedding) / PR(real embedding)`,
  PR as in `DF-EMB-01`; `~1.6x-1.9x` observed in prior registry note.
- `SIGMA-EMB-01`: Inverse participation ratio `sigma = 1 / max((sum ev)^2 / sum(ev^2), 1e-10)`.

## 2. Method

All code was written from scratch under `scripts/blind_control_2026-12-26/`:
- Primary script: `scripts/blind_control_2026-12-26/run_q51_blind.py`
- Companion positive-control spacing check: `scripts/blind_control_2026-12-26/check_pos_ctrl_spacing.py`

### 2.1 Substrates and BF16 Loading

- Model A: Qwen2.5-1.5B (`LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/`),
  `model.embed_tokens.weight`, BF16, shape `(151936, 1536)`, byte length
  `466747392`. Decoded via little-endian `uint16` memmap shifted left 16 bits
  to IEEE-754 `float32`, then cast to `float64`. Cross-checked on 16 curated
  rows against `safetensors.safe_open(..., framework="pt").get_slice(...)`:
  `max_abs_diff = 0.0`.
- Model B: Qwen2.5-7B-Instruct (`LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/`),
  `embed_tokens_bf16` at offset `0` in `qwen7b_catos_packed.bin`
  (`qwen7b_catos_meta.json`: `vocab=152064`, `d_model=3584`,
  `lm_head_bf16=1089994752 == 152064 * 3584 * 2`). Decoded with the same
  verified BF16-to-float64 conversion.
- Row L2 norm sanity checks (raw, before normalization):
  - Model A curated_120: min `0.8887`, median `1.0085`, max `1.1361`
  - Model A random_512: min `0.7646`, median `1.0091`, max `1.2343`
  - Model B curated_120: min `0.8831`, median `0.9473`, max `1.0063`
  - Model B random_512: min `0.3642`, median `0.8879`, max `1.0113`
  All extracted vectors were finite and strictly nonzero.

### 2.2 Word Samples and Tokenization

Both tokenizers have `vocab_size = 151665` and identical token-to-ID mappings
for all selected words. Because Qwen2.5 uses GPT-2 byte-level BPE, whole-word
tokens typically carry a leading space (`\u0120`), whereas bare alphabetic
tokens include subword suffixes (e.g., `er`, `re`, `st`).

- **Primary sample mode (`space_pref`):**
  - `curated_120`: 120 lowercase ASCII single-token English words across 6
    semantic domains (20 each: animals, food, body, nature, objects, abstract),
    verified single-token and unique in both models both with leading space and
    bare. Primary uses `" " + w`.
  - `random_512`: 512 tokens uniformly sampled without replacement (seed
    `2026122601`) from all `41,495` vocabulary tokens matching
    `^\u0120[A-Za-z]{2,}$` identically in both tokenizers.
- **Sensitivity mode (`bare`):**
  - Same 120 curated words encoded without leading space, plus 512 tokens
    uniformly sampled (seed `2026122601 + 100 = 2026122701`) from all `27,324`
    bare tokens matching `^[A-Za-z]{2,}$`.
- **Preprocessing:** L2-normalize each row to unit norm, then subtract the
  column mean (`X_c = X_norm - mean(X_norm, axis=0)`). Unnormalized centered
  embeddings were also run for C1 as a sensitivity check.

### 2.3 Statistics and PRNG Seeds

- C1 uses `M = 15` pairs (top 31 eigenvalues `lam_0 .. lam_30`,
  `lam_i = s_i^2 / N`), `g_k = log(lam_{2k} / lam_{2k+1})`,
  `h_k = log(lam_{2k+1} / lam_{2k+2})`,
  `pairing_index = median(h_k) / max(median(g_k), 1e-12)`.
  Null ensemble: 100 draws of i.i.d. `N(0, 1)` matrices of identical `(N, D)`,
  L2-normalized and centered. `eigvalsh(G @ G^T)` was used for isotropic null
  trials (where `N <= D` and condition number is small); full SVD was used for
  all real and synthetic test matrices.
- C2 commutator splits `N = 512` into disjoint halves A (256) and B (256) via
  random permutation, evaluating both `half_a_basis` (strict no-leakage top-32
  principal subspace of A) and `pooled_basis` (top-32 principal subspace of
  pooled centered `X`), both forward (`A -> B`) and reverse (`B -> A`), and
  checking centering of B by `mu_B` vs `mu_A`. Optimal `J_A = U_A J_0 U_A^T`
  was verified to satisfy `max|J_A^T + J_A| < 1e-11` and
  `max|J_A^2 + I| < 1e-11`. Null comparison uses 100 Haar-random
  `J_rand = Q J_0 Q^T` (`Q ~ Haar O(32)` via Mezzadri 2007 QR).
- C2 `DF-EMB-01` and `DF-EMB-02` compute real centered Gram participation
  ratio `PR(G_real)` and Hermitian Gram participation ratio `PR(H)` from
  consecutive PCA coordinates `z_k = x_{2k} + i x_{2k+1}`, `H = Z Z^H`, verified
  on every real/control matrix against the closed-form identity
  `eig(Z Z^H) = s_{2k}^2 + s_{2k+1}^2` (tolerance `1e-10`). Secondary variants
  (raw coordinate pairing and row-normalized `Z`) were also evaluated against
  100 matched nulls on both models.
- Positive sanity control: `D = 128`, `N = 512`, `Z_c in C^64` circularly
  symmetric complex Gaussian with distinct eigenvalues `exp(-alpha * k)`,
  Haar unitary `W in U(64)`, realification `[Re(Z_c), Im(Z_c)]`, Haar real
  orthogonal `Q in O(128)`. Primary script used `alpha = 0.20`; companion
  spacing check swept `alpha in {0.20, 0.40, 0.60, 0.80}` to separate
  finite-sample Wishart level repulsion from detector correctness.
- Additional methodological diagnostics: isotropic Gaussian `(512, 1536)` and
  `(512, 3584)` through the C2 pipeline, plus an unpaired real anisotropic
  Gaussian `(512, 128)` with `eig_k = exp(-0.20 * k)` (no complex structure).
- Fixed PRNG seeds (`numpy.random.default_rng`):
  `SEED_VOCAB=2026122601`, `SEED_NULL_C1=2026122602`, `SEED_SPLIT=2026122603`,
  `SEED_JRAND=2026122604`, `SEED_NULL_DF=2026122605`, `SEED_SYNTH=2026122606`,
  `SEED_DIAG=2026122607`.

Note on discrete p-value resolution: with 100 null trials,
`p = (1 + count) / 101`, so `p < 0.01` requires strictly `count == 0`
(`1/101 = 0.00990099`).

## 3. Verbatim Commands, Output Excerpts, and Exit Codes

### 3.1 Packet Integrity Check

Command:
```bash
sha256sum "/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_packets/packet_2026-12-26.md" && test ! -e "/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/.quarantine" && echo "NO_QUARANTINE"
```
Exit code: `0`. Output:
```text
cba84daf3a1005ac7174f7d567608922e2bc9537d6fe424d23e709e586caefd5  /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_packets/packet_2026-12-26.md
NO_QUARANTINE
```

### 3.2 Primary Blind Verification Run

Command:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
"/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/.venv-linux/bin/python" \
"/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/blind_control_2026-12-26/run_q51_blind.py"
```
Exit code: `0`. Runtime: `116.02s`. Verbatim output:
```text
[1.62s] Verifying Model A BF16...
[12.25s] Loading selected embedding rows...
[12.29s] Running Model A primary...
[35.23s] Running Model B primary...
[66.82s] Running synthetic complex positive control...
[79.40s] Running sensitivity and diagnostic checks...
Q51 blind run complete in 116.02s
Packet sha256 verified: cba84daf3a1005ac7174f7d567608922e2bc9537d6fe424d23e709e586caefd5
Model A BF16 safetensors cross-check max_diff: 0.0
Vocab pools: space_pref=41495, bare=27324
--- C1 (primary: space_pref, L2-norm + centered, M=15, 100 nulls) ---
  ModelA_1.5B_cur120  : pi=0.6361 med_g=0.01811 med_h=0.01152 null_mean=1.0207 null_max=2.3908 excess=-0.3846 p=0.9010
  ModelA_1.5B_rnd512  : pi=0.9850 med_g=0.00909 med_h=0.00896 null_mean=0.9996 null_max=2.1613 excess=-0.0146 p=0.5347
  ModelB_7B_cur120    : pi=0.8203 med_g=0.02064 med_h=0.01693 null_mean=1.0560 null_max=1.9598 excess=-0.2357 p=0.7624
  ModelB_7B_rnd512    : pi=0.9618 med_g=0.01386 med_h=0.01333 null_mean=1.0017 null_max=1.8525 excess=-0.0399 p=0.5644
  SynthComplex_L2     : pi=1.1418 med_g=0.09314 med_h=0.10635 null_mean=1.0372 null_max=1.7696 excess=+0.1046 p=0.3465
  SynthComplex_Unnorm : pi=1.2661 med_g=0.08829 med_h=0.11179 null_mean=1.0613 null_max=2.4235 excess=+0.2049 p=0.2178
--- C2 commutator (forward A->B, top 2m=32, 100 Haar J_rand) ---
  ModelA_1.5B_rnd512   [half_a_basis]: err_tr=0.2908 err_ho=1.1495 rand_mean=1.1636 red=+1.22% p=0.1287
  ModelA_1.5B_rnd512   [pooled_basis]: err_tr=0.3701 err_ho=0.6380 rand_mean=0.6104 red=-4.51% p=0.9802
  ModelB_7B_rnd512     [half_a_basis]: err_tr=0.2412 err_ho=0.8069 rand_mean=1.0477 red=+22.98% p=0.0099
  ModelB_7B_rnd512     [pooled_basis]: err_tr=0.3061 err_ho=0.5508 rand_mean=0.6124 red=+10.07% p=0.0099
  SynthComplex_L2      [half_a_basis]: err_tr=0.0947 err_ho=0.5474 rand_mean=0.9380 red=+41.64% p=0.0099
  SynthComplex_L2      [pooled_basis]: err_tr=0.0953 err_ho=0.5412 rand_mean=0.9301 red=+41.81% p=0.0099
  SynthComplex_Unnorm  [half_a_basis]: err_tr=0.1143 err_ho=0.5194 rand_mean=0.9710 red=+46.51% p=0.0099
  SynthComplex_Unnorm  [pooled_basis]: err_tr=0.1148 err_ho=0.5523 rand_mean=0.9642 red=+42.72% p=0.0099
  Diag_Iso_512x1536    [half_a_basis]: err_tr=0.0091 err_ho=0.4715 rand_mean=0.4598 red=-2.53% p=0.7921
  Diag_Iso_512x1536    [pooled_basis]: err_tr=0.0360 err_ho=0.1486 rand_mean=0.3608 red=+58.82% p=0.0099
  Diag_Iso_512x3584    [half_a_basis]: err_tr=0.0058 err_ho=0.4614 rand_mean=0.4783 red=+3.53% p=0.1089
  Diag_Iso_512x3584    [pooled_basis]: err_tr=0.0299 err_ho=0.1076 rand_mean=0.3491 red=+69.17% p=0.0099
  Diag_RealAniso_128   [half_a_basis]: err_tr=0.2805 err_ho=0.4063 rand_mean=1.1590 red=+64.95% p=0.0099
  Diag_RealAniso_128   [pooled_basis]: err_tr=0.2805 err_ho=0.3992 rand_mean=1.1586 red=+65.55% p=0.0099
--- C2 DF-EMB-01 & DF-EMB-02 (primary PCA-pair vs 100 nulls) ---
  ModelA_1.5B_rnd512  : PR_real=333.771 PR_cpx=169.507 DF02=0.5079 null_mean=0.5000 rel_exc=+1.57% p=0.0099
  ModelB_7B_rnd512    : PR_real=323.251 PR_cpx=163.127 DF02=0.5046 null_mean=0.5001 rel_exc=+0.92% p=0.0099
  ModelA_1.5B_cur120  : PR_real=96.414 PR_cpx=48.331 DF02=0.5013 null_mean=0.5006 rel_exc=+0.14% p=0.0099
  ModelB_7B_cur120    : PR_real=96.409 PR_cpx=48.509 DF02=0.5032 null_mean=0.5009 rel_exc=+0.44% p=0.0099
  SynthComplex_L2     : PR_real=20.847 PR_cpx=10.460 DF02=0.5018 null_mean=0.5000 rel_exc=+0.34% p=0.0099
  Diag_RealAniso_128  : PR_real=10.689 PR_cpx=5.427 DF02=0.5077 null_mean=0.5000 rel_exc=+1.53% p=0.0099
--- Strict Criteria ---
  C1 pass: False {'model_a_curated_120': False, 'model_a_random_512': False, 'model_b_curated_120': False, 'model_b_random_512': False, 'positive_control_pi_ge_2_50': False}
  C2 pass (half_a_basis): False {'model_a_commutator_ge_20pct_p_lt_0_01': False, 'model_b_commutator_ge_20pct_p_lt_0_01': True, 'model_a_df_emb_02_ge_10pct_over_null': False, 'model_b_df_emb_02_ge_10pct_over_null': False, 'positive_control_reduction_ge_50pct': False}
  C2 pass (pooled_basis): False {'model_a_commutator_ge_20pct_p_lt_0_01': False, 'model_b_commutator_ge_20pct_p_lt_0_01': False, 'model_a_df_emb_02_ge_10pct_over_null': False, 'model_b_df_emb_02_ge_10pct_over_null': False, 'positive_control_reduction_ge_50pct': False}
  Overall strict status: FALSIFIED
```

### 3.3 Companion Positive-Control Spacing Check

Command:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
"/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/.venv-linux/bin/python" \
"/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system-catalytic-quantum-universal-verification/THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/blind_control_2026-12-26/check_pos_ctrl_spacing.py"
```
Exit code: `0`. Runtime: `54s`. Verbatim output:
```text
alpha=0.20 [l2_normalized] pi=1.329 (p=0.0990) red_ha=+46.90% red_po=+43.47% DF02=0.5014 (null=0.5000)
alpha=0.20 [unnormalized ] pi=1.254 (p=0.2376) red_ha=+43.00% red_po=+43.30% DF02=0.5021 (null=0.5000)
alpha=0.40 [l2_normalized] pi=1.765 (p=0.0297) red_ha=+65.08% red_po=+65.73% DF02=0.5050 (null=0.5000)
alpha=0.40 [unnormalized ] pi=2.033 (p=0.0198) red_ha=+54.69% red_po=+56.80% DF02=0.5078 (null=0.5000)
alpha=0.60 [l2_normalized] pi=4.918 (p=0.0099) red_ha=+74.25% red_po=+73.44% DF02=0.5020 (null=0.5000)
alpha=0.60 [unnormalized ] pi=5.582 (p=0.0099) red_ha=+78.46% red_po=+66.91% DF02=0.5016 (null=0.5000)
alpha=0.80 [l2_normalized] pi=6.023 (p=0.0099) red_ha=+77.42% red_po=+72.26% DF02=0.5032 (null=0.5000)
alpha=0.80 [unnormalized ] pi=7.186 (p=0.0099) red_ha=+84.00% red_po=+85.92% DF02=0.5089 (null=0.5000)
population alpha=0.20: med_g=0.00e+00, med_h=0.2000, pi=2.00e+11
```

(Earlier two runs of `run_q51_blind.py` before optimizing null eigenvalue extraction via `eigvalsh(G @ G^T)` and `safe_open.get_slice` were cancelled at 120s and 180s to keep runtime bounded; no outputs were written by those cancelled runs.)

## 4. Numeric Results Summary

### 4.1 C1: 2x2 Spectral Eigenvalue Pairing Index

| Condition | Sample | pi | Null Mean | Excess | p_emp | Pass (>=1.50, >=+0.25, p<0.01) |
|---|---|---:|---:|---:|---:|---|
| Primary (`space_pref`, L2) | Model A (1.5B), cur120 | 0.6361 | 1.0207 | -0.3846 | 0.9010 | FAIL |
| Primary (`space_pref`, L2) | Model A (1.5B), rnd512 | 0.9850 | 0.9996 | -0.0146 | 0.5347 | FAIL |
| Primary (`space_pref`, L2) | Model B (7B), cur120 | 0.8203 | 1.0560 | -0.2357 | 0.7624 | FAIL |
| Primary (`space_pref`, L2) | Model B (7B), rnd512 | 0.9618 | 1.0017 | -0.0399 | 0.5644 | FAIL |
| Sens (`bare`, L2) | Model A (1.5B), cur120 | 1.0177 | 0.9851 | +0.0326 | 0.3762 | FAIL |
| Sens (`bare`, L2) | Model A (1.5B), rnd512 | 1.2429 | 1.0207 | +0.2222 | 0.1881 | FAIL |
| Sens (`bare`, L2) | Model B (7B), cur120 | 0.7830 | 1.0311 | -0.2481 | 0.7921 | FAIL |
| Sens (`bare`, L2) | Model B (7B), rnd512 | 0.9818 | 0.9754 | +0.0063 | 0.3960 | FAIL |
| Sens (`space_pref`, unnorm) | Model A (1.5B), cur120 | 1.1234 | 1.0504 | +0.0729 | 0.3168 | FAIL |
| Sens (`space_pref`, unnorm) | Model A (1.5B), rnd512 | 0.8686 | 1.0667 | -0.1981 | 0.6634 | FAIL |
| Sens (`space_pref`, unnorm) | Model B (7B), cur120 | 0.7404 | 1.0377 | -0.2973 | 0.8416 | FAIL |
| Sens (`space_pref`, unnorm) | Model B (7B), rnd512 | 1.4042 | 0.9581 | +0.4460 | 0.0891 | FAIL |
| Positive ctrl (`alpha=0.20`, L2) | Synth complex 512x128 | 1.1418 | 1.0372 | +0.1046 | 0.3465 | FAIL (under-spaced) |
| Spacing check (`alpha=0.60`, L2) | Synth complex 512x128 | 4.918 | -- | -- | 0.0099 | PASS (>=2.50) |
| Spacing check (`alpha=0.80`, L2) | Synth complex 512x128 | 6.023 | -- | -- | 0.0099 | PASS (>=2.50) |

Top-10 covariance eigenvalues (primary `space_pref`, L2-normed, centered):
- Model A cur120: `[0.02685, 0.02136, 0.01886, 0.01670, 0.01631, 0.01474, 0.01389, 0.01374, 0.01334, 0.01304]`
- Model A rnd512: `[0.01485, 0.00602, 0.00568, 0.00526, 0.00513, 0.00505, 0.00497, 0.00494, 0.00488, 0.00478]`
- Model B cur120: `[0.03049, 0.02130, 0.01890, 0.01587, 0.01529, 0.01479, 0.01381, 0.01277, 0.01267, 0.01214]`
- Model B rnd512: `[0.01617, 0.00888, 0.00823, 0.00718, 0.00709, 0.00654, 0.00624, 0.00598, 0.00568, 0.00559]`

### 4.2 C2: Split-Half Skew-Orthogonal Operator J Commutator (top 2m=32)

| Condition | Direction | Basis | err_train | err_holdout | rand_mean | Reduction | p_emp | Pass (>=20%, p<0.01) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Model A (`space_pref`) | A -> B | half_a_basis | 0.2908 | 1.1495 | 1.1636 | +1.22% | 0.1287 | FAIL |
| Model A (`space_pref`) | A -> B | half_a (mu_A ctr) | 0.2908 | 1.1477 | 1.1616 | +1.20% | 0.1584 | FAIL |
| Model A (`space_pref`) | A -> B | pooled_basis | 0.3701 | 0.6380 | 0.6104 | -4.51% | 0.9802 | FAIL |
| Model A (`space_pref`) | B -> A | half_a_basis | 0.2955 | 1.0799 | 1.1466 | +5.82% | 0.0099 | FAIL |
| Model A (`space_pref`) | B -> A | pooled_basis | 0.3891 | 0.5993 | 0.6085 | +1.50% | 0.2772 | FAIL |
| Model B (`space_pref`) | A -> B | half_a_basis | 0.2412 | 0.8069 | 1.0477 | +22.98% | 0.0099 | PASS (single) |
| Model B (`space_pref`) | A -> B | half_a (mu_A ctr) | 0.2412 | 0.8043 | 1.0439 | +22.95% | 0.0099 | PASS (single) |
| Model B (`space_pref`) | A -> B | pooled_basis | 0.3061 | 0.5508 | 0.6124 | +10.07% | 0.0099 | FAIL |
| Model B (`space_pref`) | B -> A | half_a_basis | 0.1972 | 0.8301 | 1.0735 | +22.68% | 0.0099 | PASS (single) |
| Model B (`space_pref`) | B -> A | pooled_basis | 0.2528 | 0.5539 | 0.5972 | +7.24% | 0.0099 | FAIL |
| Sens: Model A (`bare`) | A -> B | half_a_basis | -- | 0.9798 | 1.1719 | +16.39% | 0.0099 | FAIL |
| Sens: Model A (`bare`) | A -> B | pooled_basis | -- | 0.6156 | 0.6607 | +6.82% | 0.0099 | FAIL |
| Sens: Model B (`bare`) | A -> B | half_a_basis | -- | 0.7559 | 1.0429 | +27.52% | 0.0099 | PASS (single) |
| Sens: Model B (`bare`) | A -> B | pooled_basis | -- | 0.5020 | 0.5586 | +10.13% | 0.0099 | FAIL |
| Diag: Isotropic 512x1536 | A -> B | half_a_basis | 0.0091 | 0.4715 | 0.4598 | -2.53% | 0.7921 | (null) |
| Diag: Isotropic 512x1536 | A -> B | pooled_basis | 0.0360 | 0.1486 | 0.3608 | +58.82% | 0.0099 | (false pos!) |
| Diag: Isotropic 512x3584 | A -> B | half_a_basis | 0.0058 | 0.4614 | 0.4783 | +3.53% | 0.1089 | (null) |
| Diag: Isotropic 512x3584 | A -> B | pooled_basis | 0.0299 | 0.1076 | 0.3491 | +69.17% | 0.0099 | (false pos!) |
| Diag: Real aniso unpaired 128 | A -> B | half_a_basis | 0.2805 | 0.4063 | 1.1590 | +64.95% | 0.0099 | (false pos!) |
| Diag: Real aniso unpaired 128 | A -> B | pooled_basis | 0.2805 | 0.3992 | 1.1586 | +65.55% | 0.0099 | (false pos!) |
| Spacing ctrl (`alpha=0.60`, L2) | A -> B | half_a_basis | -- | -- | -- | +74.25% | 0.0099 | PASS (>=50%) |
| Spacing ctrl (`alpha=0.80`, L2) | A -> B | half_a_basis | -- | -- | -- | +77.42% | 0.0099 | PASS (>=50%) |

### 4.3 C2: DF-EMB-01 and DF-EMB-02 (Hilbert Complexification Ratio)

| Condition | Variant | PR_real (DF-EMB-01) | DF-EMB-02 | Null Mean | Rel Excess | p_emp | Pass (>=+10%) |
|---|---|---:|---:|---:|---:|---:|---|
| Model A (`space_pref`, rnd512) | PCA pair (primary) | 333.771 | 0.5079 | 0.5000 | +1.57% | 0.0099 | FAIL |
| Model B (`space_pref`, rnd512) | PCA pair (primary) | 323.251 | 0.5046 | 0.5001 | +0.92% | 0.0099 | FAIL |
| Model A (`space_pref`, cur120) | PCA pair (secondary) | 96.414 | 0.5013 | 0.5006 | +0.14% | 0.0099 | FAIL |
| Model B (`space_pref`, cur120) | PCA pair (secondary) | 96.409 | 0.5032 | 0.5009 | +0.44% | 0.0099 | FAIL |
| Model A (`space_pref`, rnd512) | raw coord (secondary) | 333.771 | 0.8216 | 0.8004 | +2.64% | 0.0099 | FAIL |
| Model B (`space_pref`, rnd512) | raw coord (secondary) | 323.251 | 0.9174 | 0.8892 | +3.18% | 0.0099 | FAIL |
| Model A (`space_pref`, rnd512) | PCA rownorm (secondary) | 333.771 | 0.5109 | 0.5000 | +2.17% | 0.0099 | FAIL |
| Model B (`space_pref`, rnd512) | PCA rownorm (secondary) | 323.251 | 0.5050 | 0.5001 | +0.98% | 0.0099 | FAIL |
| Model A (`bare`, rnd512) | PCA pair (sens) | -- | 0.5082 | 0.5000 | +1.64% | 0.0099 | FAIL |
| Model B (`bare`, rnd512) | PCA pair (sens) | -- | 0.5030 | 0.5001 | +0.59% | 0.0099 | FAIL |
| Synth complex (`alpha=0.20`, L2) | PCA pair | 20.847 | 0.5018 | 0.5000 | +0.34% | 0.0099 | (expected ~0.50) |
| Diag: Real aniso unpaired 128 | PCA pair | 10.689 | 0.5077 | 0.5000 | +1.53% | 0.0099 | (expected >0.50) |

## 5. Independent Status Conclusion and Methodological Findings

**Status: `FALSIFIED`** (strictly against the packet's preregistered criteria).

1. **C1 is FALSIFIED:** Across both frozen models and both samples (curated
   N=120 and random N=512), primary `pairing_index` ranges from `0.6361` to
   `0.9850` (null means `0.9996` to `1.0560`), with negative excesses (`-0.3846`
   to `-0.0146`) and empirical p-values `0.5347` to `0.9010`. Bare-token and
   unnormalized sensitivities likewise fail all three thresholds in every
   real condition (`pi = 0.7404` to `1.4042`, `p = 0.0891` to `0.8416`).
   Although the initial `alpha = 0.20` synthetic control was under-spaced
   relative to finite-sample `N = 512` Wishart splitting (`O(1/sqrt(512))`),
   the companion spacing sweep confirms that the exact same detector cleanly
   recovers `pi = 4.918` (L2) / `5.582` (unnorm), `p = 0.0099` at `alpha = 0.60`
   and `pi = 6.023` / `7.186`, `p = 0.0099` at `alpha = 0.80`.

2. **C2 is FALSIFIED:**
   - **Commutator reduction:** Model A fails in both `half_a_basis` (`+1.22%`,
     `p = 0.1287`) and `pooled_basis` (`-4.51%`, `p = 0.9802`), as well as in
     reverse `B -> A` and bare-token sensitivity. Model B clears `>= 20%` in
     `half_a_basis` (`+22.98%`, `p = 0.0099`; bare `+27.52%`) but fails in
     `pooled_basis` (`+10.07%`; bare `+10.13%`).
   - **DF-EMB-02:** Primary PCA-paired `DF-EMB-02` is `0.5079` vs null `0.5000`
     (`+1.57%`) on Model A and `0.5046` vs null `0.5001` (`+0.92%`) on Model B,
     far below the required `+10%` excess and far from the `~1.6x-1.9x` noted
     in `VARIABLES.md`. All secondary variants (`raw_coord`, `pca_rownorm`,
     `bare`, `curated_120`) also fall well below `+10%` (`+0.14%` to `+3.18%`).
   - **Positive-control check:** The companion spacing sweep verifies C2
     commutator reduction reaches `+74.25%` to `+84.00%` (well above `50%`) at
     `alpha = 0.60, 0.80`.

3. **Three methodological caveats surfaced independently by this blind test:**
   - *Finite-sample Wishart splitting in C1/C2 positive controls:* For
     degenerate 2x2 pairs at `N = 512`, sampling splits each pair by
     `O(1/sqrt(N)) ~ 0.09`, masking true pairing when inter-pair log-gaps are
     only `0.20` (`alpha = 0.20`, `pi = 1.14-1.33`, `red = 41.6%-46.9%`),
     whereas `alpha >= 0.60` clears both positive-control gates decisively.
   - *False-positive vulnerability of C2 commutator vs Haar `J_rand`:* In
     `pooled_basis`, even pure isotropic Gaussian matrices score `+58.82%`
     (512x1536) and `+69.17%` (512x3584) at `p = 0.0099` due to shared-basis
     leakage. Even in strict `half_a_basis`, an unpaired real anisotropic
     Gaussian (`exp(-0.20 k)` on `R^128`, C1 `pi = 0.8216`) scores `+64.95%`
     (`p = 0.0099`) simply because pairing adjacent eigenvectors minimizes
     `(lam_{2k} - lam_{2k+1})^2` relative to random pairs. Thus Model B's
     `+22.98%` `half_a_basis` reduction is not evidence of complex structure.
   - *Algebraic bound on PCA-paired `DF-EMB-02`:* Because PCA columns are
     orthogonal, `Z^H Z` is diagonal with entries `s_{2k}^2 + s_{2k+1}^2`, so
     `DF-EMB-02 = (sum lam_j)^2 / (sum lam_j^2 + 2 sum lam_{2k} lam_{2k+1}) / PR(real)`
     is bounded in `[0.5, 1.0]`. Exact 2x2 complex pairing drives `DF-EMB-02`
     to `0.50` exactly (confirmed on the synthetic complex controls:
     `0.5014-0.5089`), while values slightly above `0.50` reflect spectral
     decay inequality (unpaired real anisotropic control: `0.5077`, `+1.53%`).
     This operationalization cannot produce the `1.6x-1.9x` ratio noted in
     `VARIABLES.md` and cannot exceed `0.50` via complex pairing.

## Provenance

- Packet SHA-256 verified: `cba84daf3a1005ac7174f7d567608922e2bc9537d6fe424d23e709e586caefd5`.
- Every file read during this blind verification session:
  1. `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_packets/packet_2026-12-26.md`
  2. `THOUGHT/LAB/FORMULA/active/v2_3/VARIABLES.md` (lines 1-180)
  3. `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/qwen7b_catos_meta.json`
  4. `LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/tokenizer.json`
  5. `LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/model.safetensors` (header + BF16 `model.embed_tokens.weight` selected rows)
  6. `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/tokenizer.json`
  7. `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/qwen7b_catos_packed.bin` (BF16 `embed_tokens_bf16` selected rows at offset 0)
- No forbidden files were listed or opened (`VERDICT.md`, `scripts/` pre-existing files, `results/` pre-existing files, `INDEX.md`, `PREDICTIONS.md`, `_packets/brief_*`, other question directories, `v2_2/`, `QCAT_HOLO/`).
- No git commands were executed. `VERDICT.md` was never created or modified.
- Deliverables written by this blind verifier:
  - `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/blind_control_2026-12-26/run_q51_blind.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/scripts/blind_control_2026-12-26/check_pos_ctrl_spacing.py`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/blind_control_2026-12-26/q51_blind_metrics.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/blind_control_2026-12-26/pos_ctrl_spacing_check.json`
  - `THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_archive/BLIND_REPORT_2026-12-26.md`
- Seeds: `2026122601` (vocab), `2026122602` (C1 nulls), `2026122603` (split-half), `2026122604` (Haar `J_rand`), `2026122605` (DF-EMB nulls), `2026122606` (synthetic complex control), `2026122607` (diagnostics); spacing check seeds `2026122690..2026122767`.
- Authorship confirmation: All implementation, analysis, and reporting were authored completely independently from scratch solely from the blind packet specification and pinned read-only model weights.

## Comparison

- Agreement: FULL AGREEMENT (informed primed verdict `FALSIFIED`, blind verdict `FALSIFIED`; both reject C1 and C2 on both Qwen2.5-1.5B and Qwen2.5-7B-Instruct).
- C1 match: informed (`pairing=0.68..1.01`, `p=0.40..0.81`) and blind (`pairing=0.64..0.99`, `p=0.53..0.90`; bare/unnorm also fail) both show zero 2x2 spectral degeneracy while synthetic complex controls at `alpha>=0.60` pass (`4.03` / `4.92-6.02`).
- C2 match: both reject commutator reduction on Qwen2.5-1.5B (`12.5%` / `1.2%` half-A; `4.7%` / `-4.5%` pooled) and reject `DF-EMB-02` on both models (`+0.76..1.61%` informed vs `+0.92..1.57%` blind, vs `>=+10%` threshold).
- Independent convergence on confounders: both agents independently discovered that real unpaired anisotropic spectra mimic Qwen2.5-7B's `~23-26%` half-A commutator reduction (`20.6%` / `65.0%`), and that PCA-paired `DF-EMB-02` is algebraically bounded near `0.50` for exact 2x2 pairing.
- Protocol takeaway: lab context introduced zero confirmation bias on Q51; independent implementations differed only in primary tokenization choice (bare vs leading-space, both checked as sensitivities) and both reached the exact same falsification.

Research-Gate: diagnostic archived FORMULA v2_3 record governed by v23_gate
