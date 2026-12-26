# Q51: Localized Conjugate and Dynamical Complex Structure in Frozen Pretrained LLMs (P-013)

## Hypothesis

Representation spaces carry a consistent almost-complex structure J (J^2 = -I)
localized to conjugate/rotary operators (attention Q-K routing and untied
input-output phase space), rather than in static token lookup embeddings (P-007)
or real value-output copying streams, exceeding matched permutation and
Haar-rotation controls:
(1) learned full-1536D query-key attention bilinear maps W_Q W_K^T aligning
with the 2x2 RoPE complex-plane operator J_head beyond random channel pairings;
(2) full-3584D untied input/output phase-space cross-covariance (E, L) between
embed_tokens and lm_head (N = 50,000 >> 3584) carrying a substantial,
out-of-sample reproducible skew-symmetric polar complex structure J(K_A) across
disjoint vocabulary halves; and (3) full-1536D non-RoPE attention value-output
operators W_O W_V tested symmetrically for rotational excess above exact
matched-singular-spectrum Haar-Stiefel controls.

## Claims

### C1: Full-1536D Learned Q-K RoPE Complex-Linear Equivariance

Across all 28 layers (336 attention heads) of frozen Qwen2.5-1.5B (full 1536D
ambient inner products, zero dimensions removed), the learned head bilinear
maps M_{QK,h} = W_{Q,h} W_{K,g}^T (128x128, GQA group g = h // 6) concentrate
significantly more energy in the J_head-commuting complex-linear subspace on
their 64 diagonal 2x2 RoPE blocks (i, i+64) than under 100 random involutive
channel-pairing permutations on the exact same learned matrices.
**Falsifier:** C1: across all 336 attention heads (28 layers) of frozen Qwen2.5-1.5B at full 1536D (zero dimension truncation), mean 2x2-block J_head-commuting complex-linear fraction f_C satisfies f_C >= 0.60, exceeds 100 random involutive channel-pairing permutations on the exact same learned M_{QK,h} matrices by >= 0.10 with empirical p < 0.01, AND at least 21/28 layers (75 percent) have layer-mean f_C > 0.55 (while a synthetic complex-linear positive control passes f_C >= 0.85). Failing any condition falsifies C1.

### C2: Full-3584D Untied (embed_tokens, lm_head) Phase-Space Skew-Orthogonal Operator J

On frozen Qwen2.5-7B-Instruct (untied 152064 x 3584 embed_tokens and lm_head),
evaluated on N = 50,000 valid regular tokens split disjointly into 25,000 /
25,000 halves (N_half >> 3584, full 3584/3584 rank, zero truncation), the
input/output phase-space cross-covariance C = E^T L / N carries substantial
skew-symmetric coupling K = 0.5*(C - C^T) whose full-3584D polar almost-complex
operator J_A = U_A V_A^T (J_A^T = -J_A, J_A^2 = -I_3584) generalizes
out-of-sample to disjoint half B beyond token-shuffled and Haar-random J_rand
controls.
**Falsifier:** C2: in full 3584D on N = 50,000 regular tokens (25,000 / 25,000 disjoint split) of frozen Qwen2.5-7B-Instruct (zero truncation), skew energy fraction f_skew = ||K_A||_F^2 / ||C_A||_F^2 >= 0.10, holdout skew cosine cos(K_A, K_B) >= 0.50 (empirical p < 0.01 vs 100 token-shuffled controls), and full-3584D polar almost-complex alignment alpha_out = Tr(J_A^T K_B) / ||K_B||_* >= 0.25 exceeding 20 exact Haar-random skew-orthogonal J_rand operators in O(3584) (z > 10) and 100 token-shuffled controls (p < 0.01), while a synthetic full-rank symplectic positive control passes f_skew >= 0.25 and alpha_out >= 0.80. Failing any condition falsifies C2.

### C3: Full-1536D Non-RoPE Dynamical W_O W_V Rotational Excess over Matched-Spectrum Haar Controls

Across 8 evenly spaced layers l in {0, 4, 8, 12, 16, 20, 24, 27} of frozen
Qwen2.5-1.5B, the exact full-1536D attention value-output operator
M_OV^(l) = W_O^(l) W_V_gqa^(l) (exact 256 nonzero eigenvalues via Sylvester
reduction without dropping any nonzero mode) exhibits both higher skew-symmetric
energy fraction f_skew and higher complex-eigenvalue rotational energy fraction
f_Im = sum |Im(lambda_j)|^2 / sum |lambda_j|^2 than 100 full-1536D
singular-spectrum-matched Haar-Stiefel controls M_rand = U_rand Sigma V^T.
**Falsifier:** C3: across layers l in {0, 4, 8, 12, 16, 20, 24, 27} of frozen Qwen2.5-1.5B at full 1536D (zero nonzero eigenvalues dropped), mean W_O W_V skew fraction f_skew AND mean complex-eigenvalue rotational energy fraction f_Im BOTH exceed 100-trial full-1536D singular-spectrum-matched Haar-Stiefel null means by >= 0.05 with empirical p < 0.01 on at least 6/8 layers (while a synthetic rotational positive control passes f_skew >= 0.90 and f_Im >= 0.90). Failing any condition falsifies C3.

## Measurement specification

See `_packets/brief_2026-12-26_v2.md` (exact pinned P-013 full-1536D /
full-3584D specification, zero dimension removal). Archived companion runs:
- Static isolated embeddings (`P-007`, `FALSIFIED`): `_archive/VERDICT_2026-12-26_p007.md`
  and blind control `_archive/BLIND_REPORT_2026-12-26_p007.md`.
- Native complex `U(32)` + Hermitian phase attention vs parameter-matched real
  `O(64)` twin (`P-014`): `_archive/VERDICT_2026-12-26_p014.md` and
  `_archive/HYPOTHESIS_p014.md`.

## Data and dependencies

- Read-only frozen model weights inside repo root:
  - `LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/{config.json,tokenizer.json,model.safetensors}`
  - `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/{tokenizer.json,qwen7b_catos_meta.json,qwen7b_catos_packed.bin}`
- Python packages (`.venv-linux/bin/python`): `numpy`, `scipy`, `safetensors`,
  `torch` (BF16 cross-check).

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q51_complex_plane
