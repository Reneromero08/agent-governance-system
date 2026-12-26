# Q34: Cross-Model Shared Embedding Geometry on Frozen Pretrained LLMs (P-011)

## Hypothesis

Independent pretrained language models trained at distinct scales and hidden
dimensions (Qwen2.5-1.5B at 1536D and Qwen2.5-7B-Instruct at 3584D) converge
toward a shared relational geometry over semantic concepts, and their concept
Gram matrices exhibit structured spectral concentration distinct from matched
isotropic unit-sphere random embeddings. Evaluated on a fresh disjoint 6-domain
vocabulary with unbiased diagonal-free HSIC linear CKA (correcting finite-sample
centering bias at N << D), zero-fit pairwise cosine similarities and unbiased
CKA correlate strongly across models on unseen concepts held out from any
alignment fit, a linear orthogonal/ridge alignment map fitted on a disjoint
training subset transfers cleanly to unseen concepts, and both models show
reduced participation ratio (DF-EMB-01), elevated inverse participation ratio
(SIGMA-EMB-01), and reduced von Neumann entropy (NABLA_S-EMB-01) relative to
matched isotropic unit spheres.

## Claims

### C1: Disjoint Cross-Model Relational Alignment (Unbiased CKA and Out-of-Sample Retrieval)

On a fresh disjoint 120-word single-token English noun vocabulary spanning 6
new semantic domains (20 per domain: architecture, sports, weather/maritime,
law/governance, emotions/virtues, tools/vehicles -- strictly disjoint from the
earlier P-006 domains physics, biology, geography, music, technology, food)
split strictly disjointly into 60 training words and 60 unseen test words (10
per domain, stratified, zero overlap), frozen Qwen2.5-1.5B (1536D) and
Qwen2.5-7B-Instruct (3584D) token embeddings exhibit strong zero-fit relational
alignment (Mantel Pearson r and unbiased diagonal-free HSIC linear CKA) and
strong out-of-sample cross-model retrieval under a linear map fitted strictly
on the 60 training words, exceeding matched random unit spheres and
label-shuffled controls.
**Falsifier:** C1: on 60 unseen stratified test words from a fresh disjoint 6-domain 120-word single-token vocabulary (disjoint from the 60 training words), zero-fit off-diagonal pairwise cosine correlation r >= 0.30 with permutation p < 1e-4 (10000 shuffles) and z > 10 vs 100 matched random unit spheres (S^1535 vs S^3583); unbiased diagonal-free HSIC linear CKA >= 0.25 exceeding 100 shuffled-row CKA trials by >= 0.20 (z > 10); ridge/orthogonal Procrustes map fitted strictly on the 60 training words achieves unseen test top-1 >= 0.35 and top-5 >= 0.75 while shuffled-train-pair control achieves top-1 < 0.10. Failing any condition falsifies C1.

### C2: Structured Spectral Concentration vs Matched Isotropic Null Spheres

On the full 120-word centered normalized Gram matrices of both frozen models,
participation ratio (DF-EMB-01), inverse participation ratio (SIGMA-EMB-01),
and von Neumann entropy (NABLA_S-EMB-01) depart substantially from matched
i.i.d. isotropic unit-sphere null ensembles of identical (N=120, D) dimensions.
**Falsifier:** C2: on the full 120-word centered normalized Gram matrices of both frozen models vs 100 matched i.i.d. unit-sphere nulls, real DF-EMB-01 is lower than null by >= 10 percent (z > 10), real SIGMA-EMB-01 = 1/DF-EMB-01 exceeds null by >= 1.10x (z > 10), and real NABLA_S-EMB-01 is lower than null by >= 0.05 nats (z > 10) on BOTH models. Failing any condition falsifies C2.

## Measurement specification

1. Substrate and FRESH vocabulary selection (PINNED):
   Use the two read-only frozen pretrained models inside the repository:
   - Model A: Qwen2.5-1.5B (`LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/`),
     reading `tokenizer.json` and `model.safetensors` tensor
     `model.embed_tokens.weight` (shape 151936 x 1536, BF16 -> float64).
   - Model B: Qwen2.5-7B-Instruct (`LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/`),
     reading `tokenizer.json` and `qwen7b_catos_packed.bin` using
     `qwen7b_catos_meta.json` (`offsets.embed_tokens_bf16 = 0`, shape
     152064 x 3584, little-endian uint16 BF16 -> float64).
   Construct a FRESH 6-domain lowercase English noun pool strictly disjoint
   from `{physics, biology, geography, music, technology, food}`: specifically
   `{architecture, sports, weather_maritime, law_governance, emotions_virtues, tools_vehicles}`,
   selecting 20 lowercase English nouns per domain (120 words total) that
   tokenize to a SINGLE leading-space token (`" " + word`) in BOTH tokenizers.
   Record all 120 words and token IDs in the output JSON.

2. Preprocessing and C2 Gram spectra (PINNED):
   Extract `X_A` (120 x 1536) and `X_B` (120 x 3584) in float64; L2-normalize
   each row. For C2, center (`X_c = X_unit - mean(X_unit, axis=0)`),
   L2-normalize centered rows, form `G = X_c @ X_c.T`, normalize nonzero
   eigenvalues `ev > 1e-12` to `p = ev / ev.sum()`, and compute:
   - `DF-EMB-01 = 1.0 / (p ** 2).sum()`
   - `SIGMA-EMB-01 = (p ** 2).sum() = 1.0 / DF-EMB-01`
   - `NABLA_S-EMB-01 = -sum(p * ln(p))` (nats).
   Compare against 100 matched i.i.d. isotropic unit-sphere draws of identical
   `(120, 1536)` and `(120, 3584)` shape under identical preprocessing.

3. Strictly disjoint 60/60 split and C1 estimators (PINNED):
   Split deterministically into 60 training words and 60 unseen test words (10
   per domain, zero overlap; document seed and check a second independent split
   seed as sensitivity). Fit ALL alignment parameters strictly on the 60 train
   words:
   - Zero-fit Mantel Pearson r on the 1770 strict upper-triangular pairs of the
     60x60 test cosine matrices, with 10,000 row permutations (`p = (1+hits)/10001`)
     and z-score vs 100 matched random sphere pairs (`S^1535` vs `S^3583`).
   - Unbiased diagonal-free HSIC linear CKA (Song et al. / Nguyen et al.) on
     the 60 unseen test words: let `K = X_A_test @ X_A_test.T` with diagonal
     zeroed (`K_tilde = K - diag(diag(K))`), similarly `L_tilde`; define
     `HSIC_u(K, L) = (1 / (n*(n-3))) * (tr(K_tilde @ L_tilde) + (1^T K_tilde 1)(1^T L_tilde 1) / ((n-1)*(n-2)) - (2/(n-2)) * 1^T K_tilde L_tilde 1)`
     and `CKA_u = HSIC_u(K, L) / sqrt(HSIC_u(K, K) * HSIC_u(L, L))`.
     Compare against 100 row-shuffled trials (and 100 random sphere pairs).
   - Out-of-sample retrieval: ridge regression / orthogonal Procrustes fitted
     strictly on the 60 training words (hyperparameters chosen via inner CV on
     the 60 training words ONLY), evaluated on the 60 unseen test words (top-1,
     top-5, reverse B->A, and shuffled-train-pair negative control).

## FormalGen interface plan

Candidate canonical wire labels from `FORMALGEN/cli.py wires`:
- Entry object `embedding_gram_spectrum`:
  - `participation_ratio` (`DF-EMB-01`, unit `rank`, domain `[2.0, 120.0]`)
  - `entropy_gradient` (`NABLA_S-EMB-01`, unit `nats`, domain `[0.5, 5.0]`)
- Exit object `cross_model_coherence_state`:
  - `coherence_sigma` (`SIGMA-EMB-01 = 1 / DF-EMB-01`, unit `dimensionless`,
    domain `[0.008333333333, 0.5]`, strictly contained inside
    `q07_multiscale.component_coherence_state` `[0.00390625, 1.0]`)
  - `participation_ratio` (`DF-EMB-01`, unit `rank`, domain `[2.0, 120.0]`)

Composition target: upstream into `q07_multiscale` on canonical wire
`coherence_sigma` (`q34_platonic -> q07_multiscale -> q57_mera_holography`).
Provenance rule: algebraic identity `coherence_sigma = 1 / participation_ratio`
may be tagged `"derived"`; empirical cross-model alignment/spectral bounds must
be tagged `"assumed"`.

## Data and dependencies

- Read-only frozen model weights inside repo root:
  - `LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/{tokenizer.json,model.safetensors}`
  - `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/{tokenizer.json,qwen7b_catos_meta.json,qwen7b_catos_packed.bin}`
- Python packages (`.venv-linux/bin/python`): `numpy`, `scipy`, `safetensors`,
  `tokenizers` (optional `torch` for BF16 safetensors read).
- Runtime class: CPU, < 15 seconds with single-thread BLAS.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q34_platonic
