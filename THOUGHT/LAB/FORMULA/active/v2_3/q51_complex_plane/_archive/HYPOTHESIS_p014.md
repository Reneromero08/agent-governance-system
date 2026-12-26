# Q51: Functional Complex-Plane Computation in Native Unitary Phase-Attention Models vs Parameter-Matched Real Twins (P-014)

## Hypothesis

Unlike standard real-valued LLMs whose static embeddings lack intrinsic complex
pairing (P-007) and whose value-output stream suppresses imaginary rotations
(P-013 C3), a native complex-valued unitary phase-attention architecture
(C^d hidden state with Cayley unitary U(d) transitions, learned PhaseAccumulator
shifts, and Hermitian complex attention, modeled on EigenBuddy) uses its complex
phase channel to perform irreplaceable learned computation that cannot be
reproduced by a strictly parameter-matched real-valued twin (R^{2d} with Cayley
orthogonal O(2d) transitions and real dot-product attention): (1) it outperforms
the parameter-matched real twin on held-out discrete non-commutative / cyclic
composition while remaining non-inferior on standard discrete associative
key-value recall (both tasks using purely discrete real token IDs, zero complex
labels); (2) scrambling or zeroing hidden-state complex phases while preserving
every amplitude |z| causes catastrophic held-out collapse far exceeding a
matched-norm additive noise control; and (3) its full-rank held-out complex
hidden states exhibit both non-trivial Hermitian imaginary coherence
||Im(H)||_F / ||H||_F and coherent low-dimensional spectral concentration in H
and Im(H) relative to amplitude-matched random-phase controls.

## Claims

### C1: Held-Out Task Advantage and Non-Inferiority vs Parameter-Matched Real O(2d) Twin

Trained from scratch across 5 independent random seeds with matched real
trainable parameter count (within 5 percent), identical optimizer, batch size,
and training budget on purely discrete real token tasks: (a) on Task A (discrete
dihedral / cyclic state-tracking composition over sequence length L = 16 with
held-out unseen trajectories), the native complex U(d) + phase-attention model
achieves mean held-out accuracy >= 85 percent and beats the parameter-matched
real O(2d) twin by >= +5.0 percentage points (winning on at least 4/5 seeds);
and (b) on Task B (standard discrete associative key-value recall on held-out
unseen pairs), the native complex model achieves >= 80 percent held-out accuracy
and stays within <= 3.0 percentage points of (or exceeds) the parameter-matched
real O(2d) twin.
**Falsifier:** C1: across 5 independent random seeds with real trainable parameter counts matched within 5 percent and identical training budgets, the native complex U(d) + phase-attention model achieves (a) Task A mean held-out accuracy >= 0.85, beating the parameter-matched real O(2d) twin by >= +0.05 with >= 4/5 seed wins, AND (b) Task B mean held-out accuracy >= 0.80 and >= real_twin_mean - 0.03. Failing any condition falsifies C1.

### C2: Irreplaceable Learned Phase State (Amplitude-Preserving Phase Ablation)

On the trained 5-seed complex models across BOTH Task A and Task B, replacing
held-out hidden states z with either amplitude-preserving random-phase states
|z| * exp(i * phi_rand) or real-only projections Re(z) causes a mean held-out
accuracy drop >= 25 percentage points on all 5/5 seeds for both tasks, strictly
exceeding (by >= 15 percentage points) a matched small-perturbation control
(additive Gaussian noise at 5 percent relative norm), confirming that learned
phase carries essential task information rather than decorative redundancy.
**Falsifier:** C2: across all 5/5 trained seeds on BOTH Task A and Task B, amplitude-preserving phase scrambling z -> |z|*exp(i*phi_rand) AND real-only projection z -> Re(z) each reduce held-out accuracy by >= 0.25 (25 percentage points) relative to unablated complex accuracy, AND exceed the 5-percent-norm additive perturbation drop by >= 0.15 on both tasks. Failing any condition falsifies C2.

### C3: Non-Trivial Coherent Hermitian Imaginary Structure at Full Rank

On full-rank held-out complex hidden states Z in C^{N x d} (N = 256 >> d = 32,
zero dimensions removed) from all 5 seeds on both Task A and Task B, the
complex Hermitian Gram matrix H = Z Z^H satisfies non-collapsed imaginary
coherence ||Im(H)||_F / ||H||_F >= 0.10 (unlike real-projected controls where
Im(H) = 0), AND exhibits genuine phase coherence rather than random-phase
noise: both DF-EMB-01(H) and DF-EMB-01(Im(H)) are lower than 50
amplitude-matched per-entry random-phase controls (|Z| * exp(i * phi_rand)) by
>= 25 percent with empirical p < 0.02 (and lower NABLA_S-EMB-01(H)) on at least
4/5 seeds for both tasks.
**Falsifier:** C3: on full-rank held-out complex hidden states Z in C^{256 x 32} (zero truncation) across 5 seeds on BOTH Task A and Task B, mean imaginary Hermitian Gram fraction ||Im(H)||_F / ||H||_F >= 0.10 (while real-projected control equals 0.0), AND both DF-EMB-01(H) and DF-EMB-01(Im(H)) are lower than 50 amplitude-matched random-phase controls by >= 25 percent (empirical p < 0.02) on >= 4/5 seeds for both tasks. Failing any condition falsifies C3.

## Measurement specification

1. Standalone architectures (PINNED fresh implementation in PyTorch, float32
   training, float64 spectral audit; ZERO imports from EIGEN_HOLO or external lab code):
   - **Native Complex Model (C^d, d = 32 complex = 64 real coords):**
     Discrete real token embedding table -> complex vector z_0 in C^d (real +
     imag learned parameters) -> 2 stacked layers of:
     (i) Cayley unitary mixing U = (I - i A)(I + i A)^{-1} with learned
         Hermitian generator A = 0.5*(M + M^H) (verify ||U^H U - I||_F <= 1e-5);
     (ii) learned per-channel PhaseAccumulator z -> z * exp(i * theta);
     (iii) causal complex Hermitian attention: Q, K, V linear complex maps,
         Hermitian score s_{ij} = <q_i, k_j> / sqrt(d) in C, softmax on
         Re(s_{ij}) with phase-weighted value aggregation using
         exp(i * atan2(Im(s_{ij}), Re(s_{ij}) + eps)) (or Re/Im complex score
         weighting, documented clearly), residual + complex RMSNorm / modReLU;
     -> linear readout from [Re(z), Im(z)] to discrete output vocabulary logits.
   - **Parameter-Matched Real Twin (R^{2d}, 2d = 64 real coords):**
     Discrete real token embedding table -> real vector x_0 in R^{2d} -> 2
     stacked layers of:
     (i) Cayley orthogonal mixing Q = (I - S)(I + S)^{-1} with learned
         skew-symmetric generator S = 0.5*(W - W^T) (verify ||Q^T Q - I||_F <= 1e-5);
     (ii) matched real elementwise gating / bias;
     (iii) causal standard real dot-product attention (same head count & real
         width 2d), residual + RMSNorm + SiLU/GELU;
     -> linear readout to discrete output vocabulary logits.
   - Verify total real trainable parameter counts match within <= 5 percent
     (adjust real MLP/projection width if needed before training and log exact
     counts in JSON).

2. Two purely discrete real-token benchmark tasks (PINNED):
   - **Task A (Non-abelian dihedral group D_8 state tracking, L = 16):**
     Group D_8 (16 elements: rotations r^k and reflections s r^k, k in 0..7).
     Input sequence: initial group element g_0 followed by 15 random generators
     from {e, r, r^{-1}, r^2, s, s r} (pure integer token IDs, zero complex
     encoding); target at final step (and/or every step, evaluated on final-step
     exact state accuracy): exact product g_0 * a_1 * ... * a_15 in D_8 (16
     classes). Strict disjoint train (4,000 sequences) and held-out test (1,000
     sequences) with zero sequence overlap.
   - **Task B (Standard discrete associative key-value recall):**
     Vocabulary of 32 distinct keys and 16 distinct values (pure discrete token
     IDs). Each sequence presents M = 8 unique (key_j, val_j) pairs followed by
     a query key k_q drawn uniformly from the 8 presented keys; target is its
     paired value v_q (16 classes). Strict disjoint train (4,000 sequences) and
     held-out test (1,000 sequences, plus length-generalization diagnostic at
     M = 12) with zero sequence overlap.

3. Multi-seed protocol & C1/C2/C3 metrics (PINNED):
   - Train 5 independent seeds (document seeds) for BOTH models on BOTH tasks
     with identical AdamW optimizer, cosine LR schedule, batch size, and epoch
     count (verify convergence and record wall-clock + train/test loss curves).
   - For C2, on each trained complex seed's held-out test set, evaluate:
     (a) unablated accuracy;
     (b) amplitude-preserving random-phase ablation z -> |z| * exp(i * phi_rand)
         applied to post-layer-1 and post-layer-2 hidden states (averaged over 5
         random phase draws);
     (c) real-only projection z -> Re(z) + 0j;
     (d) complex conjugation z -> conj(z) (diagnostic);
     (e) 5-percent-norm additive Gaussian noise control;
     (f) matched-control real-twin sign-flip / 5-percent-norm noise ablation.
   - For C3, extract N = 256 held-out final-token complex hidden states
     Z in C^{256 x 32} (float64, zero truncation), form H = Z @ Z^H, compute:
     - f_ImGram = ||Im(H)||_F / ||H||_F (vs real-projected Im(H) = 0);
     - DF-EMB-01(H), SIGMA-EMB-01(H), NABLA_S-EMB-01(H);
     - DF-EMB-01(Im(H)) (over squared singular values / nonzero eigenvalues of
       Im(H)^T Im(H) so PR is positive and well-defined);
     - Compare against 50 amplitude-matched per-entry random-phase controls
       Z_rand = |Z| * exp(i * phi_rand) (exact same amplitudes |Z_{n,k}|!);
     - Also report circular_order(Z) and non-halving realification ratio
       PR([Re(Z), Im(Z)]) / PR(Re(Z)) as transparent diagnostics.

## FormalGen interface plan

Candidate canonical wire labels from `FORMALGEN/cli.py wires`:
- If earned status is VERIFIED or PARTIALLY_VERIFIED, author a non-vacuous,
  strictly honest `q51_complex_plane.mechanism.json` composing with
  `q07_multiscale` on canonical wire `coherence_sigma` (SIGMA-EMB-01 = 1/DF-EMB-01
  of coherent complex Hermitian Gram H, with tight non-vacuous bounds excluding
  the amplitude-matched random-phase null and explicit `"assumed"` bridge into
  `q07_multiscale`, plus Lean 4.37.1 evidence seal with zero boolean 1.0==1.0
  tests). If FALSIFIED, set `formalgen_mechanism: null`.

## Data and dependencies

- Self-generated discrete group-composition (D_8) and associative key-value
  recall datasets (pure deterministic NumPy/PyTorch generation, no external
  downloads).
- Python packages (`.venv-linux/bin/python`): `torch`, `numpy`, `scipy`.
- Runtime class: CPU (or CUDA if available), ~2-5 minutes for 5 seeds x 2 models x 2 tasks.

## Predecessor

THOUGHT/LAB/FORMULA/baselines/v2_2/q51_complex_plane

Research-Gate: diagnostic archived FORMULA v2_3 record governed by v23_gate
