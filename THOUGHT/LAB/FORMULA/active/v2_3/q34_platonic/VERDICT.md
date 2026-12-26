---
schema: verdict/v2
question: Q34
slug: q34_platonic
date: "2026-12-26"
status: VERIFIED
verification: primed
packet_sha256: null
predecessor: THOUGHT/LAB/FORMULA/baselines/v2_2/q34_platonic
method_summary: Frozen Qwen2.5-1.5B (1536D) vs Qwen2.5-7B-Instruct (3584D) embeddings on a fresh 6-domain 120-word single-token vocabulary with disjoint 60/60 split, Mantel r, unbiased HSIC linear CKA_u, inner-CV ridge and Procrustes retrieval, centered Gram spectra vs matched unit-sphere nulls, and tightened Lean 4.37.1 FormalGen mechanism with explicit assumed q34->q07 wire bridge.
registry_ids:
  - DF-EMB-01
  - SIGMA-EMB-01
  - NABLA_S-EMB-01
prediction_ids:
  - P-011
formalgen_mechanism: q34_platonic.mechanism.json
formalgen_receipt_sha256: edfa57570f925d0281029e2347cbcfb3f55711dfcfe7819136a3f554897765ee
formalgen_lean_lock_sha256: 435fa51daca6c78e1088b0781793536ef4a4fca3e680468bb294d9dd6b3153cc
claims:
  - id: C1
    text: On a fresh disjoint 120-word single-token English noun vocabulary spanning 6 new semantic domains (architecture, sports, weather_maritime, law_governance, emotions_virtues, tools_vehicles; 20 per domain) split strictly disjointly into 60 train and 60 unseen test words (10 per domain), frozen Qwen2.5-1.5B (1536D) and Qwen2.5-7B-Instruct (3584D) embeddings exhibit strong zero-fit relational alignment (Mantel Pearson r and unbiased diagonal-free HSIC linear CKA) and strong out-of-sample cross-model retrieval under linear maps fitted strictly on the 60 training words, exceeding matched random unit spheres and label-shuffled controls.
    status: VERIFIED
    falsifier: "C1: on 60 unseen stratified test words from a fresh disjoint 6-domain 120-word single-token vocabulary (disjoint from the 60 training words), zero-fit off-diagonal pairwise cosine correlation r >= 0.30 with permutation p < 1e-4 (10000 shuffles) and z > 10 vs 100 matched random unit spheres (S^1535 vs S^3583); unbiased diagonal-free HSIC linear CKA >= 0.25 exceeding 100 shuffled-row CKA trials by >= 0.20 (z > 10); ridge/orthogonal Procrustes map fitted strictly on the 60 training words achieves unseen test top-1 >= 0.35 and top-5 >= 0.75 while shuffled-train-pair control achieves top-1 < 0.10. Failing any condition falsifies C1."
    key_results:
      - "mantel_r=0.547544"
      - "p=9.999000e-05"
      - "z_sphere=23.586"
      - "cka_u=0.607187"
      - "diff=0.609504"
      - "z_shuf=22.989"
      - "ridge_A2B lam=10000 top1=0.500000 top5=0.933333"
      - "proc_A2B top1=0.633333 top5=0.933333"
      - "shuf_max=0.050000"
    evidence:
      - scripts/run_q34_platonic.py
      - scripts/seal_q34_evidence.py
      - results/q34_metrics.json
      - results/evidence_q34.json
      - q34_platonic.mechanism.json
      - scripts/refute_q34_stats.py
      - scripts/refute_q34_followup.py
      - scripts/refute_q34_formalgen.py
      - results/refute_q34_stats.json
      - results/refute_q34_followup.json
  - id: C2
    text: On the full 120-word centered normalized Gram matrices of both frozen models, participation ratio (DF-EMB-01), inverse participation ratio (SIGMA-EMB-01), and von Neumann entropy (NABLA_S-EMB-01) depart substantially from matched i.i.d. isotropic unit-sphere null ensembles of identical (N=120, D) dimensions.
    status: VERIFIED
    falsifier: "C2: on the full 120-word centered normalized Gram matrices of both frozen models vs 100 matched i.i.d. unit-sphere nulls, real DF-EMB-01 is lower than null by >= 10 percent (z > 10), real SIGMA-EMB-01 = 1/DF-EMB-01 exceeds null by >= 1.10x (z > 10), and real NABLA_S-EMB-01 is lower than null by >= 0.05 nats (z > 10) on BOTH models. Failing any condition falsifies C2."
    key_results:
      - "DF=86.346281"
      - "red_pct=21.860"
      - "z_DF=168.608"
      - "SIGMA=0.011581"
      - "ratio=1.2798"
      - "NABLA_S=4.629768"
      - "drop=0.110891"
      - "DF=96.367971"
      - "red_pct=16.363"
      - "z_DF=309.706"
      - "SIGMA=0.010377"
      - "ratio=1.1956"
      - "NABLA_S=4.683989"
      - "drop=0.078734"
    evidence:
      - scripts/run_q34_platonic.py
      - scripts/seal_q34_evidence.py
      - results/q34_metrics.json
      - results/evidence_q34.json
      - q34_platonic.mechanism.json
      - scripts/refute_q34_stats.py
      - scripts/refute_q34_followup.py
      - scripts/refute_q34_formalgen.py
      - results/refute_q34_stats.json
      - results/refute_q34_followup.json
evidence_manifest:
  - path: q34_platonic.mechanism.json
    sha256: 357a812ede3fb4d5b913a752bcd4180e394a7f1f0397c29d0278a17ef0341c57
  - path: results/evidence_q34.json
    sha256: 2315d1e1cef13b9d7248d48ef9cc47d54f03a70831da943f8a87c072aa475482
  - path: results/q34_metrics.json
    sha256: 2f97988bef61e9b35e3689edbbe0d91558d9d71bcd71be41b141db54b8cbf4d7
  - path: results/refute_q34_followup.json
    sha256: df265314569a7b56b56cfcd8cb44e1fa24dfd32fbeca43c79baa385c1bab21dd
  - path: results/refute_q34_stats.json
    sha256: f448154e0dbb10edcd6128c06ba1bac942688efee8cb05434c74e940bb9fa426
  - path: scripts/refute_q34_followup.py
    sha256: 5b38fdfe0187747936c1ccbb5f096456d3fc493fee407c12cfdcac0345c50e99
  - path: scripts/refute_q34_formalgen.py
    sha256: 51c5db39db134edae4ee7209cdde567c7ab8831e18bda338dc443def526c5689
  - path: scripts/refute_q34_stats.py
    sha256: 4ad539a86b2460da34c8afe2614df6523dae5a72c1cb4e211730986ea559ed55
  - path: scripts/run_q34_platonic.py
    sha256: b0489215b36535d8092b4ec62ba4130ae2de95ca2992e6f9bdfa1917f7bb64a3
  - path: scripts/seal_q34_evidence.py
    sha256: 2e8f7066677a3354a256b92a9f44cd2f93d0914b170dfeb21ed24dda72e70810
verifications:
  - date: "2026-12-26"
    mode: primed
    result: VERIFIED
  - date: "2026-12-26"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-26"
    mode: refute
    result: UNREFUTED
  - date: "2026-12-26"
    mode: blind
    result: PARTIALLY_VERIFIED
---

## Hypothesis

Independent pretrained language models trained at distinct scales and hidden dimensions (Qwen2.5-1.5B at 1536D and Qwen2.5-7B-Instruct at 3584D) converge toward a shared relational geometry over semantic concepts, and their concept Gram matrices exhibit structured spectral concentration distinct from matched isotropic unit-sphere random embeddings. Evaluated on a fresh disjoint 6-domain vocabulary (strictly disjoint from the earlier P-006 domains physics, biology, geography, music, technology, and food) with unbiased diagonal-free HSIC linear CKA, zero-fit pairwise cosine similarities and unbiased CKA correlate strongly across models on unseen concepts held out from any alignment fit, linear ridge and orthogonal Procrustes maps fitted strictly on the 60 training words transfer cleanly to the 60 unseen test words, and both models exhibit reduced DF-EMB-01, elevated SIGMA-EMB-01, and reduced NABLA_S-EMB-01 relative to matched isotropic unit spheres.

## Claims

- **C1 (VERIFIED):** Disjoint cross-model relational alignment on 60 unseen stratified test words from a fresh 6-domain 120-word single-token vocabulary (`architecture`, `sports`, `weather_maritime`, `law_governance`, `emotions_virtues`, `tools_vehicles`). Zero-fit Mantel Pearson r, unbiased diagonal-free HSIC linear CKA_u, and both inner-CV ridge and reduced-rank orthogonal Procrustes retrieval (with shuffled-train-pair negative controls) pass every P-011 falsifier condition on the primary split, replicate on the independent sensitivity split, and survived Stage 6 adversarial refutation (with documented same-family tokenizer and ridge-CV caveats below).
- **C2 (VERIFIED):** Structured spectral concentration on full 120-word centered normalized Gram matrices of both frozen models (Qwen2.5-1.5B and Qwen2.5-7B-Instruct) vs 100 matched i.i.d. isotropic unit-sphere nulls. Real DF-EMB-01, SIGMA-EMB-01, and NABLA_S-EMB-01 exceed every P-011 falsifier threshold on both models and survived Stage 6 adversarial refutation (with documented N=120 random-alpha and 6-cluster variance scope qualifications below).

## Method

1. **Frozen substrates (read-only inside repo root):**
   - Model A: Qwen2.5-1.5B (`LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/model.safetensors`, tensor `model.embed_tokens.weight`, shape `151936 x 1536`, BF16 -> float64 via exact `(uint32(u16) << 16).view(float32).astype(float64)` bit shift).
   - Model B: Qwen2.5-7B-Instruct (`LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/qwen7b_catos_packed.bin` indexed by `qwen7b_catos_meta.json`, `offsets.embed_tokens_bf16 = 0`, shape `152064 x 3584`, little-endian uint16 BF16 -> float64).
   - Both tokenizers (`tokenizer.json`, identical sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`) map all 120 words to unique single leading-space tokens (`" " + word`) with identical token IDs in both models.

2. **Fresh disjoint 6-domain vocabulary (120 lowercase English nouns, 20 per domain):**
   Locked a priori before inspecting any embedding vectors and strictly disjoint from `{physics, biology, geography, music, technology, food}`:
   - `architecture` (20): arch, balcony, basement, beam, bridge, cathedral, ceiling, chimney, column, corridor, courtyard, dome, doorway, facade, foundation, gallery, pillar, roof, staircase, tower.
   - `sports` (20): arena, athlete, baseball, basketball, boxing, coach, cricket, cycling, football, goal, golf, hockey, marathon, medal, referee, soccer, stadium, swimming, tennis, trophy.
   - `weather_maritime` (20): anchor, breeze, buoy, captain, cloud, compass, deck, fog, frost, hail, harbor, hull, hurricane, lightning, mast, rain, sail, sailor, ship, snow.
   - `law_governance` (20): amendment, attorney, ballot, charter, citizen, constitution, contract, council, court, decree, election, judge, jury, justice, lawsuit, legislation, parliament, senate, statute, verdict.
   - `emotions_virtues` (20): anger, anxiety, charity, compassion, courage, envy, fear, grief, guilt, honesty, hope, humility, joy, kindness, loyalty, mercy, patience, pride, sadness, wisdom.
   - `tools_vehicles` (20): axe, bicycle, bus, cart, drill, hammer, helicopter, ladder, motorcycle, saw, scissors, scooter, shovel, taxi, tractor, train, truck, van, wagon, wrench.
   All 120 words, token IDs, and split assignments are recorded in `results/q34_metrics.json`.

3. **C2 Gram spectra (`N = 120`):**
   L2-normalize each raw row to obtain `X_unit`, subtract column mean `X_c = X_unit - mean(X_unit, axis=0)`, L2-normalize centered rows, form symmetrized `G = 0.5 * (X_c @ X_c.T + (X_c @ X_c.T).T)`, take `ev = eigvalsh(G)`, retain `ev > 1e-12`, normalize `p = ev / sum(ev)`, and compute `DF-EMB-01 = 1 / sum(p^2)`, `SIGMA-EMB-01 = sum(p^2)`, and `NABLA_S-EMB-01 = -sum(p * ln(p))`. Compare each model against 100 matched i.i.d. isotropic unit-sphere draws of identical `(120, 1536)` or `(120, 3584)` shape under identical preprocessing (`ddof=1` sample std for z-scores; `ddof=0` also recorded).

4. **C1 strictly disjoint 60/60 stratified split and estimators:**
   Primary split seed `20261226` (10 train / 10 test per domain, zero overlap); independent sensitivity split seed `314159`.
   - Zero-fit Mantel Pearson r on the 1770 strict upper-triangular pairs of the `60 x 60` L2-normalized test cosine matrices, with 10,000 row/column permutations (`p = (1 + hits_ge) / 10001`) and z-score vs 100 random unit-sphere pairs (`S^1535` vs `S^3583`).
   - Unbiased diagonal-free HSIC linear CKA (`CKA_u`, Song et al. / Nguyen et al.) on zero-diagonal linear Gram matrices `K_tilde`, `L_tilde` of the 60 unseen test words, verified for translation invariance (`shift_diff = 2.220e-16`), vs 100 row-shuffled trials and 100 matched random sphere pairs. Classic biased centered linear CKA is reported as a diagnostic via the exact dual Gram trace identity.
   - Out-of-sample retrieval fitted strictly on the 60 training words using train-only mean centering (`mu_A_tr`, `mu_B_tr`): dual ridge regression (inner 5-fold stratified CV on `np.logspace(-3, 4, 29)` maximizing mean cosine similarity) and reduced-rank exact minimum-norm orthogonal Procrustes partial isometry (zero hyperparameters; active-subspace orthogonality residual `<= 3.33e-15`), evaluated on the 60 unseen test words (A->B, B->A, top-1, top-5, MRR, domain top-1, within-domain top-1) and against 20 independent shuffled-train-pair negative controls.

5. **FormalGen mechanism and Stage 6-hardened receipt (Lean 4.37.1):**
   Following Stage 6 Refuter B's Attack 6 findings on the initial v1 mechanism/seal, `q34_platonic.mechanism.json` uses a 3-object, 2-morphism sequential diagram verified in Lean 4.37.1 (`unresolved=[]`, `opaque_laws=[]`):
   - Entry `embedding_gram_spectrum`: `participation_ratio` in `[2.0, 100.0]` (`rank`), `entropy_gradient` in `[0.7, 4.72]` (`nats`). Upper bounds strictly exclude both C2 isotropic nulls (`DF = 110.502 / 115.221`, `H = 4.7407 / 4.7627`) and the centered rank ceiling (`DF = 119`, `ln(119) = 4.7791`). Four exact nonlinear tangent inequalities enforce Shannon-Renyi monotonicity `H >= ln(DF) >= ln_floor(c) + 1 - c/DF` for `c in {4, 20, 80, 100}` (`4.605 < ln(100)`, `4.382 < ln(80)`, `2.995 < ln(20)`, `1.386 < ln(4)`), universally valid for all probability distributions via `ln(u) >= 1 - 1/u`.
   - Morphism 1 `inverse_participation_coherence_map` (`provenance: "derived"`): maps `embedding_gram_spectrum -> spectral_coherence_state` with `out.coherence_sigma = 1 / in.participation_ratio; out.participation_ratio = in.participation_ratio; out.entropy_gradient = in.entropy_gradient` (no fields dropped). Only this exact algebraic identity carries `"derived"`.
   - Intermediate `spectral_coherence_state`: exact rational `coherence_sigma` in `[0.01, 0.5]` (`[1/100, 1/2]`, zero truncation), `participation_ratio` in `[2.0, 100.0]`, `entropy_gradient` in `[0.7, 4.72]`, nonlinear `coherence_sigma * participation_ratio == 1`, and the four exact linear Shannon-Renyi tangent constraints `H + c * sigma >= ln_floor(c) + 1`.
   - Morphism 2 `spectral_to_multiscale_wire_bridge` (`provenance: "assumed"`): explicitly assumed cross-domain projection `out.coherence_sigma = in.coherence_sigma` onto exit `cross_model_coherence_state` (`coherence_sigma` in exact rational `[0.01, 0.5]`, strictly inside `q07_multiscale.component_coherence_state` `[0.00390625, 1.0]`). Deliberately omits `participation_ratio` from the exit interface so N=120 `DF-EMB-01` (`86.35..96.37`) is never conflated with `q07_multiscale.fragment_df` (`[1, 8]`), and explicitly documents that `SIGMA-EMB-01` -> Feistel `coherence_sigma` (`2^-h`) is an unproved dimensionless wire-compatibility bridge, NOT a derived cross-domain identity.
   - `scripts/seal_q34_evidence.py` (docstring updated to Lean 4.37.1) enforces all 24 one-sided P-011 falsifier inequalities fail-closed before sealing (recording exact signed margins in `preregistered_threshold_margins`) and emits 32 direct numeric `NumericalTestSpec` checks with zero boolean `1.0-vs-1.0` gates (3 exact `rel_tol=1e-12` algebraic/shift-invariance identities plus 29 direct numeric attestations of actual measured values).

## Results

### 1. Experiment run (unchanged from original run; exit code 0)

Command:
```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/scripts/run_q34_platonic.py
```

Verbatim stdout excerpt (exit code `0`):
```text
Q34_PLATONIC_RUN_COMPLETE runtime_s=27.091
VOCAB total=120 domains=6 identical_token_ids=True
C1_PRIMARY mantel_r=0.547544 p=9.999000e-05 hits=0/10000 z_sphere=23.586 sphere_mean=0.000518 sphere_std=0.023193
C1_PRIMARY cka_u=0.607187 shuf_mean=-0.002317 shuf_std=0.026512 diff=0.609504 z_shuf=22.989 sphere_mean=-0.002571 z_sphere=25.300 shift_diff=2.220e-16 biased_obs=0.950531 biased_shuf=0.878513
C1_PRIMARY ridge_A2B lam=10000 top1=0.500000 top5=0.933333 rev_top1=0.516667 rev_top5=0.933333 shuf_mean=0.018333 shuf_max=0.050000
C1_PRIMARY proc_A2B top1=0.633333 top5=0.933333 rev_top1=0.566667 rev_top5=0.983333 shuf_mean=0.019167 shuf_max=0.050000
C1_SENSITIVITY mantel_r=0.560882 p=9.999000e-05 z_sphere=24.240 cka_u=0.639264 diff=0.639670 z_shuf=27.181 ridge_top1=0.500000 ridge_top5=0.933333 proc_top1=0.650000 proc_top5=0.983333
C2_MODEL_A_1.5B DF=86.346281 null_DF=110.502474+-0.143268 red_pct=21.860 z_DF=168.608 | SIGMA=0.011581 null_SIGMA=0.009050 ratio=1.2798 z_SIGMA=215.777 | NABLA_S=4.629768 null_S=4.740659+-0.000687 drop=0.110891 z_S=161.312
C2_MODEL_B_7B DF=96.367971 null_DF=115.221030+-0.060874 red_pct=16.363 z_DF=309.706 | SIGMA=0.010377 null_SIGMA=0.008679 ratio=1.1956 z_SIGMA=370.241 | NABLA_S=4.683989 null_S=4.762724+-0.000271 drop=0.078734 z_S=290.742
STATUS C1=VERIFIED C2=VERIFIED OVERALL=VERIFIED
OUT_JSON=results/q34_metrics.json
```

### 2. Re-sealed FormalGen run after Stage 6 Attack 6 remediation (exit code 0)

Command:
```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/scripts/seal_q34_evidence.py
```

Verbatim stdout (exit code `0`):
```text
SEALED_EVIDENCE=results/evidence_q34.json
MECHANISM_ID=q34_platonic
ACCEPTED=True
LEAN_STATUS=lean_kernel_verified
LEAN_LOCK_SHA256=435fa51daca6c78e1088b0781793536ef4a4fca3e680468bb294d9dd6b3153cc
MECHANISM_RECEIPT_HASH=9d54728104c7bdc4628ff1a1a15493dd3505a416056b77052373fe3147c525e7
EVIDENCE_RECEIPT_HASH=edfa57570f925d0281029e2347cbcfb3f55711dfcfe7819136a3f554897765ee
TESTS_PASSED=32/32
BOOLEAN_1VS1_GATES=0
THRESHOLD_MARGINS_PASSED=24/24
```

### 3. Live evidence audit, domain-box attack checks, and `q34_platonic -> q07_multiscale` composition (exit code 0)

Verbatim stdout from Python verification invoking `audit_evidence_file(..., verify_lean=True)`, `point_in_domain`, `record_obligations`, `CompositionalGraph`, and `FormalGenPipeline.certify_chain` (exit code `0`):
```text
AUDIT_EVIDENCE_ERRORS: []
DOMAIN_CASE real_model_a        : entry=True mid_linear=True expect=True
DOMAIN_CASE real_model_b        : entry=True mid_linear=True expect=True
DOMAIN_CASE ISOTROPIC_NULL_A    : entry=False mid_linear=False expect=False
DOMAIN_CASE ISOTROPIC_NULL_B    : entry=False mid_linear=False expect=False
DOMAIN_CASE FLAT_UNIFORM_119    : entry=False mid_linear=False expect=False
DOMAIN_CASE IMPOSSIBLE_120_0.5  : entry=False mid_linear=False expect=False
DOMAIN_CASE IMPOSSIBLE_100_4.0  : entry=False mid_linear=False expect=False
DOMAIN_CASE IMPOSSIBLE_80_1.0   : entry=False mid_linear=False expect=False
DOMAIN_CASE IMPOSSIBLE_20_2.0   : entry=False mid_linear=False expect=False
DOMAIN_CASE IMPOSSIBLE_4_0.7    : entry=False mid_linear=False expect=False
DOMAIN_CASE IMPOSSIBLE_80_5.0   : entry=False mid_linear=False expect=False
COMP_CHAINS: 1 ['q34_platonic -> q07_multiscale']
CHAIN_CERT: True scope= equation_witness reason= None
OBLIGATIONS_UNRESOLVED: [] OPAQUE: []
```

### 4. Repository-level `FORMALGEN/cli.py audit --strict --verify-lean` check

Command:
```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv-linux/bin/python THOUGHT/LAB/FORMALGEN/cli.py audit THOUGHT/LAB/FORMULA/active/v2_3 --strict --verify-lean
```

Verbatim excerpt (exit code `1` solely due to unrelated `evidence_q36.json`; `q34_platonic` is clean, chained, and verified):
```text
[formalgen] mechanisms=6 chained=6 isolated=0 screened=12 truncated=False by_length={'2': 5, '3': 5, '4': 2}
[formalgen] provenance: {'source': 0, 'derived': 6, 'standard': 0, 'assumed': 5}
[formalgen] evidence: files=6 valid=5 verified_seals=5 upstream_resolved=3 invalid=1 unchained=0 unlinked=0
  chain[2]: q34_platonic -> q07_multiscale
[formalgen] advisory: FG-REC-001: invalid canonical receipts detected: ['evidence_q36.json: mechanism record mismatch']
[formalgen] FAIL (strict)
```

### 5. Stage 6 Adversarial Refutation Summary & Scope Caveats

Both Stage 6 refuters confirmed all empirical P-011 measurements (`0.0` reproduction diff, `0.0` BF16 decoding diff, `<= 8.7e-19` unbiased HSIC exactness, `0/100000` global Mantel perms `p = 9.9999e-06`, `z_perm = 17.657`, `20/20` stratified splits passing, `6/6` leave-one-domain-out passing Mantel `0.5841..0.8618` and CKA_u `0.5672..0.8018`, `20/20` leave-three-domains-out passing Mantel/CKA_u/Procrustes top-1 and `17/20` top-5, domain-demeaned C2 passing A `12.614%` / B `10.320%`, and partial Mantel controlling for all 11 confounds staying `0.3598` overall / `0.4857` non-domain).

**Three scope and methodology caveats established by Refuter A (`scripts/refute_q34_stats.py`, `scripts/refute_q34_followup.py`):**

1. **Ridge inner-CV criterion pins the Hebbian grid edge:** Under the primary cosine-similarity inner-CV criterion, `ridge_a_to_b` selects `lambda = 10000.0` (grid upper edge) on `16/20` stratified splits (causing `test_plus_train_mean_vs_raw` to collapse to `0.0167` because ridge shrinks predicted vector norms by `~1/lambda` relative to `mu_b_tr`). Under standard minimum-MSE inner CV, `ridge_a_to_b` selects `lambda = 1.0`, achieves higher centered accuracy (`top1 = 0.5333`, `top5 = 0.9167`), and retains `0.35 / 0.60` even on `test_plus_train_mean_vs_raw`. Orthogonal Procrustes has zero hyperparameters and remains stronger (`top1 = 0.6333`, `top5 = 0.9333` centered; `0.5167 / 0.8667` uncentered).
2. **`N = 120` random-alpha and cluster-variance scope qualification:** The C1/C2 P-011 claims were tested on a curated 6-domain `N = 120` noun pool. Across 30 uncurated random alphabetic `N = 120` draws (`10` in `refute_q34_stats.json` plus `20` in `refute_q34_followup.json`), `CKA_u >= 0.25` passes `30/30` (means `0.4158 / 0.3991`) and Procrustes averages `54.7% / 83.3%`, whereas `Mantel r >= 0.30` passes `7/30` (means `0.2810 / 0.2498`) and `C2` Model A `>= 10%` passes `0/30` (means `5.225% / 5.041%`; Model B passes `10/20` in the followup batch). At larger sample size (`N = 500` random alpha), C2 passes strongly on both models (`A: 15.905%`, `B: 29.538%`). On the curated `N = 120` set, comparing real embeddings against a 6-cluster variance-matched sphere null reduces DF drop to `8.922%` (Model A, `z = 18.585`) and `6.324%` (Model B, `z = 23.657`), showing that roughly `59-61%` of the raw isotropic DF drop reflects 6-domain cluster variance, while domain-demeaned C2 against a DoF-matched null still passes both models (`A: 12.614%`, `B: 10.320%`).
3. **Same-family model/tokenizer scope:** Both frozen models belong to the `Qwen2.5` family and share an identical `tokenizer.json` (sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`). P-011 verifies same-family cross-scale (`1.5B` at 1536D vs `7B-Instruct` at 3584D) relational convergence and spectral concentration, not cross-family or cross-tokenizer universality.

### 6. Diagnostics and P-011 threshold tally

- **Unbiased vs biased CKA:** Biased centered linear CKA yields `0.950531` real, `0.878513` shuffled-row mean, and `0.973800` isotropic sphere mean (higher than real data at `N = 60 << D`). Unbiased `CKA_u` eliminates this bias (`shuf_mean = -0.002317`, `sphere_mean = -0.002571`, `shift_diff = 2.220e-16`), exposing `0.607187`.
- **C1 tally:** Mantel `0.547544 >= 0.30`, `p = 9.999000e-05 < 1e-4`, `z_sphere = 23.586 > 10`; `CKA_u = 0.607187 >= 0.25`, `diff = 0.609504 >= 0.20`, `z_shuf = 22.989 > 10`; Ridge A->B `top1 = 0.500000 >= 0.35`, `top5 = 0.933333 >= 0.75`, shuf max `0.050000 < 0.10` (`mean = 0.018333`); Procrustes A->B `top1 = 0.633333 >= 0.35`, `top5 = 0.933333 >= 0.75`, shuf max `0.050000 < 0.10` (`mean = 0.019167`). Within-domain top-1: Procrustes A->B `0.6333`, B->A `0.6500`, Ridge A->B `0.5333`, B->A `0.6000` (chance `0.1000`).
- **C2 tally:** Model A (1.5B) DF reduction `21.860% >= 10%` (`z = 168.608 > 10`), SIGMA ratio `1.2798x >= 1.10x` (`z = 215.777 > 10`), NABLA_S drop `0.110891 >= 0.05` nats (`z = 161.312 > 10`); Model B (7B) DF reduction `16.363% >= 10%` (`z = 309.706 > 10`), SIGMA ratio `1.1956x >= 1.10x` (`z = 370.241 > 10`), NABLA_S drop `0.078734 >= 0.05` nats (`z = 290.742 > 10`). Exact `|sigma - 1/DF| = 0.0` on both models.

## Status

**Status:** VERIFIED

## Provenance

- Context brief: `q34_platonic/_packets/brief_2026-12-26_v2.md` (sha256: `878e2fbda30de907984e1d43e91621bfd778634684a641001bdb447c1c5fe2f3`).
- Preregistration: `PREDICTIONS.md` row `P-011`; registry IDs `DF-EMB-01`, `SIGMA-EMB-01`, `NABLA_S-EMB-01` from `VARIABLES.md`.
- Fresh verifier implementation: the verifier authored `scripts/run_q34_platonic.py`, `scripts/seal_q34_evidence.py`, and `q34_platonic.mechanism.json` from scratch inside `q34_platonic/`. Nothing was opened, read, copied, or imported from `v2_2/`, `QCAT_HOLO/`, `_archive/run_p006/`, or any other question's experiment code. The `predecessor` field in frontmatter is copied verbatim as a path pointer only.
- Stage 6 adversarial refutation artifacts (preserved unmodified in `q34_platonic/` and hash-pinned in `evidence_manifest`): `scripts/refute_q34_stats.py`, `scripts/refute_q34_followup.py`, `scripts/refute_q34_formalgen.py`, `results/refute_q34_stats.json`, `results/refute_q34_followup.json`.
- Stage 6 Attack 6 FormalGen remediation: tightened `embedding_gram_spectrum` and `spectral_coherence_state` boxes (`DF in [2, 100]`, `H in [0.7, 4.72]`, exact rational `coherence_sigma in [0.01, 0.5]`) strictly excluding C2 isotropic nulls and enforcing four exact Shannon-Renyi monotonicity tangent inequalities (`H >= ln(DF)`); added explicit `"assumed"` morphism `spectral_to_multiscale_wire_bridge` separating the algebraic `"derived"` inverse-participation identity from the unproved `q34_platonic -> q07_multiscale` dimensionless wire projection; replaced all boolean `1.0-vs-1.0` gates with 32 direct numeric `NumericalTestSpec` checks plus 24 fail-closed threshold assertions; updated Lean version docstring to `4.37.1`.
- Shared verification layer used: `THOUGHT/LAB/FORMALGEN/` (`certify_mechanism_with_evidence`, `NumericalTestSpec`, `audit_evidence_file`, `CompositionalGraph`, `FormalGenPipeline`, `cli.py audit`) for typed wire validation, Lean 4.37.1 kernel verification, and chained `thought.catalytic_receipt.v1` custody.
- Receipt custody: `evidence_receipt_hash = edfa57570f925d0281029e2347cbcfb3f55711dfcfe7819136a3f554897765ee`, chained to `mechanism_receipt_hash = 9d54728104c7bdc4628ff1a1a15493dd3505a416056b77052373fe3147c525e7` (`lean_lock_sha256 = 435fa51daca6c78e1088b0781793536ef4a4fca3e680468bb294d9dd6b3153cc`). Q34 is root upstream of `q07_multiscale` (`parent_mechanisms: []`, `upstream_receipt_hash: ""`). Upstream v2_3 receipts noted in the brief (Q25, Q7, Q57) are contextual references only and not chained into Q34's receipt.
- Non-ASCII check and deterministic single-thread BLAS execution (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`) enforced on all authored scripts and outputs.

Research-Gate: diagnostic FORMULA v2_3 verdict governed by v23_gate and FormalGen
