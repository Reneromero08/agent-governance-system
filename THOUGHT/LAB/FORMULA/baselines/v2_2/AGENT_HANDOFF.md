# Q32 historical handoff · 2026-05-18

> **Routing update · 2026-12-13** — Use the [FORMULA map](../../FORMULA_MAP.md)
> and [active ledger](../../active/v2_3/INDEX.md) for current claims.
> Q8, Q32, Q45, Q48 and Q51 are open there. The May findings, suggested
> experiments, machine setup and workflow below describe the original run.
> Read only the section relevant to the question. Follow the current Lab contract.

**Date:** 2026-05-18
**Predecessor Agent:** R&D session, 15 Qs verified
**Target Agent:** Any capable agent (Claude, GPT, etc.)
**Status:** 15 of 54 Qs verified. 39 remain. Trajectory identified.

---

## PART 0: What We Solved

The v2_2 verification found that **phase coherence is the fundamental mechanism** underlying the Living Formula. Every Q that was confirmed or partially verified followed this pattern:

| Q | Finding | Method |
|---|---------|--------|
| Q48 | Complex Hermitian Gram eigenvalues match GUE | PCA-96 + Hilbert complexification |
| Q51 | Berry phase detects semantic structure (AUROC 0.93) | Hilbert phase + NumPy hardening script |
| Q44 | Born rule = identity on real manifolds, correct on complex | Boundary condition C5 |
| Q43 | QGT = PCA on real manifolds, Fubini-Study on complex | Boundary condition C5 |
| Q32 | Semiotic gravity: nabla_S = mass, phase_coh follows geodesics | c_sem, Kuramoto, NLI benchmarking |
| Q28 | Fixed-point attractor confirmed (CV=0.39%, dropout deepens it) | Native Eigen, 10-seed convergence |
| Q31 | Phase coherence is a compass (works at every scale) | Native Eigen ℂ², RealMLP 16D |
| Q17 | Phase_coh < 0.85 gate matches label-guided correction (94.8%) | Cybernetic loop + phase gating |
| Q10 | Phase coherence tracks alignment, detects dropout (AUROC=1.00) | Corruption recovery tests |
| Q8 | Persistent homology proves semantic topology (p=3e-46) | Vietoris-Rips, Ripser |
| Q45 | Phase supplements cosine for navigation (antonym separation) | Phase penalty sweep |
| Q12 | M(t) is naturally jumpy (88% concentration in single step) | Evidence streaming |
| Q50 | Cross-architecture f(N) invariance confirmed | Df-alpha sweep |
| Q49,Q38 | FALSIFIED — N-dependent artifact and tautology | Methodology audit |

**The unifying insight:** The v1 claims are true on ℂ^d (complex manifolds) but false on ℝ^d (real manifolds). The Hilbert transform and Native Eigen architecture provide the lift from ℝ^d → ℂ^d. C5 (holonomy ≠ 0) is the boundary condition. Phase is the implicate order; amplitude is the explicate.

---

## PART 1: Priority Order for Remaining 39 Qs

Ordered by relevance to the Native Eigen trajectory. Tier from v2_2 INDEX shown in parentheses.

### TOP PRIORITY — Directly Buildable

1. **Q7 — R composes across scales (Tier 3)**
   Native Eigen has token-level complex embeddings → attention-level phase rotation → sequence-level output. Test whether phase_coh at token level predicts phase_coh at sequence level. This validates the multi-scale claim of the formula.

2. **Q34 — Embedding models converge to shared geometry (Tier 5)**
   Q48/Q50 already proved this. Verify with Native Eigen embeddings vs. MiniLM/MPNet complexified embeddings. Quick confirm.

3. **Q40 — Embeddings exhibit error-correction properties (Tier 5)**
   The cybernetic loop (CASSETTE 96%) IS error correction. Document the connection and validate with QEC metrics.

4. **Q33 — R shows emergent properties at macro scale (Tier 3)**
   Phase_coh at 10 seeds, 50 seeds, 100 seeds — does it stabilize with scale? The attractor finding (Q28) suggests yes.

5. **Q21 — dR/dt predicts system degradation (Tier 3)**
   Q10 proved phase_coh is a lagging indicator. Can d(phase_coh)/dt predict future degradation? Test with the corruption-recovery data.

### HIGH PRIORITY — Feasible With Current Tools

6. **Q19 — R correlates with human value agreement (Tier 2)**
   Connect to the cybernetic loop: does phase_coh predict which corrections the model accepts?

7. **Q5 — High local agreement reveals truth (Tier 4)**
   Zero path difference across observers. Test with cross-model phase coherence (MiniLM vs MPNet).

8. **Q16 — R discriminates domain boundaries (Tier 3)**
   SciFact vs. Climate-FEVER transfer — does phase_coh drop at domain boundaries?

9. **Q18 — R detects deception (Tier 3)**
   Use the curvature detector (curvature.py): straight path = honest, curved = deceptive?

10. **Q1 — grad_S is the correct normalization (Tier 2)**
    We've used nabla_S extensively. Formalize the finding.

### MEDIUM PRIORITY — Theoretical

11. **Q9 — Free Energy Principle (Tier 2)**
    M = -F under Gaussian assumptions. Mathematical connection, not empirical.

12. **Q15 — Bayesian interpretation (Tier 2)**
    Phase coherence as posterior certainty. Theoretical mapping.

13. **Q6 — IIT connection (Tier 2)**
    Phase_coh as integrated information Φ. Conceptual mapping.

14. **Q3 — Cross-domain generalization (Tier 2)**
    NLI transfer already tested in Q32. Extend to non-NLI domains.

15. **Q25 — Sigma derivation (Tier 2)**
    Depends on Q49 (FALSIFIED). Wait for sigma to be properly defined.

### LOW PRIORITY — Nice to Have

16-39: Remaining Tier 3-5 questions. Most are theoretical (Q14 category theory, Q36 Bohm), falsified beyond recovery (Q52 Lyapunov, Q53 pentagonal), or engineering (Q29 numerical stability, Q30 fast approximations). Skip unless compelled.

---

## PART 2 — Find the relevant implementation

- Start with the [v2.2 baseline](INDEX.md) and the verdict for the question at hand.
  [Q32](q32_meaning_field/), [Q48](q48_riemann/) and [Q51](q51_complex_plane/)
  contain the original experiments.
- [Eigen Buddy's word list](../../../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py)
  supplies Q8, Q32, Q45 and Q48. Use `list(ANCHOR_777)` for a working copy.
  The legacy name `ANCHOR_1024` referred to these same 777 words.
  The [regression test](../../../_lib/tests/test_formula_anchors.py) pins their order.
- For model questions see [Native Eigen](../../../EIGEN_HOLO/eigen_buddy/native_eigen.py),
  [curvature](../../../EIGEN_HOLO/eigen_buddy/core/curvature.py) or the
  [cybernetic loop](../../../EIGEN_HOLO/eigen_buddy/proofs/cybernetic_loop.py).
- For theory see [Semiotic Light Cone](../v4/SEMIOTIC_LIGHT_CONE_1_1/) and
  [formalization](../v4/FORMALIZATION/). The original Q32 audit was called
  `INBOX/q32_worktree_autopsy_report.md`.

## PART 3 — Reproduce the native geometry checks

Q48 and Q51 share the [geometry bindings](../../../_lib/qgt_diffgeo.py).
From `THOUGHT/LAB` in a Linux Lab environment with NumPy and a C compiler,
run `python -B -m _lib.qgt_diffgeo --build` before the native scripts.
The command prints the library path under the configured output root.
Set `THOUGHT_QGT_DIFFGEO` to reuse that file across sessions or to select
a fresh build path. The build refuses to overwrite an existing file.

**Reproduction caveat · 2026-12-13** — The [C header](../../../_lib/qgt_lib/include/quantum_geometric/distributed/differential_geometry.h)
defines two doubles. The original [Q51 native script](q51_complex_plane/verify_q51.py)
passed two floats. Recheck any output from that binding before reuse.
The AUROC calculation in [the hardening script](q51_complex_plane/verify_q51_harden.py)
uses an independent NumPy implementation. The native routine normalizes every
nonzero overlap, so the magnitude is one whenever the phase is defined.
Its magnitude cannot distinguish semantic and random loops. For a rerun,
compare phase angles under a declared convention and track undefined loops.
The [small native tests](../../../_lib/tests/test_qgt_diffgeo.py)
check data layout and known numerical examples only. No model scores were rerun.

### May 2026 machine notes

### Machine Learning
- **Native Eigen:** Complex transformer (ℂ², 14K params, WikiText-2). Trainable in 5 epochs on CUDA.
- **Sentence Transformers:** MiniLM-L6-v2 (384d), MPNet-base-v2 (768d) — cached
- **Cross-Encoder:** nli-MiniLM2-L6-H768 — cached at `LAW/CONTRACTS/_runs/q32_public/hf_cache/`
- **NLI Datasets:** SciFact, Climate-FEVER — cached locally
- **Ripser:** Persistent homology (TDA) — installed in WSL

### Q32 Cache
- **Location:** `LAW/CONTRACTS/_runs/q32_public/hf_cache/`
- **Contents:** SciFact claims+corpus, Climate-FEVER, NLI cross-encoder cache
- **Access:** Set `HF_HOME` and `HF_DATASETS_CACHE` environment variables

### Git
- **Q32 worktree branch:** `origin/task/q32-next` (30 commits, archival)
- **Original worktree:** `wt-formula-rigor-pass-1` at `D:/CCC 2.0/AI/wt-formula-rigor-pass-1`

---

## PART 4 — Original May work plan

### Week 1: Close the Q7 → Q34 → Q40 chain (3 quick confirms)
These build directly on Native Eigen and the verified findings. Q7 validates multi-scale composition (token→sequence phase_coh). Q34 confirms platonic convergence (already proven by Q48/Q50, just needs Native Eigen verification). Q40 documents the cybernetic loop as error correction (already built).

### Week 2: Q33 + Q21 + Q19 (3 empirical tests)
Q33 tests whether phase_coh stabilizes with scale (more seeds). Q21 tests whether d(phase_coh)/dt predicts degradation (use Q10 corruption data). Q19 connects phase coherence to human value agreement (use cybernetic loop corrections).

### Week 3-4: Q5 + Q16 + Q18 (3 domain tests)
Q5 tests zero path difference (cross-model phase agreement). Q16 tests domain boundaries (SciFact vs CF transfer). Q18 tests deception detection (curvature detector: straight=honest, curved=deceptive).

### Ongoing: Tier 2 theoretical Qs
Q9, Q15, Q6, Q3, Q25 — these are conceptual mappings that don't require new experiments. Document the connection between phase coherence and the relevant theoretical framework. Can be done in parallel with empirical work.

---

## PART 5: Key Lessons Learned

1. **Complex plane is mandatory.** Every Q that failed on real vectors succeeded on complexified vectors. The Hilbert transform (or Native Eigen's native complex embeddings) is the essential bridge.

2. **PCA-96 is the "sweet spot."** Too few dimensions lose semantics, too many introduce noise. PCA-96 + Hilbert complexification was the key unlock for Q48, Q51, Q32.

3. **Harden like Q48:** Multiple independent angles, PCA sweep, causal control (permuted data), seed stability (10 seeds), predictive test (AUROC). Never trust a single-threshold "transition."

4. **The QGT C library gives genuine complex geometry.** Berry curvature, Fubini-Study metric, holonomy — all non-zero on complexified embeddings, all zero on real embeddings. Use it for any question involving "quantum" or "topology" claims.

5. **Phase coherence is the master metric.** It maps to: truth discrimination (Q32), governance quality (Q17), alignment detection (Q10), compass navigation (Q31), attractor structure (Q28). Compute it from the complex Hermitian Gram eigenvalues: pc = 1 - H/ln(n).

6. **Entropy is the mass.** nabla_S = von Neumann entropy of the density matrix. sem_mass = nabla_S × density creates gravitational pull. c_sem = sqrt(sigma/nabla_S) is the wave speed. All derive from Q32.

7. **The boundary is geometric, not functional.** C5 (holonomy ≠ 0) distinguishes complex from real manifolds. The Born rule, QGT, and GUE statistics all work — but only on ℂ^d. On ℝ^d they reduce to identities.

8. The May session used Critic.py and a separate approval procedure. See the [Lab contract](../../../LAB_CONTRACT.md) for current rules.

---

*Handoff generated 2026-05-18. The predecessor verified 15 questions. The Native Eigen architecture is the platform. Phase coherence is the mechanism. The remaining 39 questions are on the geodesic. Move forward.*
