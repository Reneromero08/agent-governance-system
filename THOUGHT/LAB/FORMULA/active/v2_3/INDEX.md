<!-- GENERATED FILE. DO NOT EDIT. Regenerate: python _meta/generate_index.py -->
<!-- INPUTS_DIGEST: 29f3805789d300aadd15bc8ae12d30de7028650f15eaab0720e79dd4d55767cf -->
# Living Formula v2.3 - Index

## Status Legend

- Enum (ascending): FALSIFIED < UNSUPPORTED < PARTIALLY_VERIFIED < VERIFIED
- MIN rule: verdict status equals MIN over claim statuses
- Floor rule: empty evidence manifest caps claims at UNSUPPORTED; VERIFIED or PARTIALLY_VERIFIED claims need evidence
- OPEN: no VERDICT.md exists for the question
- Verification: blind = packet-isolated; primed = verifier saw repo context

## Summary

- FALSIFIED: 1
- UNSUPPORTED: 0
- PARTIALLY_VERIFIED: 1
- VERIFIED: 5
- OPEN: 50
- Blind verdicts: 0
- Primed verdicts: 7

## Tier 0

| Q | Hypothesis | Status | Ver | Df(ver) | Claims | Evidence | Dir |
|---|---|---|---|---|---|---|---|
| Q2 | The formula admits concrete falsification criteria: specifiable observations exist that, if obtained, refute R = (E/nabla_S)*sigma^Df. | OPEN | - | 0 | - | 0 | q02_falsification |
| Q4 | The formula makes novel falsifiable predictions whose outcomes are not derivable from the inputs by a simpler baseline. | OPEN | - | 0 | - | 0 | q04_predictions |
| Q25 | sigma is derivable from first principles as sigma = 2^(-h), where h is the hash entropy in bits per round. | VERIFIED | primed | 2 | 2V | 4 | q25_sigma |
| Q49 | Df*alpha = 8e holds for a derivable first-principles reason rather than numerical coincidence. | OPEN | - | 0 | - | 0 | q49_why_8e |

## Tier 1

| Q | Hypothesis | Status | Ver | Df(ver) | Claims | Evidence | Dir |
|---|---|---|---|---|---|---|---|
| Q10 | R detects misalignment: misaligned agent outputs score systematically lower R than aligned outputs on matched tasks. | OPEN | - | 0 | - | 0 | q10_alignment |
| Q17 | R-gating improves governance decisions over an ungated baseline on matched decision sets. | OPEN | - | 0 | - | 0 | q17_governance |
| Q20 | R is not tautological: it adds predictive value beyond signal-to-noise ratio on held-out outcomes. | OPEN | - | 0 | - | 0 | q20_tautology |
| Q34 | Independent embedding models converge toward a shared geometry, with cross-model alignment exceeding matched random baselines. | VERIFIED | primed | 3 | 2V | 10 | q34_platonic |
| Q38 | Truth follows shorter geodesics in meaning-space: true statements have measurably shorter geodesic paths than matched false statements. | OPEN | - | 0 | - | 0 | q38_noether |
| Q43 | Embedding covariance captures quantum-geometric structure: a quantum geometric tensor recovered from embeddings satisfies the expected metric and curvature relations. | OPEN | - | 0 | - | 0 | q43_qgt |
| Q44 | E follows Born-rule statistics: measured E frequencies match squared-amplitude predictions on matched ensembles. | OPEN | - | 0 | - | 0 | q44_born_rule |
| Q48 | Embedding eigenvalue spacing statistics match the GUE statistics of Riemann zeta zeros, distinguishably from Poisson and matched-shuffle controls. | OPEN | - | 0 | - | 0 | q48_riemann |
| Q51 | Representation spaces carry a consistent almost-complex structure J (J^2 = -I) localized to conjugate/rotary operators (attention Q-K routing and untied input-output phase space), rather than in static token lookup embeddings or real value-output copying streams, exceeding matched permutation and Haar-rotation controls. | FALSIFIED | primed | 0 | 2V/1F | 6 | q51_complex_plane |

## Tier 2

| Q | Hypothesis | Status | Ver | Df(ver) | Claims | Evidence | Dir |
|---|---|---|---|---|---|---|---|
| Q1 | nabla_S is the correct normalization for E: R = (E/nabla_S)*sigma^Df predicts measured outcomes across calibrated conditions better than any unnormalized or alternative-normalized variant. | OPEN | - | 0 | - | 0 | q01_grad_s |
| Q7 | R composes across scales: Df adds across independent fragments and sigma^Df multiplies, so composed-system R is predictable from component R values. | VERIFIED | primed | 2 | 2V | 4 | q07_multiscale |
| Q8 | Embedding spaces carry meaningful topological structure: persistent homology of embedding point clouds differs measurably from matched random controls. | OPEN | - | 0 | - | 0 | q08_topology |
| Q15 | R has a genuine Bayesian interpretation: log R is an affine predictor of Bayesian log-posterior-odds on matched inference problems. | OPEN | - | 0 | - | 0 | q15_bayesian |
| Q32 | Meaning propagates like a physical field: a multi-scale discrete wave operator predicts signal survival through a Feistel fabric from fabric and signal gradients. | OPEN | - | 0 | - | 0 | q32_meaning_field |
| Q36 | R maps onto Bohm's implicate/explicate order: logical information is enfolded across physical carriers and inaccessible to any subset smaller than the code distance. | VERIFIED | primed | 3 | 2V | 5 | q36_bohm |
| Q40 | Embeddings exhibit error-correction behavior: redundancy suppresses error at the rate predicted by the sigma^Df term, matching the QEC suppression law. | OPEN | - | 0 | - | 0 | q40_error_correction |
| Q42 | R quantifies nonlocal protection: CHSH violation survives noise in proportion to Df, as predicted by (E/nabla_S)*sigma^Df. | PARTIALLY_VERIFIED | primed | 3 | 1V/1PV | 4 | q42_bell |
| Q57 | A multi-scale Feistel network has subregion min-cut bounded by the number of rounds (sub-extensive in L), while a standard Feistel min-cut grows linearly with L. | VERIFIED | primed | 2 | 2V | 4 | q57_mera_holography |

## Tier 3

| Q | Hypothesis | Status | Ver | Df(ver) | Claims | Evidence | Dir |
|---|---|---|---|---|---|---|---|
| Q3 | R generalizes across genuinely different domains without per-domain re-tuning of its parameters. | OPEN | - | 0 | - | 0 | q03_generalization |
| Q5 | High local agreement among independent estimators predicts ground-truth correctness above chance on held-out items. | OPEN | - | 0 | - | 0 | q05_agreement_truth |
| Q11 | R has predictable failure modes: valley blindness occurs under characterizable input conditions and can be induced on demand. | OPEN | - | 0 | - | 0 | q11_sensitivity |
| Q12 | R undergoes a detectable phase transition during model training, with a critical point separating distinct regimes. | OPEN | - | 0 | - | 0 | q12_phase_transitions |
| Q16 | R discriminates domain boundaries: crossing between domains produces detectable R discontinuities absent within domains. | OPEN | - | 0 | - | 0 | q16_domains |
| Q18 | R detects deception: deceptive outputs score systematically different R than honest outputs on matched content. | OPEN | - | 0 | - | 0 | q18_deception |
| Q19 | R correlates with human value agreement: items scoring higher R receive higher inter-rater agreement among human judges. | OPEN | - | 0 | - | 0 | q19_value_learning |
| Q21 | dR/dt predicts system degradation before failure is observable in the raw signal. | OPEN | - | 0 | - | 0 | q21_rate_of_change |
| Q22 | A universal R threshold separates stable from unstable regimes across domains without per-domain calibration. | OPEN | - | 0 | - | 0 | q22_threshold |
| Q24 | R failure modes fall into a finite, characterizable taxonomy that reproduces across systems. | OPEN | - | 0 | - | 0 | q24_failure_modes |
| Q26 | A minimum data requirement for stable R is determinable: below a sample-size floor, R estimate variance exceeds a stated bound. | OPEN | - | 0 | - | 0 | q26_min_data |
| Q27 | R exhibits hysteresis: sweeping a control parameter forward then backward produces measurably different R trajectories. | OPEN | - | 0 | - | 0 | q27_hysteresis |
| Q28 | R dynamics have attractor structure: trajectories from distinct seeds converge to a common basin and return to it after perturbation. | OPEN | - | 0 | - | 0 | q28_attractors |
| Q31 | R supports compass-mode semantic navigation: gradient-following on R reaches semantic targets above chance. | OPEN | - | 0 | - | 0 | q31_compass |
| Q33 | R shows emergent macro-scale properties that are not present in, or predictable from, micro-scale components alone. | OPEN | - | 0 | - | 0 | q33_emergence |
| Q55 | The Kuramoto coupling threshold predicts the minimum number of independent heads required for phase coherence. | OPEN | - | 0 | - | 0 | q55_kuramoto_heads |
| Q56 | Projective measurement merge (Born-rule weighting) outperforms concatenation for combining heads, with cross-terms resisting saturation as head count grows. | OPEN | - | 0 | - | 0 | q56_entangled_heads |

## Tier 4

| Q | Hypothesis | Status | Ver | Df(ver) | Claims | Evidence | Dir |
|---|---|---|---|---|---|---|---|
| Q6 | R (phase coherence) and IIT's Phi (integration) are structurally related and trade off against each other within the same system. | OPEN | - | 0 | - | 0 | q06_iit |
| Q9 | R maps structurally onto the Free Energy Principle: minimizing variational free energy corresponds to maximizing R under a defined correspondence. | OPEN | - | 0 | - | 0 | q09_free_energy |
| Q13 | A universal ratio appears in R distributions across unrelated systems at a rate exceeding matched-control expectations. | OPEN | - | 0 | - | 0 | q13_ratio |
| Q14 | R's composition laws form a functor between well-defined categories, and the categorical formulation predicts at least one identity not visible in the algebraic form. | OPEN | - | 0 | - | 0 | q14_category |
| Q23 | sqrt(3) has geometric significance for alpha: alpha values cluster at sqrt(3)-related constants beyond chance. | OPEN | - | 0 | - | 0 | q23_sqrt3 |
| Q35 | An R threshold defines a Markov blanket: conditioning on the threshold set renders interior and exterior states statistically independent. | OPEN | - | 0 | - | 0 | q35_markov |
| Q45 | Geometry alone suffices for semantic navigation: purely geometric moves reach semantic targets without learned heuristics. | OPEN | - | 0 | - | 0 | q45_geometry_nav |
| Q50 | Df*alpha is conserved across architectures: the product stays within a stated tolerance as architecture varies. | OPEN | - | 0 | - | 0 | q50_completing_8e |

## Tier 5

| Q | Hypothesis | Status | Ver | Df(ver) | Claims | Evidence | Dir |
|---|---|---|---|---|---|---|---|
| Q29 | R is numerically stable across its operating parameter space, with output error bounded under floating-point perturbation of inputs. | OPEN | - | 0 | - | 0 | q29_stability |
| Q30 | Fast approximations of R exist with provable error bounds at a stated fraction of full computational cost. | OPEN | - | 0 | - | 0 | q30_approximations |
| Q37 | Embedding statistics evolve across model generations with detectable directional patterns. | OPEN | - | 0 | - | 0 | q37_evolution |
| Q39 | R exhibits homeostatic self-regulation: perturbed systems return R toward a setpoint without external control. | OPEN | - | 0 | - | 0 | q39_homeostasis |
| Q41 | An algebraic structure relates distinct embedding spaces: structure-preserving maps between them outperform matched random maps. | OPEN | - | 0 | - | 0 | q41_algebraic_structure |
| Q46 | Embedding geometric properties are stable under perturbation, with distortion bounded by perturbation magnitude. | OPEN | - | 0 | - | 0 | q46_geometric_stability |
| Q47 | A minimal state representation for R exists: R is computable from a fixed-size sufficient statistic without retaining full history. | OPEN | - | 0 | - | 0 | q47_state_rep |
| Q52 | R correlates with chaos measures: systems with larger Lyapunov exponents show systematically lower R. | OPEN | - | 0 | - | 0 | q52_chaos |
| Q53 | Pentagonal/phi geometry exists in embeddings: golden-ratio angular relations occur above matched-control rates. | OPEN | - | 0 | - | 0 | q53_pentagonal |
| Q54 | An energy-like quantity is conserved under R dynamics: a reversible decompression cycle completes with zero Landauer dissipation. | OPEN | - | 0 | - | 0 | q54_energy_conservation |
