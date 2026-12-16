# FORMULA_MAP

## 1. Overview

FORMULA is a falsification lab for the single relational formula R = (E / nabla_S) * sigma^Df. It is not a proof engine, a metaphysics system, or a claim that one universal measurement of E, nabla_S, sigma, and Df works in every domain. It is a protocol for locking a domain mapping before a run, executing a real test, comparing against a null, recording a verdict, and preserving the evidence chain. The functional form may be invariant while the observable mapping is domain-dependent. Version numbers are labels, not chronology, and no document is authority because it is old, large, or confident.

## 2. Authority Ladder

1. [Current question status](active/v2_3/INDEX.md) and [Lab rules](active/v2_3/README.md) govern v2_3 work. Open the relevant question's verdict for evidence.
2. For a new test, use the [runbook](active/v2_3/_meta/RUNBOOK.md), [verdict schema](active/v2_3/_meta/VERDICT_SCHEMA.md), [variables](active/v2_3/VARIABLES.md) and [predictions](active/v2_3/PREDICTIONS.md).
3. Use this map for lineage. The older [Formula text](../../../LAW/CANON/archive/FORMULA.md) is archived. The [v2_2 reconciliation](active/v2_3/V2_2_RECONCILIATION.md) explains earlier verdicts.

v4 is the empirical baseline corpus, not authority. Its own [INDEX.md](baselines/v4/INDEX.md) says no v4 claim is confirmed until a locked mapping, executable test, external or independent data, baseline, and verdict exist. The v4 QEC paper reports alpha 0.82 with R2 0.94 at d=9, but that fit included d=13 in training. [HARDENING_RESULTS.md](baselines/v4/FORMALIZATION/HARDENING_RESULTS.md) gives the honest sequential holdout: alpha stabilizes at about 0.66, and hbar_sem != hbar. Cite HARDENING_RESULTS for the number and v2_3 for the claim status. [RESOLUTION_HBAR_SEM.md](baselines/v4/FORMALIZATION/RESOLUTION_HBAR_SEM.md) remains TRENDING.

v3 is a March incubator, not a successor. v2_2 is the last pre-restart verdict ledger; cite it as evidence with its reconciliation caveats, never as authority.

## 3. Chronological Lineage

The version labels are not chronological. Sorting by first evidence:

| Order | Folder | Evidence date | Files / MB | What it is | Authority |
|---:|---|---|---:|---|---|
| 0 | [v0](archive/v0/) | 2026-01-08 | 63 / 0.67 | Origin: first falsification suite, R-formula tests, semiotic mechanics, validation reports 1 and 2, icosahedral archetypes. | archive |
| 1 | [v1](baselines/v1/) | 2026-01-28 to 2026-02-05 | 1447 / 20.32 | First unified 54-question lab: INDEX.md v8.1.0, GLOSSARY.md, SPECIFICATION.md, SEMIOTIC_AXIOMS.md, six-phase adversarial verification. | Historical ledger; verification/ is a gold audit, not current protocol. |
| 2 | [v2](baselines/v2/) | 2026-02-05 to 2026-02-07 | 147 / 3.05 | Methodology reset: 54 Qs OPEN, one shared formula, per-Q README/audits/VERDICTs, Cluster A synthesis. | Historical methodology baseline. |
| 3 | [v3](archive/v3/) | 2026-03-09 | 18 / 0.08 | N1..N7 incubator; only N1 executed plus an exploratory follow-up. Not a version of the 57-Q lab. | archive / incubator. |
| 4 | [v4](baselines/v4/) | 2026-05-13 to 2026-05-20 | 434 / 12.14 | Light Cone re-index: domain mappings, QEC precision sweep, formalization, phase3/4/5, biological validation, chronoflux, truth attractor. | Empirical baseline corpus, not authority. |
| 5 | [v2_2](baselines/v2_2/) | 2026-05-17 to 2026-05-22 | 185 / 1.25 | 57-Q re-prioritization with per-Q VERDICTs, discovery report, agent handoff, and v2_2 reconciliation. | Historical verdict ledger; cite with v2_3 caveats. |
| 6 | [v2_3](active/v2_3/) | 2026-06-12 | 168 / 0.23 | Fresh evidentiary restart: README.md, RUNBOOK.md, VERDICT_SCHEMA.md, VARIABLES.md, PREDICTIONS.md, generated index. See [live status](active/v2_3/INDEX.md). | CURRENT AUTHORITY / front door. |

The separate [machine learning program](baselines/ml_program/) is a baseline.

## 4. Question Crosswalk

[Q38 semantic inertia and geodesic deviation](../_research/neo_geodesics/Q38.md)
traces the original Noether proposal through the Qwen intervention and
the v4 screening sensitivity check. The current Q38 truth comparison
remains a separate open question.

Use [Q_CROSSWALK.json](Q_CROSSWALK.json) for changes in meaning across versions. Its status fields are a historical snapshot. Check the [generated index](active/v2_3/INDEX.md) for today's status or run `ags-graph find Q34` to locate the current row and prior evidence for a question.

Key drifts that must not be smoothed over:

- Q47 changed from Bloch-sphere holography in v1 to a minimal fixed-size state representation in v2_3.
- Q49 changed from a confirmed 8e derivation in v1 to a pre-registered NEGATIVE CONTROL in v2_3 (P-002). If Q49 verifies, the instrument is broken.
- Q44 changed from a claim that R computes the Born rule to a claim that E frequencies follow Born statistics. The full-R claim failed at r=0.156; r=0.999 was an E-versus-E^2 tautology.
- Q54 changed from energy-to-matter speculation to a reversible catalytic cycle with tape SHA-256 restoration and zero Landauer dissipation.
- Q51 changed from a complex plane to an intrinsic almost-complex operator J beyond random-rotation controls.
- Q16 keeps the v2_3 OPEN status while the v1 real-data SNLI/ANLI work is archived as a methodology exemplar, not as a verified formula claim.
- Q42 is v2_2 VERIFIED but the reconciliation records no verdict file at all; v2_3 OPEN is authoritative.
- Q55, Q56, and Q57 have no v1 directory; they were added in v2_2.

## 5. Contradiction Ledger Summary

| # | Claim | Conflict | Reconciliation | Authority |
|---:|---|---|---|---|
| 1 | Df * alpha = 8e | v1 CONFIRMED at 0.15 percent and ANSWERED; v2_2 FALSIFIED, product is N-dependent and 8e is f(75); v2_3 OPEN and Q49 is the negative control. | v1 measured one vocabulary N=75; v2_2 varied N and found Df*alpha = 0.26N + C. The constant is a sample-size artifact. | v2_3. Fixed-N architecture invariance may survive; the universal 8e does not. |
| 2 | Complex plane / Q51 | v1 ANSWERED/CONFIRMED; v1 verification REFUTED (0/19 random bases, PCA artifact); v2_2 CONFIRMED at a boundary; v2_3 OPEN; kimi HYPOTHESIS_NOT_ESTABLISHED. | Phase arithmetic in the PCA 2D plane is real but projected, not intrinsic complex structure. | v2_3, with v1 verification and kimi as negative evidence. |
| 3 | Born rule / Q44 | v1 ANSWERED with r=0.977; v2_2 CONFIRMED; v1 verification INVALID, full R r=0.156, r=0.999 is E versus E^2. | E alone is a monotone transform of Born probability on positive overlaps; R does not compute Born probability. | v2_3, Q44 OPEN. |
| 4 | Q54 energy to matter | v1 EXPLORATORY; v2_2 VERIFIED Hawking Decompressor with zero Landauer; v1 HONEST_FINAL_STATUS calls 8e NUMEROLOGY, sigma POST-HOC, E=mc^2 PARTIAL. | Two different claims. The reversible tape result is real; mass unification is not. Rename the v2_2 claim. | Exact claim split, not one authority. |
| 5 | Sigma / Q25 | v1 PARTIAL with e^-4/pi post hoc; v2_2 VERIFIED sigma = 2^-h; v1 verification found sigma varies 15x and R2_cv=0 on real data. | Feistel hash-entropy sigma and embedding noise-floor sigma are different quantities sharing a symbol. | v2_3 for the Feistel claim; verification for the embedding claim. |
| 6 | Q16 the only survivor | v1 verification: the only fully valid experiment, real SNLI/ANLI, honest negative on ANLI; v2_3 OPEN. | v2_3 correctly does not import v1 authority. Q16 is a methodology exemplar, not a verified formula claim. | v2_3 status; v1 Q16 as methodology gold. |
| 7 | Df values | Activation 1.7; BERT about 22; 8e/0.5 about 43.5; protein about 45; HistWords about 58. | Five estimators on five objects. Name the estimator and the object for every use. | Definition-level reconciliation; no single number. |
| 8 | v2_3 Prime Rule vs v2_2 material | README says nothing from v2_2 ever; VARIABLES and V2_2_RECONCILIATION quote v2_2. | The rule forbids code and evidence reuse, not historical documentation. v2_2 may be cited as history; it may not be imported, copied, or used as evidence. | v2_3 README, clarified. |
| 9 | v4 alpha | PAPER reports 0.82 with R2 0.94 at d=9; HARDENING_RESULTS reports 0.66 on sequential holdout and hbar_sem != hbar. | The paper fit included d=13 in training; the honest holdout is about 0.66. hbar_sem = hbar is not established. | HARDENING_RESULTS for the number; v2_3 for the claim status. |
| 10 | All 4 Q54 tests pass | v1 _archive old_tests INVESTIGATION_SUMMARY says all pass; HONEST_FINAL_STATUS calls for retraction. | The passes relied on post-hoc equation changes and circular proxies. | HONEST_FINAL_STATUS. |

## 6. Df and Sigma Crosswalk

| Symbol | Estimator | Object | Typical value | Do not conflate |
|---|---|---|---|---|
| Df_activation | Participation ratio (sum ev)^2 / sum(ev^2) | Transformer residual-stream activations | 1.7 | Not an embedding or corpus dimension. |
| Df_BERT | Participation ratio (sum ev)^2 / sum(ev^2), DF-EMB-01 | BERT embedding covariance | 22 | Model- and layer-specific. |
| Df_8e_over_0.5 | Conservation-derived target 8e / 0.5 | Hypothetical universal target | 43.5 | Derived from a falsified constant; not independent evidence. |
| Df_protein | Spectral dimension of contact/coordinate spectra | Protein structure ensembles | 45 | Domain-specific; not a universal dimensionality. |
| Df_HistWords | Spectral dimension of embedding spectra | HistWords diachronic embeddings | 58 | Corpus- and time-dependent. |
| sigma_Feistel | sigma = 2^(-h), h = popcount(mask), SIGMA-FEISTEL-01 | Feistel/XOR single-round byte survival | Varies with h; h=3 gives 0.125 | Not the embedding noise floor. |
| sigma_embedding_noise_floor | Inverse participation ratio of normalized Gram eigenvalues, SIGMA-EMB-01 | Embedding covariance noise floor | Domain-dependent, varies about 15x | Not the Feistel 2^(-h) value. |

The registry in [VARIABLES.md](active/v2_3/VARIABLES.md) is append-only. A verdict must cite the registry ID for every reported R, E, nabla_S, sigma, or Df. In q57 and q06 code, the local symbol R means the number of Feistel rounds, not resonance; that round count maps to DF-FEISTEL-01.

## 7. Data and Shared Code

- The [data inventory](data/INDEX.md) records relocated results, sweeps, logs and datasets. A verdict may cite a data file only if its index row exists. Check the original path and SHA-256.
- Keep v1 verification, all of v2_3, v4 formalization and semiotic Light Cone work, authored Markdown, verdicts, protocols and metadata in place.
- [Shared primitives](../_lib/) include [formula](../_lib/formula.py), [statistics](../_lib/stats.py), [spectral analysis](../_lib/spectral.py) and [receipts](../_lib/receipt.py). [Symbol compression](_lib/spc/) lives in FORMULA.
- The **Prime Rule** requires each v2_3 verifier to implement its own calculations. Never import shared primitives into a verdict verifier. E and Df definitions vary by domain.
- Use the [v2_3 verdict schema](active/v2_3/_meta/VERDICT_SCHEMA.md) inside v2_3. [CAT_CAS](../CAT_CAS/_schemas/VERDICT_SCHEMA.md) maintains the shared status vocabulary.

## 8. Do-Not-Cite List

Do not cite any of the following as established:

- 8e as a universal constant.
- alpha = 0.5 as a Riemann identity.
- R as the Born rule.
- sigma = e^-4/pi as derived.
- Df approximately 43.5 as a universal dimensionality.
- Q54 as mass unification.

These are historical artifacts or arithmetic consequences of assumptions that failed. They may appear in a contradiction ledger, never as a premise.

## 9. Pinned External References

- Check the [Lab contract](../LAB_CONTRACT.md) and [CAT_CAS controls](../CAT_CAS/control/) for evidence handling and verdict vocabulary.
- Check the [Eigen Buddy report](../EIGEN_HOLO/eigen_buddy/FINAL_REPORT.md) for the limits of the alignment results.
- The [Holo history](../EIGEN_HOLO/holo/HOLO_HISTORY.md) documents the format and restoration law. Compute advantage remains unverified.

## 10. Current campaigns

Use the [generated question index](active/v2_3/INDEX.md) to find open work and verification modes. Start with the verdict for [Q7](active/v2_3/q07_multiscale/VERDICT.md), [Q25](active/v2_3/q25_sigma/VERDICT.md) or [Q57](active/v2_3/q57_mera_holography/VERDICT.md) when revisiting those results.

Each new campaign requires a v2_3 question directory, a locked mapping, a preregistered threshold and an independently implemented verifier.
