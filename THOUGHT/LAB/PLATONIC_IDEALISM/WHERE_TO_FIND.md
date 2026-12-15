# Where to find the research

Start at the [study guide](README.md). Use the [inventory](INVENTORY.tsv) for a filename, old path, ID or checksum. Paths in the table below are links to the owning projects.

## Questions that cross projects

| Question | Where to look | What to keep with the claim |
|---|---|---|
| What prompted the search for a shared semantic space? | [Platonic Compression Thesis](../FORMULA/baselines/compression_phase5/research/symbols/PLATONIC_COMPRESSION_THESIS.md) · [Registry discovery](../FORMULA/baselines/compression_phase5/research/vector-substrate/01-08-2026_SEMANTIC_ALIGNMENT_PROTOCOL_DISCOVERY.md) | The thesis states a philosophical position. The studies test narrower predictions. |
| Where is the original ESAP plan? | [Historical execution prompt](../FORMULA/baselines/compression_phase5/research/vector-substrate/OPUS_EIGEN_SPECTRUM_ALIGNMENT_PROTOCOL_PACK.md) · [Protocol draft](../EIGEN_HOLO/eigen_buddy/docs/PROTOCOL_SPEC.md) · [Phase 5 roadmap](../EIGEN_HOLO/eigen_buddy/docs/PHASE_5_ROADMAP_E.X.md) | The prompt is historical evidence. The graph checks the hashes of the proposal and the draft in [the XERJ ledger](../_refactor/xerj_links.tsv). |
| How do I run or modify alignment? | [ESAP guide](../EIGEN_HOLO/eigen_buddy/docs/ALIGNMENT_README.md) · [CLI](../EIGEN_HOLO/eigen_buddy/alignment/cli/) · [Schemas and code](../EIGEN_HOLO/eigen_buddy/_lib/alignment/) · [Tests](../EIGEN_HOLO/eigen_buddy/alignment/tests/) · [Benchmarks](../EIGEN_HOLO/eigen_buddy/alignment/benchmarks/) | The legacy [import shim](../EIGEN_HOLO/eigen_buddy/lib/__init__.py) still belongs to Eigen Buddy. The [spectrum bridge](../_lib/bridges/bridge1_spectrum_vs_8e.py) loads MDS and Procrustes by path. |
| Where are the shared primitives? | [Procrustes](../../../CAPABILITY/PRIMITIVES/procrustes.py) · [MDS](../../../CAPABILITY/PRIMITIVES/mds.py) · [AlignmentKey](../../../CAPABILITY/PRIMITIVES/alignment_key.py) · [Canonical anchors](../../../CAPABILITY/PRIMITIVES/canonical_anchors.py) · [Vector packets](../../../CAPABILITY/PRIMITIVES/vector_packet.py) | Main and [Lab MDS](../EIGEN_HOLO/eigen_buddy/_lib/alignment/mds.py) differ in input normalization. Compare preprocessing before reusing a measurement. |
| Which vocabulary must stay stable? | [Ordered generator](../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py) · [Reader contract](../_lib/tests/test_formula_anchors.py) | FORMULA Q08, Q32, Q45 and Q48 use the ordered 777 words. The generator and package marker stay in Eigen Buddy. |
| What became of Vector ELO? | [January scoring history](../EIGEN_HOLO/eigen_buddy/docs/vector_elo/README.md) · [ELO engine](../../../CAPABILITY/PRIMITIVES/elo_engine.py) · [Phase 5 research](../FORMULA/baselines/compression_phase5/research/INDEX.md) | Scoring, symbol compression and geometric comparison now have separate owners. |
| Which convergence claims survived? | [Q34 original](../FORMULA/baselines/v1/questions/high_q34_1510/q34_platonic_convergence.md) · [Phase 4 audit](../FORMULA/baselines/v1/verification/phase_4/verdict_4_Q34.md) · [Later verdict](../FORMULA/baselines/v2_2/q34_platonic/VERDICT.md) · [QGT tests and results](../_lib/qgt_lib/python/) | The [stored winner discrepancy](../_refactor/handoffs/GRAPH-20261214035204.md) and [rotation control](../_refactor/alignment_control.py) matter when comparing scores. |
| Where do the other geometry programs meet? | [Q43](../FORMULA/baselines/v1/questions/high_q43_1530/q43_quantum_geometric_tensor.md) · [Q51](../FORMULA/baselines/v1/questions/critical_q51_1940/q51_complex_plane.md) · [HOLO](../EIGEN_HOLO/holo/README.md) · [MERA](../CAT_CAS/4_holographic/33_mera_compression/) | Weight spectra, embedding distances and phase information are separate measurements. See the [shared dimension check](../_refactor/handoffs/GRAPH-20261214035205.md). |
| Which applications use the work? | [Eigen Buddy tokenizer](../EIGEN_HOLO/eigen_buddy/eigen_buddy_tokenizer.py) · [27B experiments](../CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/) · [Feral design](../AGENTS/feral_resident/reports/VECTOR_COMMUNICATION_INTEGRATION.md) · [FormalGen registry](../FORMALGEN/corpus/lab_mechanisms.py) | An import establishes code reuse. Check the actual run before inferring transfer or catalytic necessity. |

## Related implementations outside the migration inventory

| Follow this question | Read here | What it measures |
|---|---|---|
| How does HOLO fit two coordinate systems? | [Wormhole alignment key](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/24_wormhole_alignment_key.py) | The Procrustes residual measures how well the paired spaces fit. Check held-out retrieval separately. |
| Where else is a rotation fitted? | [FORMULA Q41 categorical equivalence](../FORMULA/baselines/v1/questions/high_q41_1500/tests/tier1/categorical_equivalence.py) | The test centers both inputs before fitting an orthogonal map. Check centering before comparing scores. |
| What does Compass call eigenalignment? | [Protocol](../CAT_CAS/active/birth_of_a_compass/PROTOCOL.md) · [Policy](../CAT_CAS/active/birth_of_a_compass/compass_policy.py) | The score projects a question axis onto the top eigenspace of a response statistic. It does not fit a cross-model rotation. |
| Where did the Vector ELO rank rules go? | [CAT Chat observer](../AGENTS/cat_chat/catalytic_chat/elo_observer.py) | The observer assigns rank-dependent outcomes for retrieval. This is a scoring rule, separate from embedding alignment. |

## Platonic Idealism and catalytic computing

**Which structure can two observers recover, and what must they borrow to recover it?** [Q34](../FORMULA/baselines/v1/questions/high_q34_1510/q34_platonic_convergence.md) asks about convergence. [Q31](../FORMULA/baselines/v1/questions/high_q31_1550/q31_compass_mode.md) asks whether a measurement helps choose the next action. A third question concerns the workspace. The [reversible world](../CAT_CAS/active/birth_of_a_distinction/world.py) checks that inverse operations restore the entire phase tape. These questions require different tests.

### From four signs to a recovered cube

| Study | What the observer learns | What the experiment supplies |
|---|---|---|
| [Geometry of Knowability](../CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md) | Two observers recovered the same six confidence profiles and four vertices. At a 75% confidence threshold, two plans tied on the formula inputs yet met the requirement on 25% and 83.33% of draws. | All 196,608 calibration trials disturbed and restored the simulated tape. The observers shared a hull algorithm. The confidence tetrahedron describes possible response profiles. |
| [Complementary Observers](../CAT_CAS/active/birth_of_a_compass/complementary_observers/README.md) | The observers combined measurements to predict a decisive probe. The [geometry calculation](../CAT_CAS/active/birth_of_a_compass/complementary_observers/tesseract.py) explains why opposite corners look identical. | Four binary signs give 16 corners of a tesseract. Six pair products distinguish only eight readings. This derives the geometry from a specified state space. |
| [Blind Geometry](../CAT_CAS/active/birth_of_a_compass/blind_geometry/README.md) | Both solvers recovered the cube in 32/32 paired runs and rejected all 32 matched alternatives. | The original sensor gave identical observations in both worlds. An extra reversible intervention distinguished a closed walk from one ending at the opposite corner. |
| [Divisor Tesseract](../CAT_CAS/active/birth_of_a_compass/divisor_tesseract/README.md) | The same solvers recovered four axes in all 64 scrambled presentations. | Toggling factors of 210 gives four binary choices from 2, 3, 5 and 7. Unsigned changes leave complementary divisors such as 6 and 35 ambiguous. A signed reading separates them. The construction changes while the solvers stay fixed. |

### What the code shares

| Family | Follow the implementation | Limit of the connection |
|---|---|---|
| Eigen Buddy | The [opt-in engine](../EIGEN_HOLO/eigen_buddy/core/engine_v2.py) imports the [reversible core](../EIGEN_HOLO/eigen_buddy/core/catalytic_core_v2.py). The [inverse test](../EIGEN_HOLO/eigen_buddy/alignment/tests/test_core_v2.py) checks recovery. | An invertible layer alone does not establish restoration of borrowed workspace across an entire inference run. |
| EigenAlignment / Procrustes | The [January study](experiments/eigen_alignment/eigen_alignment_proof.py) fits an orthogonal map after MDS and scores separate words. | This computation works without a catalytic tape. Use it as a comparison when testing a catalytic implementation. |
| HOLO / MERA | The [CAT_CAS MERA entry point](../CAT_CAS/4_holographic/33_mera_compression/24_wormhole_alignment_key.py) imports the [HOLO alignment implementation](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/24_wormhole_alignment_key.py). | These two paths lead to one implementation. Count them once when evaluating independent evidence. |
| FORMULA | The [reader test](../_lib/tests/test_formula_anchors.py) checks 27 readers across Q08, Q32, Q45 and Q48 against Eigen Buddy’s [ordered 777 anchors](../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py). | Shared words can produce agreement. Change the anchor set and hold out evaluation pairs before claiming independent convergence. |

### How to test a new connection

1. **Check transfer.** In the [Compass results](../CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/results.json), a fresh B taught by A recovered 65/96 exact profiles versus 9/96 with shuffled pairings. In reverse, the counts were 71 versus 8. Both sides shared a confidence vocabulary. Eigen Buddy’s [held-out control](../EIGEN_HOLO/eigen_buddy/alignment/benchmarks/validation/results/held_out_resistance.json) gives a parallel warning. Random and trained embeddings both fitted anchors at about 0.96 cosine. On 50 unseen words they scored −0.0045 and 0.5185.
2. **Check what the metric cannot see.** The [rotation control](../_refactor/handoffs/BOARD-20261214050510.md) kept neighborhood overlap at 1.0 while paired retrieval fell from 218/218 to 2/218 after shuffling. For an observer problem, look for two worlds with identical readings and different answers. The [wiring experiment](../CAT_CAS/active/birth_of_a_compass/wiring_invariance/README.md) also shows when an observer can answer correctly while the wiring remains ambiguous.
3. **Check the cost of catalysis.** Follow the [measurement panels](../CAT_CAS/active/birth_of_a_compass/discovery_law/panels.py) and [hypercube schedule](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/HYPERCUBE_CATALYTIC_LAW_REPORT.md). Compare the same task at equal budgets, record peak borrowed space and verify restoration. Whether recovering the geometry requires a catalytic substrate remains open.

Related Shizzle notes live under `AGI/AGS/CAT_CAS/Architecture/Eigen/` and `AGI/AGS/CAT_CAS/Core/Canon/The Geometry of Knowability.md`. Use the studies here for exact measurements.

## Migration record · 2026-12-15

The January studies entered Vector ELO in `ba1de9d07`. The May split in `6144a2689` separated EIGEN_ALIGNMENT, COMPRESSION and VECTOR_ELO. The December absorption in `af863ab88` gave them new homes. The [Lab ledger](../_refactor/path_aliases.json) resolves earlier file locations. All 175 live pre-split Vector ELO filenames resolve through the Lab resolver. The inventory records the original Vector ELO path, the immediate pre-move location and the current repository path. Read historical path strings in context.

- The inventory covers the 180 priority files and all 177 files in the original pre-split tree. They overlap by 136, giving 221 distinct records. The 39 additional live records include the two symbol-resolution files. Search leads and keyword-only matches were excluded.
- 61 research files moved here. 50 kept identical bytes, seven changed import setup and four changed Markdown links. All 11 files of the original study set kept their bytes. Another 158 files remain with their owners. Checksums record the migration baseline, not an instruction to freeze future research.
- The two archive-only arrays are `semantic_centroid.npy` and `semantic_transform.npy`. Both were checked inside the December 4 full ZIP against their Git blobs and SHA-256 digests. The inventory uses `ZIP!member` relative to the [archive catalog](../_archive/README.md). Neither array was extracted.
- Before moving a referenced file, check the live graph, current imports, writers and leases. The path aliases support the Lab resolver and graph. They cannot redirect plain filesystem calls or external bookmarks.
