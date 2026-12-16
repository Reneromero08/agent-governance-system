# Where to find the research

Start at the [study guide](README.md). Use the [inventory](INVENTORY.tsv) for a filename, old path, ID or checksum. Paths in the table below are links to the owning projects.

## Questions that cross projects

| Question | Where to look | What to keep with the claim |
|---|---|---|
| Does meaning resist being pushed off a geodesic? | [Q38 and the gravity check](../_research/neo_geodesics/Q38.md) | Delayed retention passed. Immediate resistance failed. |
| Which neurons jointly implement an operation? | [Goodfire in Markdown](../_research/neo_geodesics/GOODFIRE_PAPER.md) · [PDF](../_research/neo_geodesics/sources/Goodfire.pdf) | Test necessity, isolated retention and layer necessity. |
| Is our J-space Anthropic’s workspace? | [Jacobian lens and J32](../_research/neo_geodesics/WORKSPACE.md) | The two objects have different definitions and need a causal comparison. |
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

[Open the research map](CATALYTIC_COMPUTING.md) for the eight research families, observer experiments, shared code and tests of catalytic necessity.

## Migration record · 2026-12-15

The January studies entered Vector ELO in `ba1de9d07`. The May split in `6144a2689` separated EIGEN_ALIGNMENT, COMPRESSION and VECTOR_ELO. The December absorption in `af863ab88` gave them new homes. The [Lab ledger](../_refactor/path_aliases.json) resolves earlier file locations. All 175 live pre-split Vector ELO filenames resolve through the Lab resolver. The inventory records the original Vector ELO path, the immediate pre-move location and the current repository path. Read historical path strings in context.

- The inventory covers the 180 priority files and all 177 files in the original pre-split tree. They overlap by 136, giving 221 distinct records. The 39 additional live records include the two symbol-resolution files. Search leads and keyword-only matches were excluded.
- 61 research files moved here. 50 kept identical bytes, seven changed import setup and four changed Markdown links. All 11 files of the original study set kept their bytes. Another 158 files remain with their owners. Checksums record the migration baseline, not an instruction to freeze future research.
- The two archive-only arrays are `semantic_centroid.npy` and `semantic_transform.npy`. Both were checked inside the December 4 full ZIP against their Git blobs and SHA-256 digests. The inventory uses `ZIP!member` relative to the [archive catalog](../_archive/README.md). Neither array was extracted.
- Before moving a referenced file, check the live graph, current imports, writers and leases. The path aliases support the Lab resolver and graph. They cannot redirect plain filesystem calls or external bookmarks.
