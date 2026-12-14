# Eigen Buddy file catalog

[Start here](README.md) · [Family overview](../README.md)

Search for the filename or folder. Each row records the file’s role.
Run experiments explicitly. The [entry-point checks](../test_navigation.py)
scan Python literals for drive paths and flag common model and I/O calls at import.

## Project guides and training entry points

- [FILES.md](FILES.md) — File catalog
- [FINAL_REPORT.md](FINAL_REPORT.md) — Original Phase 1 results
- [HANDOFF.md](HANDOFF.md) — Task selection and CPU checks
- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) — Evidence timeline and unresolved limits
- [PRACTICAL_REPORT.md](PRACTICAL_REPORT.md) — Deployment proposals
- [PROJECT_CARD.json](PROJECT_CARD.json) — Graph routing and scope
- [README.md](README.md) — Start here
- [ROADMAP.md](ROADMAP.md) — Open experiments and falsifiers
- [config.json](config.json) — Training parameters
- [eigen_buddy_tokenizer.py](eigen_buddy_tokenizer.py) — Complex vectors to tokens
- [native_eigen.py](native_eigen.py) — Shared token model entry point
- [native_eigen_v0.py](native_eigen_v0.py) — Early 2D transformer

## History only · `_archive`

- [native_eigen_core_legacy.py](_archive/native_eigen_core_legacy.py) — Retired core

## Superseded handoffs and plans · `_archive/roadmaps_v1`

- [HANDOFF.md](_archive/roadmaps_v1/HANDOFF.md) — May 18 handoff
- [HANDOFF_V2.md](_archive/roadmaps_v1/HANDOFF_V2.md) — May 19 handoff
- [IMPLEMENTATION_ISSUES.md](_archive/roadmaps_v1/IMPLEMENTATION_ISSUES.md) — Original issue list
- [ROADMAP.md](_archive/roadmaps_v1/ROADMAP.md) — Initial plan
- [ROADMAP_2.md](_archive/roadmaps_v1/ROADMAP_2.md) — Second plan
- [ROADMAP_2_2.md](_archive/roadmaps_v1/ROADMAP_2_2.md) — Revision 2.2
- [ROADMAP_2_3.md](_archive/roadmaps_v1/ROADMAP_2_3.md) — Revision 2.3
- [ROADMAP_2_4.md](_archive/roadmaps_v1/ROADMAP_2_4.md) — Revision 2.4

## Vector ELO experiments · `_lib`

- [invariant_search.py](_lib/invariant_search.py) — Compare candidate geometry invariants

## Shared alignment and projection library · `_lib/alignment`

- [__init__.py](_lib/alignment/__init__.py) — Package exports
- [eigen_compress.py](_lib/alignment/eigen_compress.py) — Codec used by HOLO adapters
- [handshake.py](_lib/alignment/handshake.py) — ESAP negotiation
- [mds.py](_lib/alignment/mds.py) — Distance matrices and embedding
- [procrustes.py](_lib/alignment/procrustes.py) — Shared rotation exports
- [protocol.py](_lib/alignment/protocol.py) — Message types and hashes

## Embedding model interfaces · `_lib/alignment/adapters`

- [__init__.py](_lib/alignment/adapters/__init__.py) — Adapter exports
- [sentence_transformers.py](_lib/alignment/adapters/sentence_transformers.py) — Sentence Transformers binding

## ESAP wire formats · `_lib/alignment/schemas`

- [alignment_map.schema.json](_lib/alignment/schemas/alignment_map.schema.json) — Fitted rotation
- [anchor_set.schema.json](_lib/alignment/schemas/anchor_set.schema.json) — Ordered anchors
- [embedder_descriptor.schema.json](_lib/alignment/schemas/embedder_descriptor.schema.json) — Model metadata
- [esap_handshake.schema.json](_lib/alignment/schemas/esap_handshake.schema.json) — Negotiation
- [spectrum_signature.schema.json](_lib/alignment/schemas/spectrum_signature.schema.json) — Spectrum

## Recorded ESAP measurements · `alignment/benchmarks`

- [run_benchmark.py](alignment/benchmarks/run_benchmark.py) — Benchmark driver, use a fresh output directory

## Frontier benchmarks · `benchmarks/frontier_r1_r2_r5`

- [README.md](benchmarks/frontier_r1_r2_r5/README.md) — R1–R6 results, limitations and commands
- [catvm_differential_bridge.py](benchmarks/frontier_r1_r2_r5/catvm_differential_bridge.py) — CATVM differential restoration on varied initial tape states
- [catvm_diff_results.json](benchmarks/frontier_r1_r2_r5/catvm_diff_results.json) — Recorded output of `catvm_differential_bridge.py`
- [core_v2_engine_and_chirality.py](benchmarks/frontier_r1_r2_r5/core_v2_engine_and_chirality.py) — v2 engine parity and reflection controls
- [core_v2_engine_and_chirality_results.json](benchmarks/frontier_r1_r2_r5/core_v2_engine_and_chirality_results.json) — Recorded output of `core_v2_engine_and_chirality.py`
- [core_v2_multitask_and_r6_raw.py](benchmarks/frontier_r1_r2_r5/core_v2_multitask_and_r6_raw.py) — Multitask core comparison and unassisted R6 syntax
- [core_v2_multitask_results.json](benchmarks/frontier_r1_r2_r5/core_v2_multitask_results.json) — Recorded output of `core_v2_multitask_and_r6_raw.py`
- [r1_r2_closure.py](benchmarks/frontier_r1_r2_r5/r1_r2_closure.py) — R1 and R2 arithmetic with unseen operand and modulus checks
- [r1_r2_closure_results.json](benchmarks/frontier_r1_r2_r5/r1_r2_closure_results.json) — Recorded output of `r1_r2_closure.py`
- [r1_r5_arithmetic.py](benchmarks/frontier_r1_r2_r5/r1_r5_arithmetic.py) — Arithmetic without lookup and phase readout ablations
- [r1_r5_results.json](benchmarks/frontier_r1_r2_r5/r1_r5_results.json) — Recorded output of `r1_r5_arithmetic.py`
- [r2_unseen_moduli.py](benchmarks/frontier_r1_r2_r5/r2_unseen_moduli.py) — Generalization to unseen moduli
- [r2_results.json](benchmarks/frontier_r1_r2_r5/r2_results.json) — Recorded output of `r2_unseen_moduli.py`
- [r3_forward_credit.py](benchmarks/frontier_r1_r2_r5/r3_forward_credit.py) — Forward-only credit assignment on a 248K vocabulary
- [r3_results.json](benchmarks/frontier_r1_r2_r5/r3_results.json) — Recorded output of `r3_forward_credit.py`
- [r3_multitoken_and_r6_midbody.py](benchmarks/frontier_r1_r2_r5/r3_multitoken_and_r6_midbody.py) — Multi-token credit and mid-body scope checks
- [r3_multitoken_and_r6_midbody_results.json](benchmarks/frontier_r1_r2_r5/r3_multitoken_and_r6_midbody_results.json) — Recorded output of `r3_multitoken_and_r6_midbody.py`
- [r3_r6_stress.py](benchmarks/frontier_r1_r2_r5/r3_r6_stress.py) — Weight transport and larger syntax tasks
- [r3_r6_stress_results.json](benchmarks/frontier_r1_r2_r5/r3_r6_stress_results.json) — Recorded output of `r3_r6_stress.py`
- [r4_df_stability.py](benchmarks/frontier_r1_r2_r5/r4_df_stability.py) — Directional dimension across 100 cycles
- [r4_results.json](benchmarks/frontier_r1_r2_r5/r4_results.json) — Recorded output of `r4_df_stability.py`
- [r6_block_tag_and_r3_rollout.py](benchmarks/frontier_r1_r2_r5/r6_block_tag_and_r3_rollout.py) — Block headers and multi-step rollout
- [r6_block_tag_and_r3_rollout_results.json](benchmarks/frontier_r1_r2_r5/r6_block_tag_and_r3_rollout_results.json) — Recorded output of `r6_block_tag_and_r3_rollout.py`
- [r6_vsa_syntax.py](benchmarks/frontier_r1_r2_r5/r6_vsa_syntax.py) — Syntax generation with vector symbolic representations
- [r6_results.json](benchmarks/frontier_r1_r2_r5/r6_results.json) — Recorded output of `r6_vsa_syntax.py`

## Benchmark vocabulary · `alignment/benchmarks/anchor_sets`

- [anchors_16.txt](alignment/benchmarks/anchor_sets/anchors_16.txt) — 16 rows
- [anchors_32.txt](alignment/benchmarks/anchor_sets/anchors_32.txt) — 32 rows
- [anchors_64.txt](alignment/benchmarks/anchor_sets/anchors_64.txt) — 64 rows, including a repeated word
- [anchors_8.txt](alignment/benchmarks/anchor_sets/anchors_8.txt) — 8 rows

## Evaluation vocabulary · `alignment/benchmarks/held_out`

- [eval_set.txt](alignment/benchmarks/held_out/eval_set.txt) — 218 rows, three overlap the 64-row set

## January benchmark evidence · `alignment/benchmarks/results`

- [.gitkeep](alignment/benchmarks/results/.gitkeep) — Directory marker
- [metrics.json](alignment/benchmarks/results/metrics.json) — Per-pair measurements
- [report.md](alignment/benchmarks/results/report.md) — Summary with leakage caveat

## Alignment control experiments · `alignment/benchmarks/validation`

- [__init__.py](alignment/benchmarks/validation/__init__.py) — Package marker
- [alignment_resistance.py](alignment/benchmarks/validation/alignment_resistance.py) — Rotation resistance
- [geometry_analysis.py](alignment/benchmarks/validation/geometry_analysis.py) — Geometry comparison
- [held_out_resistance.py](alignment/benchmarks/validation/held_out_resistance.py) — Held-out rotation
- [null_hypothesis.py](alignment/benchmarks/validation/null_hypothesis.py) — Random embeddings
- [partial_training.py](alignment/benchmarks/validation/partial_training.py) — Training interpolation
- [real_model_resistance.py](alignment/benchmarks/validation/real_model_resistance.py) — Trained model resistance
- [untrained_transformer.py](alignment/benchmarks/validation/untrained_transformer.py) — Untrained model control

## Saved controls paired by script stem · `alignment/benchmarks/validation/results`

- [alignment_resistance.json](alignment/benchmarks/validation/results/alignment_resistance.json) — Rotation resistance
- [geometry_analysis.json](alignment/benchmarks/validation/results/geometry_analysis.json) — Geometry
- [held_out_resistance.json](alignment/benchmarks/validation/results/held_out_resistance.json) — Held-out rotation
- [null_hypothesis.json](alignment/benchmarks/validation/results/null_hypothesis.json) — Random baseline
- [partial_training.json](alignment/benchmarks/validation/results/partial_training.json) — Training interpolation
- [real_model_resistance.json](alignment/benchmarks/validation/results/real_model_resistance.json) — Trained models
- [untrained_transformer.json](alignment/benchmarks/validation/results/untrained_transformer.json) — Untrained model

## Alignment across cassettes · `alignment/cassette-integration`

- [README.md](alignment/cassette-integration/README.md) — Integration notes
- [esap_cassette.py](alignment/cassette-integration/esap_cassette.py) — Cassette adapter
- [esap_hub.py](alignment/cassette-integration/esap_hub.py) — Hub experiment
- [test_esap_cassette.py](alignment/cassette-integration/test_esap_cassette.py) — Integration checks

## Command interface · `alignment/cli`

- [__init__.py](alignment/cli/__init__.py) — Public command
- [main.py](alignment/cli/main.py) — Anchor, signature and map operations

## Projection example · `alignment/examples`

- [compress_llm.py](alignment/examples/compress_llm.py) — Language model compression demo

## Early cross-model experiments · `alignment/experiments`

- [eigen_alignment_proof.py](alignment/experiments/eigen_alignment_proof.py) — MDS and rotation demo
- [eigen_alignment_results.json](alignment/experiments/eigen_alignment_results.json) — Alignment measurements
- [semantic_anchor_results.json](alignment/experiments/semantic_anchor_results.json) — Anchor measurements
- [semantic_anchor_test.py](alignment/experiments/semantic_anchor_test.py) — Semantic anchor experiment

## Receipt destination · `alignment/receipts`

- [.gitkeep](alignment/receipts/.gitkeep) — Empty directory marker

## Offline alignment checks · `alignment/tests`

- [__init__.py](alignment/tests/__init__.py) — Package marker
- [test_cli.py](alignment/tests/test_cli.py) — CLI fitting and failure cases
- [test_core_v2.py](alignment/tests/test_core_v2.py) — Opt-in v2 regression and invariant checks
- [test_curriculum.py](alignment/tests/test_curriculum.py) — Curriculum aliases, gradients and retrieval defaults
- [test_phase_attention.py](alignment/tests/test_phase_attention.py) — Checkpoint shapes, causal masking, value rotation and gradients
- [test_distill_imports.py](alignment/tests/test_distill_imports.py) — Deferred distillation and local input checks
- [test_eigenbasis.py](alignment/tests/test_eigenbasis.py) — All seven phase initialization paths and missing-input handling
- [test_eigen_compress.py](alignment/tests/test_eigen_compress.py) — Codec round trips and costs
- [test_handshake.py](alignment/tests/test_handshake.py) — Handshake
- [test_mds.py](alignment/tests/test_mds.py) — Distance embedding
- [test_procrustes.py](alignment/tests/test_procrustes.py) — Rotation fitting
- [test_protocol.py](alignment/tests/test_protocol.py) — Protocol serialization

## Complex vector engine and variants · `core`

- [.gitignore](core/.gitignore) — Local exclusions
- [__init__.py](core/__init__.py) — Core exports
- [attention.py](core/attention.py) — Shared Hermitian scores, masks and head merging with core value rotation
- [attention_v2.py](core/attention_v2.py) — Opt-in attention with corrected real value initialization
- [catalytic.py](core/catalytic.py) — Feistel head layer
- [catalytic_core.py](core/catalytic_core.py) — Feistel core variant
- [catalytic_core_v2.py](core/catalytic_core_v2.py) — Opt-in catalytic core with revised query and key handling
- [catalytic_inference.py](core/catalytic_inference.py) — Phase mapping experiment
- [curvature.py](core/curvature.py) — Boundary modulation
- [engine.py](core/engine.py) — NativeEigenCore
- [engine_v2.py](core/engine_v2.py) — Opt-in NativeEigenCoreV2
- [forward_adapter_v2.py](core/forward_adapter_v2.py) — Multi-token forward credit adapter
- [gpu_distill.py](core/gpu_distill.py) — GPU distillation experiment
- [hybrid.py](core/hybrid.py) — Bidirectional hybrid
- [nvme_harness.py](core/nvme_harness.py) — NVMe stencil experiment
- [phase.py](core/phase.py) — Learned phase shifts, unit directions and circular order shared with HOLO
- [phase_projection.py](core/phase_projection.py) — Teacher curvature experiment
- [position.py](core/position.py) — Position encoding

## Native sweep interface · `core/rust_ffi`

- [.gitignore](core/rust_ffi/.gitignore) — Local build exclusions
- [Cargo.lock](core/rust_ffi/Cargo.lock) — Pinned dependencies
- [Cargo.toml](core/rust_ffi/Cargo.toml) — Build manifest
- [test_sweep.py](core/rust_ffi/test_sweep.py) — FFI sweep probe

## Native build configuration · `core/rust_ffi/.cargo`

- [config.toml](core/rust_ffi/.cargo/config.toml) — Cargo settings

## Rust implementation · `core/rust_ffi/src`

- [lib.rs](core/rust_ffi/src/lib.rs) — Sweep library

## Temporal adapter and coherence experiments · `cybernetic_truth`

- [_benchmark.py](cybernetic_truth/_benchmark.py) — Prompt benchmark
- [_cassette.py](cybernetic_truth/_cassette.py) — Validate factors against a local checkpoint before patching
- [_cavity_calibration.py](cybernetic_truth/_cavity_calibration.py) — Cavity calibration
- [_components.py](cybernetic_truth/_components.py) — Projection compression, shared phase adapters and torus oracles
- [_eigenbuddy_lmhead.py](cybernetic_truth/_eigenbuddy_lmhead.py) — Replacement output head
- [_eigenbuddy_scaleup.py](cybernetic_truth/_eigenbuddy_scaleup.py) — Training pair scaling
- [_full_adapters.py](cybernetic_truth/_full_adapters.py) — QKVO calibration
- [_gain_sweep.py](cybernetic_truth/_gain_sweep.py) — Gain sweep
- [_inference_full.py](cybernetic_truth/_inference_full.py) — Temperature-controlled inference
- [_iterative_convergence.py](cybernetic_truth/_iterative_convergence.py) — Second-pass calibration
- [_oracle_engine.py](cybernetic_truth/_oracle_engine.py) — Oracle engine
- [_oracle_metric.py](cybernetic_truth/_oracle_metric.py) — Coherence metric
- [_ppl_sweep.py](cybernetic_truth/_ppl_sweep.py) — Perplexity comparison
- [_scaled_calibration.py](cybernetic_truth/_scaled_calibration.py) — Larger prompt set
- [_temporal_adapter.py](cybernetic_truth/_temporal_adapter.py) — Temporal calibration
- [_temporal_real.py](cybernetic_truth/_temporal_real.py) — Token sequence probe
- [_train_oracle_adapter.py](cybernetic_truth/_train_oracle_adapter.py) — Oracle adapter training
- [test_0_5b_cybernetic.py](cybernetic_truth/test_0_5b_cybernetic.py) — 0.5B loop probe
- [test_cassette_loading.py](cybernetic_truth/test_cassette_loading.py) — Preservation of untouched weights, ties and rotary buffers

## Hadamard build · `cybernetic_truth/rust_hadamard`

- [Cargo.lock](cybernetic_truth/rust_hadamard/Cargo.lock) — Pinned dependencies
- [Cargo.toml](cybernetic_truth/rust_hadamard/Cargo.toml) — Build manifest

## Hadamard kernel · `cybernetic_truth/rust_hadamard/src`

- [lib.rs](cybernetic_truth/rust_hadamard/src/lib.rs) — Rust transform

## Training and evaluation prototypes · `distill`

- [CHANGELOG.md](distill/CHANGELOG.md) — Historical phase log
- [HANDOFF.md](distill/HANDOFF.md) — Evidence and training caveats
- [catalytic_lint.py](distill/catalytic_lint.py) — AST checks
- [eigenbasis.py](distill/eigenbasis.py) — Shared phase initialization for single and stacked attention layers
- [eigen_agent.py](distill/eigen_agent.py) — Rejection loop
- [eval_superradiant.py](distill/eval_superradiant.py) — Phase bounds
- [inference.py](distill/inference.py) — Coefficient tuning
- [paths.py](distill/paths.py) — External model, phase-pair and generated data locations
- [test_inject.py](distill/test_inject.py) — Basis injection probe
- [test_weights.py](distill/test_weights.py) — Weight loading probe
- [validator.py](distill/validator.py) — Python token validator

## HumanEval history · `distill/eval`

- [eval_humaneval.py](distill/eval/eval_humaneval.py) — Prototype without a working pass counter
- [inference_output.txt](distill/eval/inference_output.txt) — Saved inference output
- [run_output.txt](distill/eval/run_output.txt) — Saved run log

## MERA proposal · `distill/sandbox/operad_mera`

- [MANIFESTO.md](distill/sandbox/operad_mera/MANIFESTO.md) — Historical design sketch

## Torus sandbox · `distill/sandbox/physics`

- [output.txt](distill/sandbox/physics/output.txt) — First log
- [output_2.txt](distill/sandbox/physics/output_2.txt) — Second log
- [torus_proof.py](distill/sandbox/physics/torus_proof.py) — Phase engine experiment

## Associative memory prototypes · `distill/sandbox/training`

- [ast_hologram.py](distill/sandbox/training/ast_hologram.py) — Syntax pointers
- [babi_automated.py](distill/sandbox/training/babi_automated.py) — Temporal ingestion
- [babi_benchmark.py](distill/sandbox/training/babi_benchmark.py) — Task 1 evaluation
- [babi_binding.py](distill/sandbox/training/babi_binding.py) — Two-hop binding
- [babi_directed.py](distill/sandbox/training/babi_directed.py) — Time direction
- [babi_filtered.py](distill/sandbox/training/babi_filtered.py) — Three-hop trace
- [babi_fusion.py](distill/sandbox/training/babi_fusion.py) — Concept fusion
- [babi_hologram.py](distill/sandbox/training/babi_hologram.py) — Single fact
- [babi_relational.py](distill/sandbox/training/babi_relational.py) — Relational trace
- [babi_semantic.py](distill/sandbox/training/babi_semantic.py) — Query routing

## Training experiments and preprocessing · `distill/train`

- [cassette_compiler.py](distill/train/cassette_compiler.py) — AST cassette compiler
- [catalytic_train.py](distill/train/catalytic_train.py) — Stacked attention, curvature and phase accumulation
- [code_ingestion.py](distill/train/code_ingestion.py) — Code ingestion
- [corpus_ingestion.py](distill/train/corpus_ingestion.py) — Corpus ingestion
- [crystalline_burn.py](distill/train/crystalline_burn.py) — Ancilla cassette builder
- [hybrid_engine.py](distill/train/hybrid_engine.py) — Dual resonance
- [hybrid_transformer.py](distill/train/hybrid_transformer.py) — Core splice
- [hybrid_transformer_v2.py](distill/train/hybrid_transformer_v2.py) — Carrier wave
- [hybrid_transformer_v3.py](distill/train/hybrid_transformer_v3.py) — Combined transformer
- [kuramoto_drive.py](distill/train/kuramoto_drive.py) — Autoregression
- [native_hologram.py](distill/train/native_hologram.py) — One-shot memory
- [native_hologram_v2.py](distill/train/native_hologram_v2.py) — HumanEval matrix
- [train_adapters.py](distill/train/train_adapters.py) — Manual updates to low-rank adapters
- [train_catalytic.py](distill/train/train_catalytic.py) — Recurrent attention with dipole coupling
- [train_code.py](distill/train/train_code.py) — Training prompts reused in generation
- [train_humaneval.py](distill/train/train_humaneval.py) — Function-body training
- [train_superradiant.py](distill/train/train_superradiant.py) — Error backflow
- [train_swarm.py](distill/train/train_swarm.py) — Recurrent swarm

## ESAP and historical compression plans · `docs`

- [ALIGNMENT_CHANGELOG.md](docs/ALIGNMENT_CHANGELOG.md) — Alignment history
- [ALIGNMENT_README.md](docs/ALIGNMENT_README.md) — Alignment guide
- [PHASE_5_ROADMAP_E.X.md](docs/PHASE_5_ROADMAP_E.X.md) — Phase 5 plan
- [PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md) — Protocol specification
- [__init__.py](docs/__init__.py) — Package metadata
- [__main__.py](docs/__main__.py) — Compatibility CLI

## ELO references · `docs/vector_elo`

- [CHANGELOG.md](docs/vector_elo/CHANGELOG.md) — Original implementation record
- [README.md](docs/vector_elo/README.md) — Scoring owners and caveats
- [ROADMAP.md](docs/vector_elo/ROADMAP.md) — Original plan

## Invariant search evidence · `docs/vector_elo/experiments`

- [invariant_search_results.json](docs/vector_elo/experiments/invariant_search_results.json) — Geometry measurements

## Feral Resident integration · `feral`

- [reasoner.py](feral/reasoner.py) — NativeEigenReasoner implementation

## Older imports · `lib`

- [__init__.py](lib/__init__.py) — Re-exports shared alignment modules

## Curriculum and architecture experiments · `models`

- [_curriculum.py](models/_curriculum.py) — Shared position encoders, attention and equation sampling
- [atom_sys.py](models/atom_sys.py) — Catalytic rounds
- [c8.py](models/c8.py) — Eight complex products
- [capstone_fixes.py](models/capstone_fixes.py) — Section-specific changes
- [cat_retest.py](models/cat_retest.py) — Sets and graphs retest
- [cat_sys.py](models/cat_sys.py) — Catalytic equations
- [catalytic.py](models/catalytic.py) — Iterative math
- [close_gaps.py](models/close_gaps.py) — Sections 7 and 15
- [contrastive.py](models/contrastive.py) — Phase discrimination
- [eigen_shor_test.py](models/eigen_shor_test.py) — Period finding
- [generalize.py](models/generalize.py) — Unseen moduli
- [hologram_calc.py](models/hologram_calc.py) — Direct phase calculator
- [hologram_train.py](models/hologram_train.py) — Phase inputs
- [hologram_verify.py](models/hologram_verify.py) — Operation signatures
- [holographic.py](models/holographic.py) — Memory ensembles
- [holographic_calc.py](models/holographic_calc.py) — Phase encoding
- [language.py](models/language.py) — Language architecture
- [math.py](models/math.py) — Sections 1–2
- [narrow.py](models/narrow.py) — Dimension separation
- [push_s7.py](models/push_s7.py) — Section 7 routing
- [rev_sys.py](models/rev_sys.py) — Reversible attention
- [s10_complex.py](models/s10_complex.py) — Complex multiplication
- [s11_15.py](models/s11_15.py) — Sections 11–15
- [s3_linear.py](models/s3_linear.py) — Linear equations
- [s4_poly.py](models/s4_poly.py) — Polynomials
- [s5_compose.py](models/s5_compose.py) — Composition
- [s6_seq.py](models/s6_seq.py) — Sequences
- [s7_system.py](models/s7_system.py) — Equation systems
- [s8_calc.py](models/s8_calc.py) — Calculus
- [s9_trig.py](models/s9_trig.py) — Trigonometry
- [unified.py](models/unified.py) — Combined curriculum

## Experimental demonstrations · `proofs`

- [capstone.py](proofs/capstone.py) — Coherence gate
- [cd_attention.py](proofs/cd_attention.py) — Hermitian attention
- [composition.py](proofs/composition.py) — Rotation composition
- [continuum.py](proofs/continuum.py) — Dispersion
- [curvature_proof.py](proofs/curvature_proof.py) — Phase curvature
- [cybernetic_loop.py](proofs/cybernetic_loop.py) — Geometry classification
- [dipole.py](proofs/dipole.py) — Head coupling
- [geometry.py](proofs/geometry.py) — Transformation ratios
- [gravity_model.py](proofs/gravity_model.py) — Entropy weighting
- [phase_attention.py](proofs/phase_attention.py) — Value rotation
- [phase_mul.py](proofs/phase_mul.py) — Multiplication

## Knowledge and Feral experiments · `retrieval`

- [db.py](retrieval/db.py) — Database training and rewriting
- [feral_search.py](retrieval/feral_search.py) — Paper walks
- [hop.py](retrieval/hop.py) — Concept hops
- [retrieve.py](retrieval/retrieve.py) — Cassette search
- [talk.py](retrieval/talk.py) — Geodesic queries

## Learning variants · `training`

- [auto_feedback.py](training/auto_feedback.py) — HOLO feedback
- [feral.py](training/feral.py) — Feral vectors
- [iterative.py](training/iterative.py) — Iterative processing
- [thermo.py](training/thermo.py) — Entropy cycling

## Cross-model studies · `vector_communication`

- [README.md](vector_communication/README.md) — Study guide

## Channel experiments · `vector_communication/experiments`

- [cross_model_optimized.py](vector_communication/experiments/cross_model_optimized.py) — Optimized transfer
- [cross_model_quick.py](vector_communication/experiments/cross_model_quick.py) — Short transfer
- [dark_forest_full_scale.py](vector_communication/experiments/dark_forest_full_scale.py) — Full masking
- [dark_forest_scaled.py](vector_communication/experiments/dark_forest_scaled.py) — Scaled masking
- [dark_forest_test.py](vector_communication/experiments/dark_forest_test.py) — Initial masking
- [demo_cross_model_communication.py](vector_communication/experiments/demo_cross_model_communication.py) — Cross-model demo
- [diagnose_procrustes.py](vector_communication/experiments/diagnose_procrustes.py) — Rotation diagnostics
- [explore_cross_model_ceiling.py](vector_communication/experiments/explore_cross_model_ceiling.py) — Transfer ceiling
- [find_stable_anchors.py](vector_communication/experiments/find_stable_anchors.py) — Anchor stability
- [maximize_cross_model.py](vector_communication/experiments/maximize_cross_model.py) — Optimization
- [maximize_fast.py](vector_communication/experiments/maximize_fast.py) — Fast optimization
- [maximize_push.py](vector_communication/experiments/maximize_push.py) — Extended optimization

## Communication library · `vector_communication/lib`

- [__init__.py](vector_communication/lib/__init__.py) — Package exports
- [large_anchor_generator.py](vector_communication/lib/large_anchor_generator.py) — Anchor generation
- [vector_channel.py](vector_communication/lib/vector_channel.py) — Channel operations
- [vector_channel_sweep.py](vector_communication/lib/vector_channel_sweep.py) — Channel sweeps

## Historical results, read with KNOWN_LIMITATIONS.md · `vector_communication/reports`

- [CROSS_MODEL_ALIGNMENT_REPORT.md](vector_communication/reports/CROSS_MODEL_ALIGNMENT_REPORT.md) — Cross-model alignment
- [CROSS_MODEL_BREAKTHROUGH.md](vector_communication/reports/CROSS_MODEL_BREAKTHROUGH.md) — Transfer claim
- [DARK_FOREST_HOLOGRAPHIC_REPORT.md](vector_communication/reports/DARK_FOREST_HOLOGRAPHIC_REPORT.md) — Masking claim
- [LLM_TO_LLM_ALIGNMENT_REPORT.md](vector_communication/reports/LLM_TO_LLM_ALIGNMENT_REPORT.md) — Language model alignment
- [LLM_VECTOR_BRIDGE_REPORT.md](vector_communication/reports/LLM_VECTOR_BRIDGE_REPORT.md) — Vector bridge
- [NEMOTRON_QWEN_BREAKTHROUGH.md](vector_communication/reports/NEMOTRON_QWEN_BREAKTHROUGH.md) — Nemotron and Qwen claim
- [VECTOR_COMMUNICATION_REPORT.md](vector_communication/reports/VECTOR_COMMUNICATION_REPORT.md) — Channel summary

## Saved channel measurements · `vector_communication/results`

- [dark_forest_results.json](vector_communication/results/dark_forest_results.json) — Masking
- [dark_forest_scaled_results.json](vector_communication/results/dark_forest_scaled_results.json) — Scaled masking
- [maximize_fast_results.json](vector_communication/results/maximize_fast_results.json) — Fast optimization
- [maximize_push_results.json](vector_communication/results/maximize_push_results.json) — Extended optimization
- [test_results.json](vector_communication/results/test_results.json) — Channel test

## Model-dependent research probes · `vector_communication/tests`

- [test_7b_cross_arch.py](vector_communication/tests/test_7b_cross_arch.py) — 7B transfer
- [test_cross_arch_k_sweep.py](vector_communication/tests/test_cross_arch_k_sweep.py) — Rank sweep
- [test_cross_llm_vector.py](vector_communication/tests/test_cross_llm_vector.py) — Language model vectors
- [test_eigenvalue_spectrum.py](vector_communication/tests/test_eigenvalue_spectrum.py) — Spectrum
- [test_middle_mean.py](vector_communication/tests/test_middle_mean.py) — Middle pooling
- [test_native_llm_alignment.py](vector_communication/tests/test_native_llm_alignment.py) — Native alignment
- [test_native_llm_vectors.py](vector_communication/tests/test_native_llm_vectors.py) — Native vectors
- [test_nemotron_qwen.py](vector_communication/tests/test_nemotron_qwen.py) — Nemotron and Qwen
- [test_normalized_alignment.py](vector_communication/tests/test_normalized_alignment.py) — Normalization
- [test_svtp.py](vector_communication/tests/test_svtp.py) — SVTP
- [test_svtp_llm.py](vector_communication/tests/test_svtp_llm.py) — Language model SVTP
- [test_topology_verification.py](vector_communication/tests/test_topology_verification.py) — Topology
- [test_vector_communication.py](vector_communication/tests/test_vector_communication.py) — Channel

## Original discussions, historical context only · `vector_communication/transcripts`

- [vector communication_1.txt](vector_communication/transcripts/vector%20communication_1.txt) — Transcript 1
- [vector communication_10.txt](vector_communication/transcripts/vector%20communication_10.txt) — Transcript 10
- [vector communication_2.txt](vector_communication/transcripts/vector%20communication_2.txt) — Transcript 2
- [vector communication_3.txt](vector_communication/transcripts/vector%20communication_3.txt) — Transcript 3
- [vector communication_4.txt](vector_communication/transcripts/vector%20communication_4.txt) — Transcript 4
- [vector communication_5.txt](vector_communication/transcripts/vector%20communication_5.txt) — Transcript 5
- [vector communication_6.txt](vector_communication/transcripts/vector%20communication_6.txt) — Transcript 6
- [vector communication_7.txt](vector_communication/transcripts/vector%20communication_7.txt) — Transcript 7
- [vector communication_8.txt](vector_communication/transcripts/vector%20communication_8.txt) — Transcript 8
- [vector communication_9.txt](vector_communication/transcripts/vector%20communication_9.txt) — Transcript 9
