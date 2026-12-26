# HOLO file catalog

Research-Gate: diagnostic HOLO file directory index; no optimization, no gate promotion, and no complexity-wall crossing claimed.

[Start here](README.md) · [Family overview](../README.md)

Search for the filename or folder. Each row records the file’s role.
Run experiments explicitly. The [entry-point checks](../test_navigation.py)
scan Python literals for drive paths and flag common model and I/O calls at import.

Use [GPT-2](compression/models/gpt2/) for the canonical GPT-2 tokenizer bundle
(redundant tokenizer copies in `compressed_gpt2` and orphaned `models/` were
retired to recoverable trash in Phase 4; see [ACCOUNTING_REPORT.md](ACCOUNTING_REPORT.md)).
The two benchmark aliases preserve existing commands.
For model formats use the [weights guide](weights/README.md).

## Direct teacher transfer

- [analytic.py](analytic.py) — Fit and measure each retained teacher correction with a direct solve
- [test_teacher_paths.py](tests/test_teacher_paths.py) — CPU checks for out-of-span error, truncation and live temporal adapters

## Project guides

- [README.md](_archive/archives/README.md) — Layer mapping and text generation retired in R3, with source hashes and Git history
- [README.md](_archive/deprecated/README.md) — Calibration and cavity prototypes retired in R3, with source hashes and Git history
- [ACCOUNTING_REPORT.md](ACCOUNTING_REPORT.md) — Forensic directory accounting, duplicate/caller audit, 1.216 GB real-corpus & BF16 HFS5 benchmarks, and retirement menu
- [CHANGELOG.md](CHANGELOG.md) — Change record
- [EVIDENCE.md](EVIDENCE.md) — Current measurements, limits and reproduction links
- [FILES.md](FILES.md) — File catalog
- [HOLO_HISTORY.md](HOLO_HISTORY.md) — June 2026 design essay and historical terminology
- [LAYOUT_MAP.md](LAYOUT_MAP.md) — Three-tier directory layout and resolution of legacy two-numbering folders
- [NORTH_STAR_BOUNDARY_LAW.md](NORTH_STAR_BOUNDARY_LAW.md) — Plain-English Lab North Star (what we are searching for), Track 1/2/3 mission division, and the Five Unified Boundary-Crossing Laws (`100/100` zero-Mathlib Lean 4.37.1 proofs + Cross-Lane Compass Convergence, Gap Closure & Harvest: Zero-Label QEMU `COMPASS_DREAM_SELF_HEAL` + Full-Log `COMPASS_DREAM_RETRACE` + `redial` Joint Open-Set Gate + `DRMR` v2 Dream-Steering + `CATOS_O2D_COMM`, `phase_slabs` Signed Half-Plane Polytope Guard + `chisel` Uphill Shear + `mica` EigenCore Coupled Gauge, Primon Strict Two-Sided Interval Gate + `overtone` Odd-3 Breaker, `kinetic.md` Promise vs Multi-Deletion Gate, Real `kauri-DA` `239/256` with 0 Anchors & Real `kauri-CB` `116/256` at `k=32`, Live 512-vq Hyperbolic Constellation + 1,024-Bit Weyl Bank + Reusable Wormhole, Real `rivals.md` `428/1536` `Mesh 12 = 88/512`, Primon `-23` Noisy Gas + honest open frontier)
- [PROJECT_CARD.json](PROJECT_CARD.json) — Graph routing and scope
- [README.md](README.md) — Start here

## Unified `.holo` v5 (`HFS5`) container · `container`

- [ABC_RH_CATALYTIC_BRIDGE.md](container/ABC_RH_CATALYTIC_BRIDGE.md) — Forensic audit of untouched `abc_rh_437` Lean 4.37.1 modules (`Lib.Circuit`, `Lib.CatZero`, `Lib.Entropy`, `New.Seed.Main`, `New.Model.Geodesic`, `New.Model.Adelic`) bridged to Compass, Primon, CatOS and `.holo` v5 catalysis
- [HOLO_SPEC_V5.md](container/HOLO_SPEC_V5.md) — Unified `.holo` v5 (`HFS5`) specification, format map and CLI guide
- [__init__.py](container/__init__.py) — Public HFS5, codec, accelerator, Git-for-weights, binary index, optics/Shannon, SPC conditional compression, sharded constellations, Ed25519 proof envelopes, Primon/GRH & adelic catalytic bridge, ACG defect census, entropy-height, T5+T10 O-information synergy, Closure-Max-Entropy/Amari IPF & 3-axis ACG telemetry, E_3 basin compass, `HoloWitnessCartridge` exchange bus, Lean rational cert exporter, live `board-brief`, ATG Vol I Smith-height/Plucker-abc verifiers, Track-3 Unified Boundary-Crossing Law verifier/sealer, CAT(0) adapter merger, QEMU hardware RPC, model packer and X-Ray exports
- [accel_v5.py](container/accel_v5.py) — Lazy zero-AVX C11 accelerator loader for HFS5
- [acg_bridge_v5.py](container/acg_bridge_v5.py) — Phase-11 Adelic Catalytic Geometry (ACG) bridge: `P1/T3` exhaustive four-point dictionary (`MET_4 = CUT_4` Stella Octangula bijection + single-state no-go), `P7/T8` 8-object cross-lane defect census (`8/8` Grain `PGL(2,7)` isomorphism + metric no-go), and `P0/P8/P9` non-collapsing entropy-cone + Arakelov/Lipschitz height model & HFS5 drive auditor
- [adelic_catalytic_v5.py](container/adelic_catalytic_v5.py) — Phase 9–10 GRH Dirichlet character-orthogonal holographic adapter & SVD-LoRA banks (`32` LoRAs in 1 plate, `cos = 1.000`, `0` crosstalk), Primon Mobius hypercube `D_J`, `abc_rh_437` CAT(0)/Liouville/dual-metric auditors, 4-party escape-hatch tournament, real-weight modular-rank & CAT(0) 3-way merge checks and coupled two-place dirty-tape catalysis
- [atg_smith_plucker_v5.py](container/atg_smith_plucker_v5.py) — Phase-15 live `board-brief` coordinator, ATG Vol I Theorem 11.19 exact arbitrary-precision integer Smith-Normal-Form adelic matrix height (`4.24e-13` match to Arakelov minor-GCD), and Vol I Prop 11.48–11.50 four-point Plucker-abc (`{2,3,4,9}`) + Example 5.17 (`4.484599`) verifiers
- [boundary_law_v5.lean](container/boundary_law_v5.lean) — Track-3 (Phases 16–32) pure zero-Mathlib Lean 4.37.1 formalization of the Five Unified Boundary-Crossing Laws (**Centennial `100/100` theorems**, adding Phase-32 `#97` full-log catalytic retrace rewind & `weft` exploration-tax break-even, `#98` `redial` joint single-world inconsistency vs local majority familiarity, `#99` `phase_slabs` signed half-plane polytope non-additivity & `chisel` reversible shear, and `#100` Primon two-sided interval certification soundness & `overtone` dyadic-vs-odd-3 breaker; `0 sorry`/`native_decide`/`bv_decide`, `0` warnings; live CatOS `v4.38` cross-import verified)
- [boundary_law_v5.py](container/boundary_law_v5.py) — Track-3 (Phases 16–32) executable verifier, Ed25519 proof-carrying `.holo` v5 cartridge sealer (`seal_boundary_law_proof_cartridge`, `v17`, `100/100` Lean, `11` controls), and fail-closed loader (`load_and_verify_boundary_law_cartridge`)
- [cli.py](container/cli.py) — Unified `.holo` inspect, verify, scan, diff, diff-weights, merge, merge-adapters, compact, pack-safetensors, pack-gguf, xray, doctor, qemu-verify, qemu-rpc, shannon-audit, spc-pack, spc-resolve, cond-pack, cond-reconstruct, extents, shard, sign, verify-sig, adelic-audit, acg-census, entropy-height-audit, synergy-audit, primon-audit, closure-audit (`--strict`), acg-3axis, witness-probe, witness-index, lean-cert, board-brief, atg-audit, boundary-law, compass-3layer, phase21-strikes, field-lift-audit, compass-primon, compass-v5, compass-frontier, compass-os, compass-converge, compass-close-gaps, compass-harvest and migration CLI
- [closure_geometry_v5.py](container/closure_geometry_v5.py) — Phase-13 Closure-Max-Entropy Extremality Theorem (`Omega(P) - Omega(Q1) = +2 D_KL(P || Q1)`), Amari IPF multi-order geometric decomposition, DeepSeek `M_4(F_2)` Stella parity-control verification (`76.8% E2 + 23.2% E3 + 0% k>=4`), CatOS v4.33 `Sym_5(F_2)` basin `G_geom` monotonicity, real Primon `cube.json` exact closure-conditioned null (`+14.87 sigma` 2-body beyond closure), `T5` hidden-marginal leakage meter, and 3-Axis ACG HFS5 drive telemetry
- [codecs_v5.py](container/codecs_v5.py) — Unified HFS5 SVD (HoloLinear), MERA, PCA/Fourier image and NEO HOLO_ARITHMETIC BF16 palette codecs
- [compass_convergence_v5.py](container/compass_convergence_v5.py) — Phase-30 zero-PyTorch/zero-SciPy Cross-Lane Compass Convergence engine: bare-metal QEMU `DRMR` v2 closed-loop dream-steering (`COMPASS_DREAM_STEER`, live Bayesian pruning, Anti-Mode-Collapse singleton guard, `0`-bit `transcript_sha256` parity) + `CAT_CHAT` unscripted 4-hypothesis competing-belief revision via `COMPASS_SESSION`, cost-charged `kinetic.md` higher-order prospective disagreement gating (`det4`/`det5`), pure-NumPy annealed Sinkhorn GW zero-paired-anchor cross-encoder alignment (`kauri-DA` `239/256` e2e with 0 paired anchors + honest `kauri-CB` ceiling), CatOS Wave 3 classical `O(2d)` real-orthogonal commutator + curved-bulk `C_cross` aperture diagnostic + bare-metal QEMU `CATOS_O2D_COMM`, and Empirical-Bayes `rivals.md` (`428/1536`, `Mesh 12 = 88/512`) + Primon `-23` finite-trace noisy gas boundary
- [compass_engine_v5.py](container/compass_engine_v5.py) — Phase-27 zero-PyTorch Full Compass Parity engine: consistent 8-fold anchor-OOF spectral-whitened double-centering on Maple (`493/512`, `256/256` on DA, `62/64` quartets on CB), zero-receiver-label spectral-bridge + strictly `Sigma`-orthogonal Compass MI active inquiry on Kauri (`125/256` CB, `231/256` DA = `356/512`, `+52` over `kauri.md` best alt, `+43` causal feedback gain, `V - W = 0` on DA), live closed-loop `Q16` Compass code controller over `M = 3` unseen C/Python code worlds (`36.3%` selective error reduction at `2.73%` probe rate), and binary HFS5 `CompassCartridgeV5` (`CPWS` + `ED25` + SPC) sealer for bare-metal QEMU boot
- [compass_frontier_v5.py](container/compass_frontier_v5.py) — Phase-28 zero-PyTorch Compass Frontier engine: binary `CPSC` (`692 B`) + `ED25` + SPC `CompassSessionCartridge` & bare-metal QEMU multi-turn `COMPASS_SESSION` verifier (`0`-bit parity including `transcript_sha256`, adaptive branching, dynamic Anti-Mode-Collapse rival spawning `M=1->3`, `#PF` & tamper kills), Kauri zero-label 8-fold anchor-OOF auto-bridge (`387/512`, CB=`148/256`, DA=`239/256`, `+94` causal feedback gain) + 4-bit Mahalanobis open-set bracket (`DA AUROC=0.9311, 99.60% sel_acc`) + unseen nonlinear 3rd-encoder holdout, strict Depth-3/4 autonomous instrument invention (gauge-invariant partition refinement + operand promotion + knockouts), and independent Q34 `1,392`-map / `696`-orbit consequence inversion verifier
- [compass_gap_closure_v5.py](container/compass_gap_closure_v5.py) — Phase-31 zero-PyTorch/zero-SciPy Compass Gap-Closure engine: true ZERO-LABEL bare-metal QEMU intrinsic conservation self-healing (`COMPASS_DREAM_SELF_HEAL`, ZERO `LOAD_OBS`, `rule_id=1/2/3`), `COMPASS-20261226033239` kinetic promise row bisection (`<= 6` / `<= 9`) vs 2-deletion parity evasion & Covering Multi-Deletion Gate (`100%` exact across `0/1/2` deletions), pure-NumPy Iterative Seeded Bridge-GW closing real frozen `kauri-CB` (`k = 32 -> 116/256`, `k = 48 -> 134/256`), `COMPASS-20261226033933` Q16 shear rounding-margin pre-flight guard + fail-closed Lossless Reversible Vault in `.holo` v5 (`0/4,096` cross-gen failures) + `PRIMONSWARM-20261226034950` 3-way Resolution-vs-Contradiction Compass Gate (`0` FP32 false rejections), and `CATOS-20261226033513` live `512`-vq `HyperbolicHoloConstellationV5` across `17` physical `.holo` v5 shards + `1,024`-bit zero-bond-growth Weyl-Heisenberg harmonics + physical disk shard deletion pure-NumPy Uhlmann fidelity + reusable wormhole double-commutator
- [compass_harvest_v5.py](container/compass_harvest_v5.py) — Phase-32 zero-PyTorch/zero-SciPy Compass Harvest & Primon Interval Certification engine: bare-metal QEMU full-log catalytic retrace (`COMPASS_DREAM_RETRACE`, `retrace` 098 recovering `5` frozen early steps with `0` backup bytes & `0` probes) + `weft` (096) break-even horizon `H* = C_exp/delta_g`, `redial` (092) joint single-world consistency open-set gate (Python `64/64` + QEMU `redial_joint_empty = 1`), `phase_slabs` (101/102) signed half-plane polytope repair guard (`16/16` exact) + `chisel` (095) uphill shear escape + pure-NumPy `mica` (071) coupled gauge on `MultiHeadComplexAttention`, and `PRIMONSWARM-20261226042409` strict two-sided interval certification gate (`CERTIFY_LAW` only when `|y| + e <= t`) + `overtone` (088) dyadic-vs-odd-3 breaker (`12*h^3`)
- [compass_os_v5.py](container/compass_os_v5.py) — Phase-29 zero-PyTorch Unified Compass Operating System engine: binary `DRMR` (`92 B` hdr + `M = 2..3` `RQ16` v2 neural worlds) Catalytic Dreamer sealer & bare-metal QEMU `COMPASS_DREAM_RUN` verifier (`0`-bit parity, in-place `k`-step catalytic counterfactual rollback/replay), `Q16` Compass gating `M = 8` rank-8 LoRAs on ONE zero-crosstalk GRH `.holo` plate + SPC retrieval + 50% physical plate cut, 1D quantile-warped zero-label Auto-OOF Kauri (`CB = 154/256`, `389/512` total) + honest local-tangent variance falsifier + zero-paired-anchor alien alignment (`16/16` in 1 Q34 trial), and real `rivals.md` `Tree 11 / Mesh 12 / Full 13` (`24` devices, `1,536` unseen interventions -> `417/1536`, `24/24` recursive, `Tree 11` strict depth `3..5`)
- [compass_primon_v5.py](container/compass_primon_v5.py) — Phase-26 zero-PyTorch Compass & Primon Resurgence engine: Maple zero-test-word/zero-test-label off-diagonal LOO reference-anchor calibration (`229/256` CB, `250/256` DA / `64/64` quartets; synthetic anisotropic holdout `93.85%` vs `82.32%` row-cos) + Law III neutral-pair synergy + causal chance controls, zero-float `Q16` Compass Epistemic Kernel (`compass_evaluate_state_q16`, `compass_score_probe_q16`, `0`-bit parity with bare-metal QEMU), and Primon `outside_inventory` verification + Ed25519 `PMCM` Commit-Before-Challenge sealer (`seal_primon_commitment_cartridge`)
- [constellation_v5.py](container/constellation_v5.py) — Sharded O(1)-RAM `.holo` constellations (`HoloConstellation`) with local `pread`/`MADV_DONTNEED`, HTTP/1.1 Range streaming, `@H:<sha12>` cross-shard lookup and multi-file holographic erasure constellations
- [field_lift_m_m_v5.py](container/field_lift_m_m_v5.py) — Phase-22/23/24/25 Track-1/Mountain-2 pure-NumPy (zero PyTorch) verifier for non-symmetric `M_2(F_4)` (`9/10` exact proven optimum, `<= 8` UNSAT), Frobenius-dual non-symmetric `M_2(F_8)` (`21/22`), linearized-Frobenius $3(2^{m/2}-1)$ obstruction census, Phase-23 Full-$2^{25}$ $M_5(\mathbb{F}_2)$ symmetry barrier census (`A_5` `15/16` pentagon, `|Aut_{S_4}(M4_STELLA)| = 1`), Phase-24 Zero-Z3 `Alt_8` $\Phi(Q_4, L_6)$ Theorem (`verify_all_2n_exterior_phi_rigidity`), and **Phase-25 Zero-Z3 Universal All-($2n \ge 10$) Wedge-$Q_4$ + $\operatorname{rank}(\star L_{2n-2})$ Rigidity Verifier** (`verify_all_2n_ge10_wedge_and_rank_rigidity`: `192/192` `V_8->V_10`, `162/162` `Sp_10` RCFs, `Alt_10`/`Alt_12`/`M_5`/`M_6`, `0` mismatches)
- [git_weights_v5.py](container/git_weights_v5.py) — Sub-tensor paged O(changed_tiles) delta checkpoints, structural weight/manifold diffs and cryptographic two-parent DAG merges
- [hfs5_accel.c](container/hfs5_accel.c) — Zero-AVX C11 SHA-256, variable-dim T^D batch cosine and exact BF16 palette kernels
- [hfs5_appliance_guest.h](container/hfs5_appliance_guest.h) — Phase-24–32 freestanding zero-libc, zero-heap, zero-float, zero-SIMD/AVX C11 bare-metal QEMU appliance extensions: RFC-8032 Ed25519 verifier, `Q16-RevGRU` (`RQ16` v1/v2), `S_5` ping-pong, `NEOBUS_Z64_CAT`, `CATOS_B3_SWAR`, `CATOS_O2D_COMM` (exact integer `O(2d)` orthogonal commutator across 512 2D pairs of 4 KB dirty RAM), `DELTA3_CUBIC_CAT`, zero-float `Q16` Compass Epistemic Kernel (`COMPASS_EVAL`, `COMPASS_SCORE_PROBE`, `COMPASS_BOOT_STEP`, `COMPASS_SESSION`, `COMPASS_DREAM_RUN`, closed-loop `COMPASS_DREAM_STEER`, true ZERO-LABEL `COMPASS_DREAM_SELF_HEAL`, and Phase-32 `COMPASS_DREAM_RETRACE` full-log catalytic retrace + `redial` joint open-set guard), and `PRIMON_COMMIT_VERIFY`
- [hfs5_guest.h](container/hfs5_guest.h) — Freestanding zero-libc, zero-heap, zero-SIMD/AVX C11 HFS5 reader and bare-metal catalytic dirty-tape verifier
- [hfs5_simd_opt.c](container/hfs5_simd_opt.c) — Strictly opt-in native AVX2+FMA batch BF16 palette matvec kernel verified against the zero-AVX C11 oracle
- [holo_v5.py](container/holo_v5.py) — Append-only, full-tree Merkle, zero-copy 4K mmap `HoloDriveV5` runtime with Zlib/Zstd codecs, `compact()` and canonical Lab receipts
- [index_v5.py](container/index_v5.py) — Zero-JSON 4K-mmap binary CSR inverted index, SimHash multi-probe T^D phase pruning and cross-modal query engine
- [model_cartridge_v5.py](container/model_cartridge_v5.py) — Pure-Python `.safetensors` and GGUF v2/v3 HFS5 cartridge packers, zero-copy PyTorch streaming and AVX2 oracle verification
- [optics_v5.py](container/optics_v5.py) — True complex holography (diffused plates, cut-in-half non-local recovery, associative superposition, superposed multi-skill holographic adapter banks, erasure shards, progressive Shannon aperture, phase-conjugate catalysis) and Dimensional Shannon / Three-Regime (EH-01 / EH-04) Entropy analyzer
- [phase_v5.py](container/phase_v5.py) — Deterministic pure-NumPy variable-dim T^D phase encoding, edge binding and text chunking primitives
- [proof_v5.py](container/proof_v5.py) — Ed25519 asymmetric signing and proof-carrying `.holo` envelopes sealing Lean 4.37.1 axiom audits and negative controls into the Merkle lineage
- [qemu_cartridge_v5.py](container/qemu_cartridge_v5.py) — Space-safe bare-metal x86 Multiboot QEMU `.holo` verifier, CR0.WP hardware-paged interactive serial RPC dirty-tape machine, and **Phase-24–32 bare-metal appliance (`build_qemu_appliance_kernel`, `run_qemu_appliance_rpc`, `pack_generic_rq16_ed25_cartridge`, `163,760 B` zero-AVX ELF)** with real x86 IDT `#PF` (vector 14), freestanding RFC-8032 Ed25519 boot verification over `DRMR`/`RQ16`/`PMCM`/`CPWS`/`CPSC`, `LOAD_OBS`, `RQ16` v1/v2 `Q16-RevGRU`, `S_5`, `NEOBUS_Z64_CAT`, `CATOS_B3_SWAR`, `CATOS_O2D_COMM`, `DELTA3_CUBIC_CAT`, `COMPASS_EVAL`, `COMPASS_SCORE_PROBE`, `COMPASS_BOOT_STEP`, `COMPASS_SESSION`, `COMPASS_DREAM_RUN`, `COMPASS_DREAM_STEER`, `COMPASS_DREAM_SELF_HEAL`, `COMPASS_DREAM_RETRACE`, and `PRIMON_COMMIT_VERIFY`
- [records_v5.py](container/records_v5.py) — Typed HFS5 manifest descriptors (`HoloExtentV5`, pages, edges, tensors, slots) and fail-closed integrity/capability exception classes
- [spc_v5.py](container/spc_v5.py) — Native Semantic Pointer Compression (H(X) -> H(X|S)) synchronized `@H:<sha12>` codebook, fail-closed handshake, Merkle-diff auto-sync, conditional weight/plate deltas and conditional paged KV-cache checkpoints
- [spec_v5.py](container/spec_v5.py) — HFS5 binary headers, alignment, Zlib/Zstd block codecs, SHA-256 Merkle and HMAC capability primitives
- [synergy_t5_t10_v5.py](container/synergy_t5_t10_v5.py) — Phase-12 `T5+T10` multi-body O-information catalytic secret-sharing synergy engine (exact `+(r-1)b` vs `-(r-1)b` duality, `TENSOR_WORKSPACE` adaptive control falsifier, `S_5` & `TreeEval`), real archived Primon L-function Mobius cube (`21/21` exact + `-13.08 sigma` synergy + bare-metal QEMU mod-257), and first-class CAT(0) barycenter `merge_holo_adapters_cat0`
- [universal.py](container/universal.py) — Cross-format `.holo` detector, verifier and lossless `v1.4.0` / `HFS4` / legacy-image migrator
- [witness_compass_v5.py](container/witness_compass_v5.py) — Phase-14/15/20/21 `E_3` multi-body synergy, support-coverage & Walsh-cumulant basin compass (`C_cum3_support_normalized`, `pigeonhole_k_max`, `support_hole_kl_floor_bits`) across `m=2..6`, polynomial-time unbiased U-statistic Walsh + Wick-connected `K_4` + table-free `F_2`-rank & Renyi-2 engine (`score_polynomial_unbiased_walsh_compass`, scales to `T = 22+`), minimax Gate-then-Barycenter & proportional zero-drift CAT(0) consolidation (`compute_gate_then_barycenter_cat0`, `compute_support_normalized_cat0_barycenter`), CatOS v4.35 exact `31`-principal / `110`-offdiag minor autopsy & rank-1 `kappa_3` dichotomy, standardized fail-closed `HoloWitnessCartridge` exchange bus, Lean-ready exact rational certificate exporter, and live `EigenBuddyHoloAdapterBankV5` CAT(0) basin consolidation loop
- [xray_v5.py](container/xray_v5.py) — Zero-CDN glass-box HTML X-Ray visual inspector with live 3-Axis ACG Telemetry gauges (Closure Lock x Beyond-Closure Geometry x Arakelov Height) and Lab-wide `.holo` doctor (`--acg`)

## Model comparisons · `analysis`

- [bench_compare.py](analysis/bench_compare.py) — Shared inference benchmark
- [bench_ranks.py](analysis/bench_ranks.py) — Seeded CPU rank sweep
- [bench_safe.py](analysis/bench_safe.py) — Compressed mode alias, same as tests/test_patcher.py
- [k_sweep.py](analysis/k_sweep.py) — Alias of weights _k_sweep, includes the fidelity spread
- [qwen_05b_rank128.json](analysis/qwen_05b_rank128.json) — 2026-12-12 next-token measurements

## Compression evidence · `compression/docs`

- [AGENT_SUMMARY.md](compression/docs/AGENT_SUMMARY.md) — Earlier handoff
- [CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md](compression/docs/CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md) — Topology codec report
- [FINAL_REPORT.md](compression/docs/FINAL_REPORT.md) — Historical results
- [HOLO_MATH_TEST_REPORT.md](compression/docs/HOLO_MATH_TEST_REPORT.md) — Synthetic rank checks
- [HOLO_THEORY.md](compression/docs/HOLO_THEORY.md) — Theory and hypotheses
- [README.md](compression/docs/README.md) — Start here for codecs

## Additional compression studies · `compression/extensions`

- [MASTER_REPORT.md](compression/extensions/MASTER_REPORT.md) — Study summary

## Rate-adaptive quantization · `compression/extensions/01_ravq_holonet`

- [REPORT.md](compression/extensions/01_ravq_holonet/REPORT.md) — Study report
- [ravq_holonet.py](compression/extensions/01_ravq_holonet/ravq_holonet.py) — Hierarchical VQ experiment

## Spectral validation · `compression/extensions/02_swift_svd`

- [REPORT.md](compression/extensions/02_swift_svd/REPORT.md) — Study report
- [swift_svd_validate.py](compression/extensions/02_swift_svd/swift_svd_validate.py) — Dimension probe

## Saved low-rank adapter measurements · `compression/extensions/03_flat_llm`

- [benchmark_results.json](compression/extensions/03_flat_llm/benchmark_results.json) — Benchmark
- [diagnostics_results.json](compression/extensions/03_flat_llm/diagnostics_results.json) — Diagnostics
- [train_results.json](compression/extensions/03_flat_llm/train_results.json) — Training

## Audio tensor experiments · `compression/extensions/04_mps_audio`

- [REPORT_task4a.md](compression/extensions/04_mps_audio/REPORT_task4a.md) — Time-domain report
- [REPORT_task4b.md](compression/extensions/04_mps_audio/REPORT_task4b.md) — Fourier report
- [task4a_time.py](compression/extensions/04_mps_audio/task4a_time.py) — Time-domain comparison
- [task4b_fft.py](compression/extensions/04_mps_audio/task4b_fft.py) — Fourier comparison

## Image formats · `compression/image`

- [README.md](compression/image/README.md) — Reader selection
- [catcas_holo_image.py](compression/image/catcas_holo_image.py) — Sparse Fourier topology codec
- [holo.py](compression/image/holo.py) — PCA archive and CLI
- [holo_core.py](compression/image/holo_core.py) — Shared rank selection
- [holo_native_viewer.py](compression/image/holo_native_viewer.py) — Topology viewer
- [holo_open.pyw](compression/image/holo_open.pyw) — Windows file opener
- [test_holo_math.py](compression/image/test_holo_math.py) — Math checks

## Representation experiments · `compression/image/quantum_analogies`

- [bloch_compress.py](compression/image/quantum_analogies/bloch_compress.py) — Bloch sphere encoding
- [qubit_compress.py](compression/image/quantum_analogies/qubit_compress.py) — Amplitude encoding

## Historical image measurements · `compression/image/results`

- [REPORT_HOLOGRAPHIC_COMPRESSION.md](compression/image/results/REPORT_HOLOGRAPHIC_COMPRESSION.md) — Holographic reconstruction
- [REPORT_VECTOR_QUANTIZATION_HOLOGRAPHY.md](compression/image/results/REPORT_VECTOR_QUANTIZATION_HOLOGRAPHY.md) — VQ rate and distortion

## Address and text experiments · `compression/image/vector_quant`

- [manifold_text.py](compression/image/vector_quant/manifold_text.py) — Manifold addressing
- [manifold_text_v2.py](compression/image/vector_quant/manifold_text_v2.py) — Diffuser variant
- [projector.py](compression/image/vector_quant/projector.py) — Address projection
- [text_compress.py](compression/image/vector_quant/text_compress.py) — Direct text
- [text_compress_v2.py](compression/image/vector_quant/text_compress_v2.py) — Redundancy experiment
- [text_projector.py](compression/image/vector_quant/text_projector.py) — Text projection
- [word_compress.py](compression/image/vector_quant/word_compress.py) — Word reconstruction

## Generation feedback experiments · `compression/llm_spectral/auto_feedback`

- [IMPL_REPORT.md](compression/llm_spectral/auto_feedback/IMPL_REPORT.md) — Implementation report
- [auto_feedback.py](compression/llm_spectral/auto_feedback/auto_feedback.py) — Quality loop
- [cortex_recovery.py](compression/llm_spectral/auto_feedback/cortex_recovery.py) — Cortex recovery
- [facts.db](compression/llm_spectral/auto_feedback/facts.db) — Local facts database
- [facts_cassette.py](compression/llm_spectral/auto_feedback/facts_cassette.py) — Facts retrieval
- [harden.py](compression/llm_spectral/auto_feedback/harden.py) — Repetition penalty and cache profiling
- [run_extended.py](compression/llm_spectral/auto_feedback/run_extended.py) — Extended run
- [test_facts.py](compression/llm_spectral/auto_feedback/test_facts.py) — Retrieval probe
- [test_pretrained.py](compression/llm_spectral/auto_feedback/test_pretrained.py) — Pretrained adapter probe

## Feedback documentation · `compression/llm_spectral/auto_feedback/docs`

- [README.md](compression/llm_spectral/auto_feedback/docs/README.md) — Implementation guide

## Recorded feedback · `compression/llm_spectral/auto_feedback/results`

- [feedback_results.json](compression/llm_spectral/auto_feedback/results/feedback_results.json) — First run
- [feedback_results_v2.json](compression/llm_spectral/auto_feedback/results/feedback_results_v2.json) — Second run

## Gemma measurements · `compression/llm_spectral/gemma`

- [gemma_pca_calibration.json](compression/llm_spectral/gemma/gemma_pca_calibration.json) — PCA calibration
- [native_test.json](compression/llm_spectral/gemma/native_test.json) — Historical counter error, retained to audit the original report
- [step3_results.json](compression/llm_spectral/gemma/step3_results.json) — Step 3 validation

## Gemma attention adapters · `compression/llm_spectral/gemma/adapters`

- [ADAPTER_REPORT.md](compression/llm_spectral/gemma/adapters/ADAPTER_REPORT.md) — Study report
- [adapter_results.json](compression/llm_spectral/gemma/adapters/adapter_results.json) — Adapter measurements
- [test_generation.py](compression/llm_spectral/gemma/adapters/test_generation.py) — Prints saved Gemma adapter scores without running generation
- [train_gemma_adapter.py](compression/llm_spectral/gemma/adapters/train_gemma_adapter.py) — Training using the shared flat adapter

## Gemma projection integration · `compression/llm_spectral/gemma/native`

- [native_test.py](compression/llm_spectral/gemma/native/native_test.py) — PCA hook probe

## Phase measurements · `compression/llm_spectral/phase`

- [gpt2_generation_2026-12-13.json](compression/llm_spectral/phase/gpt2_generation_2026-12-13.json) — Full-model perplexity, cache sizes and greedy output checks by layer group and seed
- [gpt2_phase_validation_2026-12-13.json](compression/llm_spectral/phase/gpt2_phase_validation_2026-12-13.json) — Paired GPT-2 measurements, controls and checkpoint hash
- [plv_matrix.json](compression/llm_spectral/phase/plv_matrix.json) — Locking matrix
- [task2_dispersion_k3.json](compression/llm_spectral/phase/task2_dispersion_k3.json) — Dispersion at k=3
- [task2_dispersion_k9.json](compression/llm_spectral/phase/task2_dispersion_k9.json) — Dispersion at k=9
- [task2_k3.json](compression/llm_spectral/phase/task2_k3.json) — Task 2 at k=3
- [task2_k9.json](compression/llm_spectral/phase/task2_k9.json) — Task 2 at k=9
- [task3_results.json](compression/llm_spectral/phase/task3_results.json) — Task 3 results
- [task5_monitor.json](compression/llm_spectral/phase/task5_monitor.json) — Task 5 monitor

## GPT-2 runs · `compression/llm_spectral/sweeps`

- [SWEEP_REPORT.md](compression/llm_spectral/sweeps/SWEEP_REPORT.md) — Sweep summary
- [sweep_task1.json](compression/llm_spectral/sweeps/sweep_task1.json) — Task 1 data
- [sweep_task2.json](compression/llm_spectral/sweeps/sweep_task2.json) — Task 2 data
- [sweep_task3.json](compression/llm_spectral/sweeps/sweep_task3.json) — Task 3 data
- [sweep_task4.json](compression/llm_spectral/sweeps/sweep_task4.json) — Task 4 data
- [sweep_task5.json](compression/llm_spectral/sweeps/sweep_task5.json) — Task 5 data

## Compressed GPT-2 metrics · `compression/models/compressed_gpt2`

- [compression_stats.json](compression/models/compressed_gpt2/compression_stats.json) — Compression metrics

## Baseline GPT-2 bundle · `compression/models/gpt2`

- [config.json](compression/models/gpt2/config.json) — Architecture
- [generation_config.json](compression/models/gpt2/generation_config.json) — Generation settings
- [merges.txt](compression/models/gpt2/merges.txt) — Shared BPE merges
- [special_tokens_map.json](compression/models/gpt2/special_tokens_map.json) — Special tokens
- [tokenizer_config.json](compression/models/gpt2/tokenizer_config.json) — Tokenizer settings
- [vocab.json](compression/models/gpt2/vocab.json) — Vocabulary

## Historical proposals · `compression/roadmaps`

- [README.md](compression/roadmaps/README.md) — Plan index
- [ROADMAP_GLM47_COMPRESSION.md](compression/roadmaps/ROADMAP_GLM47_COMPRESSION.md) — GLM compression
- [TINY_COMPRESS_ROADMAP.md](compression/roadmaps/TINY_COMPRESS_ROADMAP.md) — Tiny Compress roadmap

## Earlier HOLO investigations · `docs`

- [CAT_CAS_INTEGRATION_DOSSIER.md](docs/CAT_CAS_INTEGRATION_DOSSIER.md) — CAT_CAS connections
- [ENGINE_REPORT.md](docs/ENGINE_REPORT.md) — Engine results
- [PAPER_WORMHOLE.md](docs/PAPER_WORMHOLE.md) — Wormhole proposal
- [REPORT_4_5.md](docs/REPORT_4_5.md) — Phase 4.5 results
- [ROADMAP_2.md](docs/ROADMAP_2.md) — Second roadmap
- [ROADMAP_PHASE4.md](docs/ROADMAP_PHASE4.md) — Phase 4 plan

## Model experiments · `pipeline`

- [README.md](pipeline/README.md) — Task and reader map
- [qwen_05b.py](pipeline/qwen_05b.py) — Shared 0.5B bindings

## DeepSeek preprocessing · `pipeline/01_distill`

- [extract_attn.py](pipeline/01_distill/extract_attn.py) — Original attention export for inspection
- [extract_aux.py](pipeline/01_distill/extract_aux.py) — Alias of weights _extract_aux
- [pre_extract_ffn.py](pipeline/01_distill/pre_extract_ffn.py) — Alias of weights _pre_extract_ffn

## Local Qwen probes · `pipeline/02_cavity`

- [_cavity.py](pipeline/02_cavity/_cavity.py) — Shared local model loading and cavity operations
- [cavity_full.py](pipeline/02_cavity/cavity_full.py) — Full attention
- [fractal_cavity.py](pipeline/02_cavity/fractal_cavity.py) — Bit reordering
- [phase_cavity_test.py](pipeline/02_cavity/phase_cavity_test.py) — Single layer

## Weight corrections and historical cavity · `pipeline/03_wormhole`

- [mtp_correction.py](pipeline/03_wormhole/mtp_correction.py) — MTP correction writer
- [mtp_infer.py](pipeline/03_wormhole/mtp_infer.py) — MTP evaluation
- [unified_cavity.py](pipeline/03_wormhole/unified_cavity.py) — Combined cavity probe with explicit local inputs

## Calibration and corrections · `pipeline/04_calibrate`

- [autotune.py](pipeline/04_calibrate/autotune.py) — Fit shared right factors
- [correction_tape.py](pipeline/04_calibrate/correction_tape.py) — Left factor corrections
- [residual_correct.py](pipeline/04_calibrate/residual_correct.py) — Alias of weights _residual_correct

## Inference and model experiments · `pipeline/05_inference`

- [catalytic_27b.py](pipeline/05_inference/catalytic_27b.py) — 0.5B lattice experiment
- [corrected_inference.py](pipeline/05_inference/corrected_inference.py) — Left factor correction reader
- [holographic_engine.py](pipeline/05_inference/holographic_engine.py) — DeepSeek HolographicBrain
- [native_27b.py](pipeline/05_inference/native_27b.py) — 0.5B student training

## Offline checks and legacy benchmark commands · `tests`

- [test_autotune_roundtrip.py](tests/test_autotune_roundtrip.py) — Autotune round trip
- [test_b7_controls.py](tests/test_b7_controls.py) — Phase budgets, swap controls and post-MLP reference traces
- [test_b8_transport.py](tests/test_b8_transport.py) — Frame orientation, packet propagation, complement and suffix checks
- [test_cal.py](tests/test_cal.py) — Calibrated benchmark alias
- [test_cavity_entrypoints.py](tests/test_cavity_entrypoints.py) — CPU probes, arguments and untouched model state
- [test_deepseek_engines.py](tests/test_deepseek_engines.py) — DeepSeek engines
- [test_deepseek_preprocessing.py](tests/test_deepseek_preprocessing.py) — Extraction and dispatch
- [test_distill_qwen.py](tests/test_distill_qwen.py) — Phase summary
- [test_distillation.py](tests/test_distillation.py) — SVD, path routing and independent output checks
- [test_eigen_adapter.py](tests/test_eigen_adapter.py) — Eigen archive adapter
- [test_gemma.py](tests/test_gemma.py) — Offline projection pairing, score and output checks
- [test_gpt2_generation.py](tests/test_gpt2_generation.py) — Compare compressed GPT-2 generation against independent full-width attention
- [test_holo_receipt.py](tests/test_holo_receipt.py) — Artifact receipts
- [test_holo_v5_acg_bridge.py](tests/test_holo_v5_acg_bridge.py) — Phase-11 ACG bridge checks: `P1/T3` four-point dictionary, `P7/T8` 8-object defect census & Grain `PGL(2,7)` conjugacy/no-go, `P0/P8/P9` non-collapsing entropy-cone + Arakelov/Lipschitz height model, HFS5 dual-channel drive audit and `acg-census`/`entropy-height-audit` CLI
- [test_holo_v5_adelic_catalytic.py](tests/test_holo_v5_adelic_catalytic.py) — Phase-9/10 GRH character-orthogonal zero-crosstalk holographic adapter & SVD-LoRA banks, Primon Mobius hypercube isolation, `abc_rh_437` CAT(0)/Liouville/dual-metric auditors, 4-party escape tournament, real-weight modular-rank & CAT(0) merge checks and coupled two-place dirty-tape catalysis
- [test_holo_v5_boundary_law.py](tests/test_holo_v5_boundary_law.py) — Track-3 (Phases 16–32) Unified Boundary-Crossing Law checks: live `100/100` pure zero-Mathlib Lean 4.37.1 verification (`0` warnings, `0 sorryAx`), all 5 falsifier/negative-control suites, bare-metal QEMU `#PF` + Ed25519 + `RQ16`/`NeoBus-Z64`/`CatOS-B3`/`Delta^3`/`S_5` appliance, Ed25519 proof-carrying `.holo` v5 sealing (`v17`), and `holo boundary-law` CLI
- [test_holo_v5_closure_geometry.py](tests/test_holo_v5_closure_geometry.py) — Phase-13 Closure-Max-Entropy Extremality Theorem, DeepSeek `M_4(F_2)` Stella parity-control & Amari `E_3` verification, CatOS v4.33 `m=5` basin `G_geom` monotonicity, Primon closure-conditioned null, `T5` hidden-marginal leakage meter, and 3-Axis ACG X-Ray/doctor/CLI checks
- [test_holo_v5_codecs_and_accel.py](tests/test_holo_v5_codecs_and_accel.py) — Zero-AVX C11 accelerator, SVD/MERA/BF16-palette direct-product and HFS5 compact checks
- [test_holo_v5_compass_convergence.py](tests/test_holo_v5_compass_convergence.py) — Phase-30 strict `-W error` tests (`5/5`, ZERO PyTorch, ZERO SciPy) for bare-metal QEMU `DRMR` v2 closed-loop dream-steering + `CAT_CHAT` 4-hypothesis belief revision, `kinetic.md` cost-charged higher-order prospective gating (`det4`/`det5`), noisy zero-paired-anchor annealed Sinkhorn GW on synthetic SNR + real frozen `kauri-DA`/`kauri-CB`, CatOS Wave 3 `O(2d)` commutator + curved-bulk `C_cross` + QEMU `CATOS_O2D_COMM`, and Empirical-Bayes `rivals.md` (`428/1536`, `Mesh 12 = 88/512`) + Primon `-23` noisy gas boundary + CLI/runtime integration
- [test_holo_v5_compass_engine.py](tests/test_holo_v5_compass_engine.py) — Phase-27 strict `-W error` tests (`4/4`) for Maple consistent-OOF spectral double-centering (`493/512`, `256/256` DA), Kauri zero-label `Sigma`-orthogonal MI (`356/512`, `+52` over best alt, `+43` causal feedback), live closed-loop `Q16` Compass code controller, and bare-metal QEMU `CPWS` + `ED25` `COMPASS_BOOT_STEP` (`0`-bit parity & tamper kill)
- [test_holo_v5_compass_frontier.py](tests/test_holo_v5_compass_frontier.py) — Phase-28 strict `-W error` tests (`4/4`) for bare-metal QEMU autonomous multi-turn `COMPASS_SESSION` (`CPSC` + dynamic rival spawning + `0`-bit `transcript_sha256` parity), Kauri zero-label auto-OOF (`387/512`, `CB=148/256`, `DA=239/256`) + 4-bit Mahalanobis open-set bracket + 3rd-encoder nonlinear holdout, strict Depth-3/4 autonomous instrument invention + knockouts, and Q34 `1,392`-map consequence inversion breaking
- [test_holo_v5_compass_gap_closure.py](tests/test_holo_v5_compass_gap_closure.py) — Phase-31 strict `-W error` tests (`5/5`, ZERO PyTorch, ZERO SciPy) for true ZERO-LABEL bare-metal QEMU `COMPASS_DREAM_SELF_HEAL` + all-violated negative control, `COMPASS-20261226033239` kinetic promise row bisection vs 2-deletion Covering Gate, seeded Bridge-GW closing real frozen `kauri-CB` (`k=32 -> 116/256`, `k=48 -> 134/256`), `COMPASS-20261226033933` lossless `.holo` v5 reversible shear vault + `PRIMONSWARM-20261226034950` 3-way resolution-vs-contradiction gate, and `CATOS-20261226033513` live 512-vq hyperbolic `.holo` constellation + 1,024-bit Weyl bank + physical disk deletion Uhlmann fidelity + reusable wormhole + CLI/runtime integration
- [test_holo_v5_compass_harvest.py](tests/test_holo_v5_compass_harvest.py) — Phase-32 strict `-W error` tests (`5/5`, ZERO PyTorch, ZERO SciPy) for bare-metal QEMU `COMPASS_DREAM_RETRACE` (`retrace` 098 + `weft` 096), `redial` (092) joint single-world open-set gate (Python + QEMU), `phase_slabs` (101/102) signed half-plane polytope repair guard + `chisel` (095) uphill shear escape + `mica` (071) EigenCore coupled gauge, `PRIMONSWARM-20261226042409` strict two-sided interval certification gate + `overtone` (088) dyadic-vs-odd-3 breaker, and `holo compass-harvest` CLI + runtime integration
- [test_holo_v5_compass_os.py](tests/test_holo_v5_compass_os.py) — Phase-29 strict `-W error` tests (`5/5`) for Unified Compass OS: bare-metal QEMU `DRMR` Catalytic Dreamer (`0`-bit parity, in-place `k`-step rollback/replay, `#PF`, `SKIP_UNCOMPUTE`, Ed25519 tamper kill), `Q16` Compass multi-LoRA `.holo` GRH plate + SPC retrieval + 50% physical plate cut, 1D quantile-warped zero-label Auto-OOF Kauri (`CB = 154/256`, `389/512`) + local-tangent falsifier + zero-anchor alien alignment (`16/16` in 1 Q34 trial), real `rivals.md` `Tree 11 / Mesh 12 / Full 13` (`417/1536`, `24/24` recursive, strict depth `3..5`, knockouts), and `holo compass-os` CLI + `EigenBuddyRuntimeV5` zero-PyTorch integration
- [test_holo_v5_compass_primon.py](tests/test_holo_v5_compass_primon.py) — Phase-26 strict `-W error` tests (`4/4`) for Maple zero-label calibration + Law III synergy + causal controls, zero-float `Q16` Compass Epistemic Kernel (`EigenBuddyRuntimeV5` + bare-metal QEMU `0`-bit parity across `12` cases), Primon `outside_inventory` + `PMCM` + `ED25` Commit-Before-Challenge live on bare-metal QEMU (honest/cheating/tampered), and `holo compass-primon` CLI
- [test_holo_v5_container.py](tests/test_holo_v5_container.py) — Unified HFS5 container, 11-section tamper rejection, 4K zero-copy mmap, generation DAG and cross-format migration checks
- [test_holo_v5_infinity_pillars.py](tests/test_holo_v5_infinity_pillars.py) — Phase-8 Infinity HFS5 tests: NEO verified extent handoff, CatOS space-safe QEMU, O(1)-RAM local/HTTP-Range constellations, multi-file erasure shards, superposed holographic adapter banks, Merkle-diff SPC auto-sync, conditional KV-cache, Ed25519 proof-carrying envelopes and CR0.WP hardware-paged QEMU RPC tape machine
- [test_holo_v5_optics_and_shannon.py](tests/test_holo_v5_optics_and_shannon.py) — Phase-6 true complex holography, cut-in-half reconstruction, odd quadrature sign, erasure shards, progressive bitwise-exact Shannon aperture, Dimensional Shannon / Dual-Regime entropy laws, QEMU phase-conjugate catalysis and optical bench checks
- [test_holo_v5_spc_and_conditional.py](tests/test_holo_v5_spc_and_conditional.py) — Phase-7 native SPC H(X|S) codebook, fail-closed E_CODEBOOK_MISMATCH handshake, conditional weight delta cartridges (all 4 modes, ECR=1.0), conditional holographic plates, EH-04 three-regime conditional entropy and CLI end-to-end checks
- [test_holo_v5_super_pillars.py](tests/test_holo_v5_super_pillars.py) — Phase-5 Super-HFS5 tests: paged delta weights, DAG merge, Zstd, zero-JSON binary CSR+SimHash index, live bare-metal QEMU cartridge, safetensors/GGUF packers, AVX2 oracle parity and X-Ray/doctor CLI
- [test_holo_v5_synergy_and_deploy.py](tests/test_holo_v5_synergy_and_deploy.py) — Phase-12 `T5+T10` catalytic secret-sharing O-information duality & adaptive falsifier, `21/21` real archived Primon L-function Mobius cube + bare-metal QEMU mod-257, CAT(0) `merge-adapters`, X-Ray/doctor ACG gauges and `EigenBuddyHoloAdapterBankV5` checks
- [test_holo_v5_system_compounding.py](tests/test_holo_v5_system_compounding.py) — Phase-15 live `board-brief`, zero-PyTorch `eigen_buddy.core` hygiene, ATG Vol I Smith-Normal-Form height & four-point Plucker-abc / Ex 5.17 verifiers, CatOS v4.35 `0/31 + 4/110` minor autopsy & rank-1 `kappa_3` dichotomy, and unified `EigenBuddyRuntimeV5` checks
- [test_holo_v5_witness_compass.py](tests/test_holo_v5_witness_compass.py) — Phase-14 `m=2..6` `E_3` compass & exact Amari ladder, CatOS v4.34 `4/141` `Sym_5` vs `M_5` separation, `HoloWitnessCartridge` tamper/index API, Lean rational cert, live `EigenBuddy` CAT(0) basin loop, and fail-closed `closure-audit --strict` CLI checks
- [test_image_archive.py](tests/test_image_archive.py) — PCA path and round trip
- [test_inference_benchmark.py](tests/test_inference_benchmark.py) — Benchmark modes
- [test_memory_hierarchy.py](tests/test_memory_hierarchy.py) — Memory hierarchy
- [test_packed_wormhole.py](tests/test_packed_wormhole.py) — Packed factor round trip and malformed record checks
- [test_patcher.py](tests/test_patcher.py) — Compressed benchmark alias, same as analysis/bench_safe.py
- [test_phase_validation.py](tests/test_phase_validation.py) — Model capture, causal controls, checkpoints and matched phase losses
- [test_phase_probes.py](tests/test_phase_probes.py) — Frame extraction, real continuation and four freshness comparisons
- [test_ravq_paths.py](tests/test_ravq_paths.py) — Explicit image input and distinct archive destinations
- [test_sweep_outputs.py](tests/test_sweep_outputs.py) — Sweep scores, metadata and overwrite protection
- [test_wormhole_reconstruction.py](tests/test_wormhole_reconstruction.py) — MERA reconstruction

## Weight formats and tools · `weights`

- [MANIFEST.md](weights/MANIFEST.md) — Historical import manifest
- [README.md](weights/README.md) — Reader and writer map

## Inputs and location records · `weights/config`

- [corpus.txt](weights/config/corpus.txt) — Corpus
- [corpus_anchors.txt](weights/config/corpus_anchors.txt) — Anchors
- [heldout.txt](weights/config/heldout.txt) — Evaluation text
- [paths.json](weights/config/paths.json) — External model locations, historical snapshot

## Design and research records · `weights/docs`

- [CODEX_DECISION_WORKING_MODEL.md](weights/docs/CODEX_DECISION_WORKING_MODEL.md) — Working assumptions
- [LAB_HISTORY.md](weights/docs/LAB_HISTORY.md) — Lab history
- [QWEN_ARCHITECTURE_REFERENCE.md](weights/docs/QWEN_ARCHITECTURE_REFERENCE.md) — Qwen reference

## Shared weight contracts · `weights/lib`

- [distillation.py](weights/lib/distillation.py) — Shared randomized SVD, model locations and independent writer outputs
- [gemma.py](weights/lib/gemma.py) — Shared 4-bit loading, aligned projections, generation scoring and new reports
- [holo_linear_spec.py](weights/lib/holo_linear_spec.py) — Factor orientation
- [holo_receipt.py](weights/lib/holo_receipt.py) — Provenance receipts
- [load_holo_v2.py](weights/lib/load_holo_v2.py) — Shared int8 factors reader

## Retired CAT_CAS copies · `weights/native`

- [CANONICAL_POINTERS.json](weights/native/CANONICAL_POINTERS.json) — Source paths and hashes
- [DEDUPE_REPORT.md](weights/native/DEDUPE_REPORT.md) — Verification procedure

## Factor writers and summaries · `weights/pipeline/01_distill`

- [distill_0_5b_holo.py](weights/pipeline/01_distill/distill_0_5b_holo.py) — Single-file 0.5B
- [distill_27b_holo.py](weights/pipeline/01_distill/distill_27b_holo.py) — 27B streaming
- [distill_catalytic.py](weights/pipeline/01_distill/distill_catalytic.py) — Caching variant
- [distill_deepseek_flash.py](weights/pipeline/01_distill/distill_deepseek_flash.py) — DeepSeek modular
- [distill_deepseek_flash_2.py](weights/pipeline/01_distill/distill_deepseek_flash_2.py) — DeepSeek shared int8
- [distill_flash.py](weights/pipeline/01_distill/distill_flash.py) — Randomized SVD
- [distill_gguf_catalytic.py](weights/pipeline/01_distill/distill_gguf_catalytic.py) — GGUF cache
- [distill_gguf_mtp.py](weights/pipeline/01_distill/distill_gguf_mtp.py) — GGUF multi-token prediction
- [distill_qwen.py](weights/pipeline/01_distill/distill_qwen.py) — Phase summary only
- [holographic_cybernetic_engine.py](weights/pipeline/01_distill/holographic_cybernetic_engine.py) — 0.5B engine
- [run_distill.py](weights/pipeline/01_distill/run_distill.py) — Indexed Qwen factors
- [test_gguf_fast_distill.py](weights/pipeline/01_distill/test_gguf_fast_distill.py) — GGUF speed probe

## MERA, DeepSeek and layer experiments · `weights/pipeline/02_wormhole`

- [10_cavity_sieve.py](weights/pipeline/02_wormhole/10_cavity_sieve.py) — Mask sieve
- [11_tuneable_wormhole.py](weights/pipeline/02_wormhole/11_tuneable_wormhole.py) — Factor tuning
- [12_memory_hierarchy.py](weights/pipeline/02_wormhole/12_memory_hierarchy.py) — Memory hierarchy
- [13_patch_model.py](weights/pipeline/02_wormhole/13_patch_model.py) — Local checkpoint patching
- [14_self_contained.py](weights/pipeline/02_wormhole/14_self_contained.py) — Self-contained builder
- [15_temporal_calibration.py](weights/pipeline/02_wormhole/15_temporal_calibration.py) — Teacher calibration
- [16_auto_tune.py](weights/pipeline/02_wormhole/16_auto_tune.py) — Correction tape codec
- [17_pan_temporal_wormhole.py](weights/pipeline/02_wormhole/17_pan_temporal_wormhole.py) — Cross-time experiment
- [18_swarm_tape_comm.py](weights/pipeline/02_wormhole/18_swarm_tape_comm.py) — Swarm tape
- [19_er_epr_verify.py](weights/pipeline/02_wormhole/19_er_epr_verify.py) — ER/EPR probe
- [1_cross_layer_mera.py](weights/pipeline/02_wormhole/1_cross_layer_mera.py) — Cross-layer prototype
- [20_tuneable_holo_model.py](weights/pipeline/02_wormhole/20_tuneable_holo_model.py) — Independent teacher fit
- [21_goe_validate.py](weights/pipeline/02_wormhole/21_goe_validate.py) — GOE diagnostic
- [22_living_formula_predict.py](weights/pipeline/02_wormhole/22_living_formula_predict.py) — Quality predictor
- [23_wormhole_cassette_bridge.py](weights/pipeline/02_wormhole/23_wormhole_cassette_bridge.py) — Cassette integration
- [24_wormhole_alignment_key.py](weights/pipeline/02_wormhole/24_wormhole_alignment_key.py) — Alignment bridge
- [25_gguf_patcher.py](weights/pipeline/02_wormhole/25_gguf_patcher.py) — GGUF patcher
- [2_subspace_overlap.py](weights/pipeline/02_wormhole/2_subspace_overlap.py) — Subspace overlap
- [3_phase_differential.py](weights/pipeline/02_wormhole/3_phase_differential.py) — Phase difference
- [4_wormhole_compress.py](weights/pipeline/02_wormhole/4_wormhole_compress.py) — Wormhole experiment
- [5_wormhole_compressor.py](weights/pipeline/02_wormhole/5_wormhole_compressor.py) — Layer compressor
- [6_wormhole_decoder.py](weights/pipeline/02_wormhole/6_wormhole_decoder.py) — Layer decoder
- [7_modular_compress.py](weights/pipeline/02_wormhole/7_modular_compress.py) — Module compressor
- [8_modular_decoder.py](weights/pipeline/02_wormhole/8_modular_decoder.py) — Module decoder
- [9_catalytic_graph_loader.py](weights/pipeline/02_wormhole/9_catalytic_graph_loader.py) — Graph loader
- [PUSHED_REPORT_AUTOTUNE.md](weights/pipeline/02_wormhole/PUSHED_REPORT_AUTOTUNE.md) — Autotune results
- [REPORT.md](weights/pipeline/02_wormhole/REPORT.md) — Earlier wormhole results
- [_catalytic_offload.py](weights/pipeline/02_wormhole/_catalytic_offload.py) — Offload engine
- [_check_svh.py](weights/pipeline/02_wormhole/_check_svh.py) — Shared factor checks
- [_debug_mtp.py](weights/pipeline/02_wormhole/_debug_mtp.py) — MTP inspection
- [_deepseek_weights.py](weights/pipeline/02_wormhole/_deepseek_weights.py) — Shared DeepSeek tensor I/O
- [_ds_integrated.py](weights/pipeline/02_wormhole/_ds_integrated.py) — Expert-zero cavity
- [_ds_wormhole.py](weights/pipeline/02_wormhole/_ds_wormhole.py) — Expert-zero rotations
- [_extract_aux.py](weights/pipeline/02_wormhole/_extract_aux.py) — Auxiliary extraction owner
- [_infinity_engine.py](weights/pipeline/02_wormhole/_infinity_engine.py) — Selective expert loading
- [_k_sweep.py](weights/pipeline/02_wormhole/_k_sweep.py) — DeepSeek rank sweep, one SVD per distinct expert matrix
- [_paths.py](weights/pipeline/02_wormhole/_paths.py) — Model path resolution
- [_pre_extract_ffn.py](weights/pipeline/02_wormhole/_pre_extract_ffn.py) — Shared FFN extraction owner
- [_r_diag.py](weights/pipeline/02_wormhole/_r_diag.py) — Rotation diagnostics
- [_residual_correct.py](weights/pipeline/02_wormhole/_residual_correct.py) — Expert residual owner
- [_shard_experts.py](weights/pipeline/02_wormhole/_shard_experts.py) — Expert shard builder
- [_tape_engine.py](weights/pipeline/02_wormhole/_tape_engine.py) — Tape engine
- [_test_keys.py](weights/pipeline/02_wormhole/_test_keys.py) — Key inspection
- [_unified.py](weights/pipeline/02_wormhole/_unified.py) — Unified engine
- [_verify_fidelity.py](weights/pipeline/02_wormhole/_verify_fidelity.py) — Reconstruction fidelity
- [_wormhole_loader.py](weights/pipeline/02_wormhole/_wormhole_loader.py) — Numbered MERA reader
- [_wormhole_v2_patcher.py](weights/pipeline/02_wormhole/_wormhole_v2_patcher.py) — V2 patcher
- [run_wormhole.py](weights/pipeline/02_wormhole/run_wormhole.py) — Packed wormhole_v1 writer and CPU decoder

## Projection and adapter experiments · `weights/pipeline/03_adapter`

- [README.md](weights/pipeline/03_adapter/README.md) — Current Eigen commands
- [REPORT.md](weights/pipeline/03_adapter/REPORT.md) — Adapter report
- [REPORT_DIAGNOSTICS.md](weights/pipeline/03_adapter/REPORT_DIAGNOSTICS.md) — Diagnostics report
- [TRAIN_REPORT.md](weights/pipeline/03_adapter/TRAIN_REPORT.md) — Training report
- [activation_compress.py](weights/pipeline/03_adapter/activation_compress.py) — Activation profiling
- [complex_gpt2_compress.py](weights/pipeline/03_adapter/complex_gpt2_compress.py) — GPT-2 phase experiment
- [compress_and_finetune.py](weights/pipeline/03_adapter/compress_and_finetune.py) — Checkpoint preparation and optional LoRA
- [compressed_inference.py](weights/pipeline/03_adapter/compressed_inference.py) — Projection wrapper
- [eigen_attention.py](weights/pipeline/03_adapter/eigen_attention.py) — Attention in projected coordinates
- [eigen_gpt2.py](weights/pipeline/03_adapter/eigen_gpt2.py) — Projected GPT-2
- [flat_llm_adapter.py](weights/pipeline/03_adapter/flat_llm_adapter.py) — Compact residual projection, GPT-2 capture, attention and Gemma adapter dependency
- [gemma_complex_sweep.py](weights/pipeline/03_adapter/gemma_complex_sweep.py) — Gemma query sweep
- [gguf_backend.py](weights/pipeline/03_adapter/gguf_backend.py) — GGUF backend
- [run_eigen.py](weights/pipeline/03_adapter/run_eigen.py) — Eigen model archive CLI
- [spectral_compress.py](weights/pipeline/03_adapter/spectral_compress.py) — Spectral compressor
- [spectral_llm.py](weights/pipeline/03_adapter/spectral_llm.py) — Spectral model wrapper
- [task3_diagnostics.py](weights/pipeline/03_adapter/task3_diagnostics.py) — Task 3 diagnostics
- [train_adapter.py](weights/pipeline/03_adapter/train_adapter.py) — Adapter training

## Inference, calibration and controls · `weights/pipeline/04_inference`

- [b4_k_curve.py](weights/pipeline/04_inference/b4_k_curve.py) — MLP rank curve
- [b4c_sieve.py](weights/pipeline/04_inference/b4c_sieve.py) — Cavity sieve
- [b4c_sieve_checks.py](weights/pipeline/04_inference/b4c_sieve_checks.py) — Sieve controls
- [b5_coupled_modes.py](weights/pipeline/04_inference/b5_coupled_modes.py) — Coupled modes
- [b6_si_source.py](weights/pipeline/04_inference/b6_si_source.py) — Exact source probe
- [_phase_probe.py](weights/pipeline/04_inference/_phase_probe.py) — Local inputs, thin SVD frames, normalization and stage traversal for B7 and B8
- [b7_complex_fold.py](weights/pipeline/04_inference/b7_complex_fold.py) — Complex fold
- [b7_purify.py](weights/pipeline/04_inference/b7_purify.py) — Factorial controls
- [b7_refcheck.py](weights/pipeline/04_inference/b7_refcheck.py) — Reference comparison
- [b8_frame.py](weights/pipeline/04_inference/b8_frame.py) — Real-only framed replacement and real suffix control
- [b8_freshness.py](weights/pipeline/04_inference/b8_freshness.py) — Shared freshness comparisons and original independent trajectories
- [b8_freshness2.py](weights/pipeline/04_inference/b8_freshness2.py) — Oracle identity and real suffix checks
- [b8_freshness3.py](weights/pipeline/04_inference/b8_freshness3.py) — Same-token gauge identity and historical suffix diagnostic
- [b8_freshness4.py](weights/pipeline/04_inference/b8_freshness4.py) — Local gauge comparison with cyclic donors and uniform random phases
- [b8_transport.py](weights/pipeline/04_inference/b8_transport.py) — Historical additive transport and shared exact prefix
- [b8min_transport.py](weights/pipeline/04_inference/b8min_transport.py) — SU(2) coupling with student amplitudes and preserved complement
- [eval_corrected.py](weights/pipeline/04_inference/eval_corrected.py) — Corrected evaluation
- [moe1_geometry.py](weights/pipeline/04_inference/moe1_geometry.py) — Expert geometry
- [moe2_anomaly_audit.py](weights/pipeline/04_inference/moe2_anomaly_audit.py) — Layer-zero anomaly
- [moe3_bf16_compare.py](weights/pipeline/04_inference/moe3_bf16_compare.py) — BF16 comparison
- [moe4_expert_axis.py](weights/pipeline/04_inference/moe4_expert_axis.py) — Expert-axis rank
- [moe5_replay_validate.py](weights/pipeline/04_inference/moe5_replay_validate.py) — Initial replay
- [moe6_replay_fixed.py](weights/pipeline/04_inference/moe6_replay_fixed.py) — Corrected replay
- [moe7_kcurve.py](weights/pipeline/04_inference/moe7_kcurve.py) — Routed rank curve
- [moe8_audit.py](weights/pipeline/04_inference/moe8_audit.py) — Endpoint integrity
- [qwen35_gen.py](weights/pipeline/04_inference/qwen35_gen.py) — Qwen generation
- [qwen35_holo_engine.py](weights/pipeline/04_inference/qwen35_holo_engine.py) — Flat v1 Qwen engine
- [qwen35_phase_engine.py](weights/pipeline/04_inference/qwen35_phase_engine.py) — Phase engine
- [run_calibrate.py](weights/pipeline/04_inference/run_calibrate.py) — Analytic calibration
- [run_calibrate2.py](weights/pipeline/04_inference/run_calibrate2.py) — Activation-aware calibration

## Gemma validation · `weights/pipeline/05_validate/gemma`

- [FINAL_REPORT.md](weights/pipeline/05_validate/gemma/FINAL_REPORT.md) — Study results
- [GAMMA_REPORT.md](weights/pipeline/05_validate/gemma/GAMMA_REPORT.md) — Gamma measurements
- [calibrate_gemma.py](weights/pipeline/05_validate/gemma/calibrate_gemma.py) — Calibration
- [step3_validate.py](weights/pipeline/05_validate/gemma/step3_validate.py) — Step 3 validation

## Phase probes · `weights/pipeline/05_validate/phase`

- [PHASE_REPORT.md](weights/pipeline/05_validate/phase/PHASE_REPORT.md) — Phase report
- [gpt2_generation.py](weights/pipeline/05_validate/phase/gpt2_generation.py) — Score held-out tokens and generate text with compressed K/V caches
- [task1_plv.py](weights/pipeline/05_validate/phase/task1_plv.py) — Prompt-local analytic phases and phase-locking matrix
- [task2_dispersion.py](weights/pipeline/05_validate/phase/task2_dispersion.py) — Causal dispersion, lag correlations and independent calibration
- [tasks_345.py](weights/pipeline/05_validate/phase/tasks_345.py) — Run all five GPT-2 phase checks, including matched loss and capacity tests

## Historical spectral reports · `weights/pipeline/05_validate/results`

- [REPORT_COMPRESSION_BARRIER.md](weights/pipeline/05_validate/results/REPORT_COMPRESSION_BARRIER.md) — Compression limit
- [REPORT_SPECTRAL_COMPRESSION.md](weights/pipeline/05_validate/results/REPORT_SPECTRAL_COMPRESSION.md) — Spectral compression

## Rank sweeps · `weights/pipeline/05_validate/sweeps`

- [sweep.py](weights/pipeline/05_validate/sweeps/sweep.py) — Sweep driver
