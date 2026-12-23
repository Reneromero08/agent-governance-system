# Neon Frontier Aids for Compass, EIGEN_BUDDY, and Geometry of Knowability

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B aperture_widening/widen_aperture.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 non-interfering infrastructure, blind challenge suite, and independent verification for live Compass and Knowability lanes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone frontier aids and independent verifiers outside live experiment directories

## Active Architecture Blueprint & Verified Runtime: CatOS Knowability Runtime (CKR v2)

- **[CATOS_KNOWABILITY_RUNTIME_DESIGN.md](neo_catalytic_bridge/CATOS_KNOWABILITY_RUNTIME_DESIGN.md)** — Canonical `CKR v2` master blueprint & verified Waves 61–65 ledger (`0% GPU`, zero-AVX `plugin_ckr_sched.so`, `.holo` v4 `HFS4`, real `FORMALGEN`, AST-sandboxed executable Tenant-5 bank, and passive-logged universal `EigenBuddy` radar). Preserves frozen CatOS v3.1 (`HFS3`) white-box GPU KV specs as an optional future backend; Compass & Primon remain independent.
- **[Eigen Buddy v2 Architecture & Comparison](../../../../../EIGEN_HOLO/eigen_buddy/ARCHITECTURE.md)** — Plain-English technical synthesis of `CatalyticCoreV2` + `NativeEigenCoreV2`, mechanical comparison vs. `Real-MLP`, `GRU`, `ResMLP`, and `Real-Valued Reversible Feistel/NICE`, and the consolidated Waves 63–65 stateless vs. `S_clean = 0` catalytic dirty-tape evidence.
- **Live `0% GPU` Verification Runners:** [Waves 61–63 Master](neo_catalytic_bridge/run_wave61_63_ckr_v2_master.py) ([JSON](neo_catalytic_bridge/wave61_63_ckr_v2_results.json)) · [Wave 64 Breakthrough Suite](neo_catalytic_bridge/run_wave64_breakthrough_suite.py) ([JSON](neo_catalytic_bridge/wave64_breakthrough_results.json)) · [Wave 65 Frontier Suite](neo_catalytic_bridge/run_wave65_frontier_suite.py) ([JSON](neo_catalytic_bridge/wave65_frontier_results.json)).

## Find a CatOS result

Start with the version that produced the measurement. The paired trials
and summary for that version share a `plan_sha256`. The follow-up audits
change the comparison, so cite them separately.

| Measurement | Original record | Follow-up |
| --- | --- | --- |
| [V28 · Full VRAM](v28_catos_v1_full_vram/README.md) | [Gate](v28_catos_v1_full_vram/catos_core/python/v28_catos_gate_suite.py) · [Pairs](v28_catos_v1_full_vram/catos_v28_pairs.json) · [Results](v28_catos_v1_full_vram/catos_v28_results.json) | [54A · Qwen 7B memory limit](neo_catalytic_bridge/compass_wave54a_v28_redteam_and_fair_qwen7b_oom_results.json) |
| [V29 · Self-catalytic attention](v29_catos_v1_1_self_catalytic/README.md) | [Gate](v29_catos_v1_1_self_catalytic/catos_core/python/v29_catos_gate_suite.py) · [Pairs](v29_catos_v1_1_self_catalytic/catos_v29_pairs.json) · [Results](v29_catos_v1_1_self_catalytic/catos_v29_results.json) | [55A · Asynchronous PCIe comparison and 28-layer run](neo_catalytic_bridge/wave55a_v29_async_and_28layer_selfcat_results.json) |

For the NEO bridge, follow the [driver](neo_catalytic_bridge/run_neo_catalytic_bridge.py)
to its [results](neo_catalytic_bridge/neo_catalytic_bridge_results.json),
[bank sweep](neo_catalytic_bridge/neo_multibank_sweep_results.json) and
[BF16 attention test](neo_catalytic_bridge/neo_bf16_k16_cat_attention_results.json).
For belief revision, compare [54B](neo_catalytic_bridge/wave54b_live_qwen_belief_revision_results.json)
with [55B’s attribution test](neo_catalytic_bridge/wave55b_true_persistent_belief_revision_results.json).

<details>
<summary>Trace the earlier systems by version</summary>

- **Execution** — [V17 frontier](v17_frontier/README.md) → [V18 live catalyst](v18_live_catalyst/README.md) → [V19 full catalytic](v19_full_catalytic/README.md) → [V20 server](v20_catalytic_server/README.md).
- **Compute** — [V21 hypercore](v21_unified_hypercore/README.md) → [V22 concurrent transformer](v22_gpu_concurrent_transformer/README.md) → [V23 kernel and library](v23_catkernel_libcatmem/README.md).
- **Operating system** — [V24 kernel](v24_catkernel_os_v2/README.md) → [V25 runtime](v25_catmem_os_runtime_8gb/README.md) → [V26 cognitive OS](v26_cognitive_cat_os/README.md) → [V27 live Qwen](v27_live_qwen_cognitive_os/README.md).

</details>

## Compass tools and challenges

Other entry points include the [Knowability study records](knowability_bridge/study_records/README.md),
[phase tape driver](qemu_phase_tape/run_qemu_phase_tape.py),
[symmetry transport core](symmetry_transport/symmetry_core.py) and
[round five challenge](blind_bridge_suite_v5/README.md).

Six standalone, zero-interference modules built to unblock open bottlenecks across `self_expanding_compass` (`01a267bf`), `automorphic_instruments` / `geometry_of_knowability` (`01a2692a`), and the Wall 3/4 audit follow-ups:

1. **[aperture_widening/](aperture_widening/widen_aperture.py)** (`widen_aperture.py`, `Widening.lean`, `LockedColumns.lean`, `locked_column_archive_check.py`, JSON results)
   - Exact zero-residual block widening (`d=16, H=4 -> d=24, H=6` and `d=32, H=8`, preserving `dh=4`, `scale=0.5`, and all 1,325 `revision.holo` targets to `6.66e-16`), lifting the intrinsic rank ceiling from `1,792` (`467` headroom) to **`4,224`** (`2,899` headroom, 6.2x expansion).
   - **Zero-replay locked-column proof (`LockedColumns.lean`, `locked_column_archive_check.py`, answering `COMPASS-20261214035321`):** Lean 4.35.0 kernel-verified arbitrary-dimension and `L`-layer stack preservation (`widen_aperture.py` pin untouched), writing `600/600` exact base-4 digits in `0.328 s` with `0` legacy replay examples and **`0.00e+00` max drift** across `2,304` unseen legacy prompts spanning all 18 views.
2. **[blind_bridge_suite/](blind_bridge_suite/verify_suite.py)** (`suite.py`, `verify_suite.py`, `blind_suite_manifest.json`)
   - Round-1 24-task non-binary blind challenge (`18` solvable + `6` impossible; Compass cleared `18/18` in 36 readings, `COMPASS-20261214034825`).
3. **[blind_bridge_suite_v2/](blind_bridge_suite_v2/verify_suite_v2.py)** (`suite_v2.py`, `verify_suite_v2.py`, `blind_v2_manifest.json`)
   - Round-2 36-task suppressed-triple paid-coupling challenge (`150/228` entropy vs `152/228` Compass revised search vs `184/228` 4-probe non-adaptive fixed decode found in `COMPASS-20261214041523`).
4. **[blind_bridge_suite_v3/](blind_bridge_suite_v3/verify_suite_v3.py)** (`suite_v3.py`, `verify_suite_v3.py`, `blind_v3_manifest.json`)
   - Round-3 36-task sequential-adaptive challenge (`binary_group_testing_n64_d2`, `sequential_pointer_chain_4hop`, `adaptive_commutator_tree_3hop`) closing v2's 4-probe non-adaptive decode escape: `nonadaptive_best_decoder = 3/30 (10.0%)` vs `exact_adaptive_planner = 30/30 (100.0%)` + `6/6` refusals (`36/36` SHA-256 restored).
5. **[knowability_bridge/](knowability_bridge/independent_crosscheck_228_229.py)** (`independent_crosscheck_228_229.py`, `bianchi_elliptic_reference.py`, `complementary_and_2probe.py`, `band230_mpmath_bessel_crosscheck.py`, `band230_product_and_drift_audit.py`, `band231_232_mpmath_audit.py`, `summary_facet_audit.py`, JSON results)
   - **Independent zero-`flint` `mpmath` audits (Band 228, 229, 230, 231, and 232):** verifies Band 228 (`4.41e-16`; `190/190`), Band 229 (`8.94e-9`; 7-site `design=neon`), Band 230 Picard waves (`18/18`, `max_diff = 1.232e-6`) + 48-product panel (`144/144`, `47/48` signs, index-21 abstain, 4-height linear-drift cancelation `0` wrong signs), **Band 231** (`144/144` targets, Euler vs lattice `5.14e-7`/`5.88e-7`, confirms `±0.1%` drift `four=1/144, neon=85/144, compact=144/144, wide=144/144`), and **Band 232** (`144/144` targets, all 4 angular band caps `N=72,92,396,1372` pass `144/144` vs `48/144` reversed control).
   - **`B_4` 2-probe invariance & summary-operation facet audit (`summary_facet_audit.py`, answering `COMPASS-20261214034051`):** truncating replies to only queried ports `(r[0], r[1])` (`S06`) breaks `u - v <= 3w` on `64/384` probes (`max_excess = +1/2`) while keeping `0/384` support violations; same-sign `(k,0)+(k,k)` pooling escapes to `(3/4, 0, 0)` with zero opposite-sign errors (`13/13` SHA-256 restored).
6. **[wall_followups/](wall_followups/wall4_loadbearing_hard_regime.py)** (`wall4_multi_instance_v0.py`, `wall4_native_hard_regime.py`, `wall4_loadbearing_hard_regime.py`, `wall3_t4_nonlinear_catalysis_killcheck.py`, `wall3_t4_exact_reversible_solver.py`, JSON results)
   - **Harder-regime native C/AVX2 Wall 4 sweeps:** `2dfb3b22` receipt (`9-0` shutout across 80 pairs, `p = 0.0039`, `12/16` vs `5/16` at `p_0=0.210`) PLUS independent **`4277b8cf` load-bearing `Z / 2^32 Z` tape receipt** (`37f525d9...`, answering `COMPASS-20261214043212`: **`7-0` shutout across 80 pairs, `p = 0.0156`**, `10/16` vs `5/16` at `p_0=0.210`, `160/160` SHA-256 restored, `--corrupt-tape` fails at `330` unsat / `restored=False` and `--skip-uncompute` fails at `47` unsat / `restored=False`).
   - **`C-Wall 3` exact reversible `t=4` settlement (`wall3_t4_exact_reversible_solver.py`):** direct-Boolean CaDiCaL proof (`3.45 s`) establishing **`64/64`-verified strict reversible 1-clean-bit adaptive `t=4` catalysis on `(3d+1c, AND_3)`** (tightening oblivious `t=5=2^{s-k}+1` to the exact conservation line `t=4=2^{s-k}`).

carrier: catalytic_tape
geometry: widened complex attention manifolds, non-binary probe spaces, Gaussian Euler products, and B_4 confidence polytopes
tape-native loop: borrow, disturb, measure, invert, verify SHA-256 restoration and compare controls
repro: python -B blind_bridge_suite/verify_suite.py
hardware dependency: none
