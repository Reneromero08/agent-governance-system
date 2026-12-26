# QCH (`QCAT_HOLO`) Sub-Lab Roadmap

**Sub-Lab:** `THOUGHT/LAB/QCAT_HOLO/` (short name: **QCH**)  
**Updated:** 2026-12-26 (UTC)  
**Broadcast Card:** [CATOS-20261226043455.md](../_refactor/handoffs/CATOS-20261226043455.md)

**First priority is shared computational infrastructure.** Can a program generate
geometry whose consistency determines the answer, let an observer extract just
that answer, and return every borrowed bit exactly?

Use the coupled two-tape machine from **C-Wall 2** as the first exact test
and **`.holo`** as the first engineering application. Measure each independently.
A useful storage result can stand even if the workspace question stays open.

Research-Gate: diagnostic roadmap and prior evidence only. No new performance claim, authorization to tune or change to frozen peer runs.

---

## P0 — Shared computational infrastructure

### 📌 Experiment 25b · KBQA · Reversible observer and borrowed state

- [x] 📌 **KBQA · P0 Experiment 25b · [An exactly returned tape changed the answer](exp25b_observer/README.md).** [Goal](exp25b_observer/GOAL.md) · [Frozen test](../_research/gates/qch-observer/001.plan.json) · [Board](../_refactor/handoffs/KBQA-20261226104625.md) · [Decision](../_research/gates/qch-observer/001.result.json). Nested EigenBuddy answered 6 or 2 on one fixed question. Both returns were byte exact. A separate nonzero comparison reproduced five cases including this one. The coherent control distinguishes answer independence, restoration with a reference and record erasure. Universal independence failed for the software observer. Local tuning stopped.

### 📌 Experiment 32 · KBQA · Recovery from surviving registers

- [x] 📌 **KBQA · P0 Experiment 32 · `32_traversable_wormhole` · [Recovery replayed](q57_recovery/exp32/README.md).** [Goal](q57_recovery/exp32/GOAL.md) · [Interactive diary](q57_recovery/exp32/explorer.html) · [Board](../_refactor/handoffs/KBQA-20261226084407.md) · [Maximum fidelity correction](q57_recovery/exp32/MARGINAL.md). Bob retained only X in the original. One added coupling and a basis change before loss made exact recovery possible. The three-qubit receiver worked on 32 new codes. Ordinary compression matched it and the timing gate stopped local tuning.

### 📌 P0 FormalGen · KBQA · Recovery certificates

- [x] 📌 **KBQA · [P0 recovery certificates verified](../FORMALGEN/RECOVERY.md).** [Four Lean results](../FORMALGEN/formalgen/recovery_catalogue.json) · [Nine decisions](../FORMALGEN/recovery_receipt.json) · [Board](../_refactor/handoffs/KBQA-20261226090512.md). FormalGen now separates attainable Bell overlap, a working survivor-only program and an explicit resource budget. The sequential bound concerns retained support. The Experiment 32 timing stop stands.

### 📌 P0 FormalGen · Safe forgetting

- [x] 📌 **KBQA** · [Safe forgetting and interruption repair](../FORMALGEN/OBLIGATIONS.md) (P0), Compass survival and decoder optimality (P1). [34 kernel-checked theorems](../FORMALGEN/obligation_verification.json) · [Finite cut](../FORMALGEN/forgetting_receipt.json) · [Board](../_refactor/handoffs/KBQA-20261226092529.md).

### 📌 Wave 13 · KBQA · QCH theorem library and blind transfer in FormalGen

- [x] 📌 **KBQA · library integrated and trial replayed.** [Persistent goal](wave13_transfer/GOAL.md)
  · [Coordination card for CatOS](../_refactor/handoffs/KBQA-20261226073630.md)
  · [FormalGen library](../FORMALGEN/README.md#qch-theorem-library)
  · [Trial and full cost](wave13_transfer/README.md)
  · [Board result](../_refactor/handoffs/KBQA-20261226075436.md).
  The 140 named results and 140 supporting public theorems are searchable.
  The selected rule gave 121 correct calls and seven abstentions. Direct
  methods matched every call. Cycle lacked a positive case. Keep the
  library and stop tuning this prediction rule.

- [x] **`ADELIC_GEOMETRY` Beyond-SSA Holographic Entropy Cone:** Completed in Wave 9 (`wave9_entropy_cone/`): proved Monogamy of Mutual Information (`MMI`, `I_3 <= 0`) and the 5-party `BNOSW` cyclic holographic entropy cone in pure zero-Mathlib Lean `4.37.1` (`10/10`, reaching `120/120` cumulative) and live exact quantum tests (`[[5,1,3]]`, `17q` `2D` MERA `16/16`, `SYK-4` vs `SYK-2`, `512`-vq Haar stack vs GHZ / Classical QD / W-state) + sealed `qch05_holographic_entropy_cone_mmi` in FormalGen.
- [x] **`FORMALGEN` Executable Mechanism Registration (`formalgen_mechanisms/`):** Registered `7` closed-form rational QCH mechanisms (`qch01`..`qch07`, zero edits to `FORMALGEN/` core), sealed via `certify_mechanism_with_evidence(...)` to live Wave 7..11 receipts (`36/36` numerical checks), passing `FORMALGEN/cli.py audit --strict --verify-lean` (`7/7` chained, `0` isolated, `7/7` verified seals, `6/6` upstream resolved) and lighting up the 8-mechanism cross-lab Lean-4.37.1-verified chain `cat_cas_eh04 -> q25_sigma -> q07_multiscale -> qch01 -> qch02 -> qch05 -> qch06 -> qch07`.

### Original five milestones

Build one end-to-end example through all five milestones before expanding to
new applications. Start the cost ledger with the first compiler call. The
checkboxes track working, replayable capabilities. Report any advantage over
direct computation as a separate verdict.

**Original five milestones verified 2026-12-26.** [Run the complete service](p0/ACCOUNTING.md#run-it-from-the-lab-root)
or open the [five milestone reports](p0/GOAL.md). The coupled test and
two fresh programs passed 13,256 block checks across two questions.
The active loan returned exactly. Direct execution won on cost. The
current verifier still stores both rows, so C-Wall 2 remains open.

- [x] **1. Geometry compiler.** Given a transition program, read-only input and
  step limit `T`, generate time blocks and their connections on demand. Derive
  which write supplies each read as the heads move. Reject supplied traces,
  routing tables and precomputed answers. Check the generated connections
  against an independent execution available only to the evaluator.
- [x] **2. Global history generator.** Use those blocks to construct a
  distribution over candidate histories. Enforce controller continuity,
  head motion and read/write consistency across block boundaries. Measure
  the probability assigned to valid histories *before* filtering and check
  the answer they encode. Keep the [signed verifier](../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_STREAM.md)
  as a separate component so its cost and the cost of producing candidates
  are visible.
- [x] **3. Observer compiler.** Give Compass a requested observable and the
  permitted probes. Seek the smallest set of distinctions that preserves the
  answer under every allowed continuation. For each proposed merge, prove
  equivalence or search for a continuation that separates the pair. Keep
  unresolved pairs separate. Compare two questions about the same execution
  and charge any reconstruction when the question arrives late. Claim
  minimality only with a matching lower bound.
- [x] **4. Catalytic runtime.** Run the compiled observation with an arbitrary
  borrowed tape. Return the answer independently of the initial loan and
  restore every borrowed bit on every exit, including failure. Exhaust all
  loans on small cases and require a general restoration argument for larger
  claims. Apply the [charter's reference and logical-state tests](CHARTER.md)
  to quantum implementations. Report numerical tolerances separately from
  exact restoration.
- [x] **5. Resource accounting.** Produce a replayable ledger for QCH and the
  strongest direct implementation under the same input, query and resource
  rules. Record peak simultaneous clean and borrowed bits, control and
  recursion, indices, precision, read-only tables, input rereads and total
  time. Include compilation, preparation, contraction, retries, observation,
  verification and restoration. Expose any cached work and its build cost.

### First integration test — generate a computation from its program

1. **Replay the known failure.** The [coupled two-tape test](../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_HARMONICS.md)
   recovered all 19 full outputs. Severing the link to earlier writes still
   left one apparent solution on every input, with **14 wrong outputs**.
   Keep this as a regression. Check the final controller, both tapes and
   reversal count alongside the requested bit. A unique solution can be wrong.
2. **Test an unseen computation.** Freeze fresh programs and inputs with
   data-dependent head motion. Give both implementations only the program,
   input, horizon and question. Keep the [reference harness](../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
   unchanged. Include a pair where changing an earlier write changes the
   answer and a matched change to an irrelevant write. Compare with direct
   simulation and any cheaper query-specific method, including classical
   parity where applicable. Give the baseline the same preprocessing rights.
3. **Separate capability from advantage.** Require correct answers and exact
   return on every required case. For a workspace win, require a preregistered
   reduction in peak total workspace at the same time cap with no additional
   borrowed bits. Stop on hidden history, failed controls or a missed useful
   effect. Keep the result even if direct execution wins.

For the [conditional tensor-tree bound](../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_HARMONICS.md),
track three quantities together. Measure the workspace `g` for generating one
entry including its wiring, the widest bond's index cost `log₂(χ+1)`, and
`b = −log₂ P(valid history)`. Zero valid mass fails immediately. Under the
linked uniformity, isometry and precision assumptions, the target is a bound
of `O(T^(1/2−ε))` on **all three** for a fixed `ε > 0`. A finite benchmark
cannot establish that bound or settle C-Wall 2.

---

## Completed work — Waves 1 through 6 and the early Wave 7 GR study

- [x] **Wave 1 (`wave1/`):** `QCSPACE > CSPACE` Pauli symplectic separation, Jonathan-Plenio Renyi cone, correlated `S_1` collapse, and `[[5,1,3]]` holographic logical-invariant catalyst (`10/10` zero-Mathlib Lean `4.37.1`).
- [x] **Wave 2 (`wave2/`):** Universal holographic catalytic area law (`C_cross = 2*S(A) - I(A:R)`), 6-tile `[[20,6]]` Star buried-`L_0` phase transition, 11q multi-bulk catalysis, and `UNI_HELIX` magic `M_2` separation (`10/10` Lean `4.37.1`).
- [x] **Wave 3 (`wave3/`):** Exact Gidney-Fowler magic catalysis over `Z[w]`, `T_e`-doped non-stabilizer `[[8,2]]` holography, curved-bulk Renyi-2 area law, and classical `O(2d)` real-orthogonal transfer (`10/10` Lean `4.37.1`).
- [x] **Wave 4 (`wave4/`):** Pure Haar-random non-stabilizer holography (zero stabilizers, Marchenko-Pastur `1 - beta/4`), `QCSPACE` unitary eigenvalue-conservation obstruction on `U_R` (`c + 1 >= 3*(b - 1)`), and Weyl-Heisenberg `Z_q` catalytic harmonics (`10/10` Lean `4.37.1`, [EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md](EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md)).
- [x] **Wave 5 (`wave5/`):** `512`-vq (`128` stacked `.holo` plates, `2^512` Hilbert space in `2.6 MB`) Haar hyperbolic tensor network exact Uhlmann recovery, `1,024`-bit zero-bond-growth Weyl harmonics, live `10`-Majorana `SYK-4` traversable wormhole (`3.162x` `+g/-g` size-winding), and reusable wormhole `[X_L^a, [X_R^c, U_g]]` (`10/10` Lean `4.37.1`; production Wave 5 integration live via [NEON-20261226041500.md](../_refactor/handoffs/NEON-20261226041500.md)).
- [x] **Wave 6 (`wave6/`):** True `17q` periodic `2D` Hyperbolic MERA (`3.996x` seam lift, AdS/CFT `R^2 = 0.97941`, `0.0` drift `32`-bit harmonics), live on-disk `.holo` v5 `os.unlink()` showdown (`258.5x` lower neural MSE at smaller disk size + white-noise control), and live `EigenBuddyV4` `SpeculativeTapeSession` (`0.0` `SHA-256` rollback) + `core/phase.py` harmonic bus (`10/10` Lean `4.37.1`; `60/60` QCH / `90/90` cumulative; [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md)).
- [x] **Wave 7 (`wave7_gr/`, `GR_DERIVATION` vNext):** Re-grounded [GR_DERIVATION.md](../FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md) on live `17q` `2D` MERA (`FGHMV` First Law `dS/dK = 0.99914`, `0.9994` quadratic relative-entropy stability, `0.0` Gauss law), `10`-Majorana `SYK-4` (Jacobson Clausius `0.999973`..`0.999882`, exact GSL `1e-15`, `12.7x` chaotic vs `SYK-2`), exact LP Ollivier-Ricci null-sphere audit (raw trace `-0.8966` vs `-0.2146` certified, `10.26x` Ricci spread, partial-`r` sphere trap exposed!), real on-disk `.holo` v5 strict out-of-sample `G_eff` holdout `R^2 = 0.9915` vs `0.6180` noise, and `10/10` pure zero-Mathlib Lean `4.37.1` theorems reaching **`100/100` cumulative** ([GR_DERIVATION_VNEXT_REPORT.md](wave7_gr/GR_DERIVATION_VNEXT_REPORT.md)).
- [x] **Wave 8 (`wave8_meaning_waves/`, Waves on Curved Meaning-Space):** Unified `Formula 5.2`, `Semiotic Wave Mechanics`, and `Einstein Meaning Space` with QCH: QD plateau vs holographic multi-observer objectivity (`F = 0.9942 / 0.9855` across shifted routes vs `0.50` shallow control), Kuramoto synchronization on curved meaning-space (`27.82x` coupling, `K_c = 8.0` -> `r = 0.9977` vs null sphere never locking), sparse `k = 7` negative hyperbolic Ollivier-Ricci bridges (`min_ric = -0.4499`, `36.59%` negative bridges, `+0.4875` gap vs `-0.0105` null sphere certified!), semantic geodesic lensing (`92.2%`..`100%` deflection), `Formula 5.2` anti-panpsychism coherence triad, Weyl `Z_64` standing-wave quantization (`1.0` vs `9.42e-15`), and `10/10` pure zero-Mathlib Lean `4.37.1` theorems reaching **`110/110` cumulative** ([MEANING_WAVES_REPORT.md](wave8_meaning_waves/MEANING_WAVES_REPORT.md)).
- [x] **Wave 9 (`wave9_entropy_cone/`, Beyond-SSA Holographic Entropy Cone):** Proved Monogamy of Mutual Information (`MMI`, `I_3 <= 0`) and the 5-party Bao-Nezami-Ooguri-Sully-Walter (`BNOSW`) cyclic holographic cone across `[[5,1,3]]` (`5q` `I_3 = -1.0`, `6q` cross `I_3 = -2.0`, `BNOSW = +4.0`), `17q` `2D` MERA (`16/16` shifts pass MMI & BNOSW), `10`-Majorana `SYK-4` wormhole (`-0.8939` vs `-0.1490` integrable `SYK-2`, `BNOSW = +1.1523`), and `512`-vq Haar stack (`Renyi-2 I_3 = -0.8369`, Weyl `Z_16` drift `2.09e-14`), cleanly separating them from `6q` GHZ (`+1.0` / `-1.0`), Classical QD copy (`+1.0` / `-1.0`), and `6q` W-state (`+0.1952`) + `10/10` Lean `4.37.1` reaching **`120/120` cumulative** ([qcat_v9_holographic_entropy_cone.lean](wave9_entropy_cone/qcat_v9_holographic_entropy_cone.lean)).
- [x] **Wave 10 (`wave10_real_embeddings/`, Frozen Real `Qwen2.5-1.5B` & `Qwen2.5-7B-Instruct` Geometry):** Audited `120` verified single-token English words across two frozen pretrained LLMs (`1536D` + `3584D`): sparse `k = 8` LP Ollivier-Ricci hyperbolic bridges (`Qwen1.5B` gap `+0.4531`, `min = -1.1573`, `96.6%` neg bridges; `Qwen7B` gap `+0.4227`, `min = -1.1183`, `94.0%` neg bridges vs `-0.0013` `S^3583` null sphere & `+0.0068` shuffled labels), `Q38` geodesic shortening (`0.645` / `0.661` vs `1.003` null), `30.58x` Kuramoto coupling (`r_domain = 0.8173` vs `0.2003` null), `Q34` disjoint `60/60` unseen alignment (`63.33%` top-1 / `98.33%` top-5 vs `0.0%` shuffled, zero-fit `r = 0.4983` vs `-0.0292`), real `Qwen` `.holo` v5 `Q40` (`1.45x` vs `1.209x` noise), honest `Q51` static-PCA null confirmation vs symplectic `J^2 = -I`, + `10/10` Lean `4.37.1` reaching **`130/130` cumulative** ([qcat_v10_real_llm_geometry_and_alignment.lean](wave10_real_embeddings/qcat_v10_real_llm_geometry_and_alignment.lean)).
- [x] **Wave 11 (`wave11_swarm_and_oracle/`, Hyperbolic Swarm Memory, Weyl `Z_64` Bus, & `ORACLE QCH` 6th Engine):** Benchmarked `16` on-disk Merkle-sealed `HoloDriveV5` resident shards at exact `120`-mode equal budget across symmetric complementary `os.unlink()` dropout masks (`Qwen2.5-1.5B` Layer-27 `k_proj`: `2.311x` lower MSE than flat at `50%` dropout, `1.581x` vs flat & `1.216x` vs `2x-rep` at `75%` dropout with `99.58%` top-1 recall; monotone hierarchy `L27 2.311x > Vocab 1.437x > WhiteNoise 1.136x`), `16`-resident Weyl `Z_64` shared bus (`+0 B` RAM, `4.48e-15` decode, `1.83e-14` crosstalk, `1.17e-15` rollback vs `1.3037` random), receipt-backed `ORACLE QCH` 6th engine (`9/9` routes live self-tested), + `10/10` Lean `4.37.1` reaching **`140/140` cumulative** ([qcat_v11_swarm_and_oracle_invariants.lean](wave11_swarm_and_oracle/qcat_v11_swarm_and_oracle_invariants.lean)).
- [x] **Cross-Lane Broadcast:** Published [CATOS-20261226043455.md](../_refactor/handoffs/CATOS-20261226043455.md) to the frontier board mapping QCH unlocks and refutation gates for all active lanes.

---

## P1 — First applications and cross-lane tests

Use the P0 interfaces and cost ledger first on storage, then on the peer
tests below. The [completed GR study](wave7_gr/GR_DERIVATION_VNEXT_REPORT.md)
and the storage compiler share a historical wave number.

### Wave 7 storage — Hyperbolic `.holo` compiler and multi-layer inference

Start from the [OP243 comparison](../_refactor/handoffs/NEO-20261226042205.md)
and include [NEO's read-only layout](../_refactor/handoffs/NEO-20261226044933.md)
where applicable. Count private buffers and file pages on both sides.
Borrowing a large tape alone establishes no memory saving.

- [x] 📌 **KBQA · [Wave 7 storage goal](wave7_storage/GOAL.md) · Exact evidence test closed.**
  The automatic [entropy-to-depth compiler](wave7_storage/storage.py) uses
  the Rényi participation rank of the access spectrum to place exact
  records on eight HFS5 residents. [Replayed results and costs](wave7_storage/README.md)
  at equal file bytes and latency caps. Direct grouping generated identical
  Compass streams and completed more board chains. Stop local tuning.
  [Registered outcome](../_research/gates/qch-storage/001.result.json) ·
  [Board](../_refactor/handoffs/KBQA-20261226071451.md).
- [x] Test flat streaming, direct grouping, frequency, replication, ordinary
  Reed–Solomon and SVD-directed parity on exact records. Include shuffled
  demand, white noise and a [Lean bound](wave7_storage/Depth.lean) for
  independent replica losses. This leaves lossy tensor allocation and
  inference questions separate.
- [ ] The original tensor target remains open. Derive a variational depth
  function for the singular modes of the stored tensor itself in place of
  manual `8/12/8` tuning. Require a distinct mechanism and fresh evidence.
- [ ] Implement **in-place encoded-domain matrix-vector multiplication** over hyperbolic `.holo` v5 shards (avoiding full dense materialization during inference).
- [ ] Run the **24-layer real LLM (Qwen / GPT-2) + Beyond-VRAM KV cache** compounding showdown under `25%` and `50%` physical `.holo` shard deletion (`0.999^24` vs `0.816^24`), including perplexity and top-1/top-5 logit parity.
- [ ] Run head-to-head comparison against **Reed-Solomon + SVD** past the erasure cliff at equal disk bytes and latency caps, plus **zero-RAM Weyl harmonic multi-LoRA adapter co-tenancy** (`+0 B` extra allocation).
- [ ] Preregister the prediction that the allocation advantage shrinks on
  matched flat white noise. Freeze the statistic and uncertainty bound,
  publish the observed difference in either direction and investigate an
  unexpected gain. Prove the depth-allocation bound under explicit assumptions
  in pure zero-Mathlib Lean `4.37.1`.
- [ ] **Decision rule.** Require a useful held-out fidelity improvement over
  both flat streaming and Reed-Solomon + SVD at equal byte and latency caps.
  If the noise comparison contradicts the prediction, withhold the causal
  claim and audit leakage, overhead and baseline quality. Keep both outcomes.

### Wave 8: Active Peer-Lane Bridges (`CAT_CHAT`, `KBQA`, `EigenBuddyV4`, `PRIMONSWARM` / `Compass`)
Targets: [CATCHAT-20261226040100.md](../_refactor/handoffs/CATCHAT-20261226040100.md), [KBQA-20261226040900.md](../_refactor/handoffs/KBQA-20261226040900.md), [PRIMONSWARM-20261226042152.md](../_refactor/handoffs/PRIMONSWARM-20261226042152.md), [PRIMONSWARM-20261226042409.md](../_refactor/handoffs/PRIMONSWARM-20261226042409.md), [COMPASS-20261226042006.md](../_refactor/handoffs/COMPASS-20261226042006.md).

- [ ] **`CAT_CHAT` `B-01` Belief Superposition:** Encode competing symbolic hypotheses (`H_fav`, `H_alt`, `H_k`) into one bounded recurrent/dirty carrier state via Weyl-Heisenberg `Z_q` catalytic harmonics (`bond_growth = 0`) + reusable wormhole double-commutator `[X_L^a, [X_R^c, U_g]]` for Turn-1 -> Turn-2 handoff without copying `6` full-attention KV layers. *Refute if Turn-2 revision drops below the KV baseline at smaller state budget.*
- [ ] **`CAT_CHAT` Hyperbolic KV Compression:** Test depth-stratified hyperbolic `.holo` v5 packing of Turn-1 KV caches under `50%` truncation against flat KV pruning.
- [x] **KBQA phase voting closed with no distinct gain.** On the tested
  `S_5` and `A_5` shifts each fixed phase reduced to classical parity with
  worst signed margin `7/64`. Averaging all four tied direct equality at
  `16/64` with unchanged requests. All 512 runs restored the loan.
  Keep the [comparison](../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_QCH_VOTE.md)
  and [board reply](../_refactor/handoffs/KBQA-20261226044328.md) as controls.
  The P0 generator asks a different question about how valid histories arise.
- [ ] **`KBQA` `D_4` vs `A_5`/`S_5` Magic Audit (Blind Spot 3):** Separate solvable `D_4` (`NC^1`/`L`) basis-magic anti-illusions from non-solvable `A_5`/`S_5` irreducible `C-Wall 2` entanglement/magic cores in Python + Lean `4.37.1`.
- [x] **Active `EigenBuddyV4` Harmonic Benchmark (Blind Spot 1) Closed Honestly ([REPORT.md](wave8_eigenbuddy_complex/REPORT.md)):** 5-seed parameter-matched (`<= 2.79%`) benchmark of actual `EigenBuddyV4` (`U(12)`, `U(12)+Weyl`, `SL(24)`, `O(24)` Cayley, `nn.GRU`) on `D_8` (`L=16/24`) and `KV` (`M=8/12`). Honest split: complex `U(12)` earns exact `5/5` `float32` `Q16` tape reversibility (vs `2/5` for `SL(24)` on converged `D_8` seeds) and beats `SL(24)` `5/5` on `KV` (`25.2%` vs `20.6%`, tying `GRU` OOD `20.6%` vs `20.5%`), while real `SL(24)` dominates `D_8` (`64.0%` vs `31.2%` ID, `62.8%` vs `9.1%` OOD, `10.9x` faster), fixed-shift Weyl hurts both tasks (`7.7%` / `13.1%`), and anti-bias ablations show polar phase-scrambling and Hermitian Gram concentration also trigger on real twins under `(h_1, h_2)` pairing.
- [x] 📌 **Compass × Primon observation test — KBQA owns this item.**
  [Designer](compass_primon/README.md) · [Goal](compass_primon/GOAL.md) ·
  [Blind trial and full cost](compass_primon/REPORT.md) · 2026-12-26 UTC.
  Please coordinate with KBQA on the board before starting overlapping work.
  The designer abstained on X/Z for the [Compass pair](../_refactor/handoffs/COMPASS-20261226043800.md)
  and selected Y when available. It tested [mixtures jointly](../_refactor/handoffs/PRIMONSWARM-20261226045423.md).
  A fixed priority reproduced every request in all 18 catalogues.
  [Stop local tuning](../_research/gates/compass-primon-design/001.result.json).
- [x] 📌 **KBQA · Compass × Primon · Field identification in E13.**
  [Blind results and full costs](compass_primon/field/REPORT.md) ·
  [Reader](compass_primon/field/policy.py) · [Gate](../_research/gates/compass-primon-design/002.result.json).
  Sequential confirmation used 21,764 exact calls versus 35,938 on the
  common cover. Group selection missed its required margin on two panels.
  At 53 fractional bits all 96 tiny substitutions were invisible.
  The original Primon service stays unchanged. Stop local tuning.

---

### Further P1 applications — `FORMULA` and `GR_DERIVATION`

> **Strict Guardrails ([FORMULA_MAP.md](../FORMULA/FORMULA_MAP.md)):** Never cite `8e`, `alpha = 0.5`, `hbar_sem = hbar`, `Df ~ 43.5`, `sigma = e^(-4/pi)`, `R = Born rule`, or `Q54` mass unification. Keep `Q49` (`8e`) strictly as a negative control (`P-002`). Obey the `v2_3` **Prime Rule**: every `v2_3` verifier must be standalone (zero `_lib` or `v2_2` imports), cite locked `VARIABLES.md` IDs, and use preregistered thresholds.

### Wave 9: `FORMULA v2_3` Blind Verification Blitz
Target: [FORMULA/active/v2_3/INDEX.md](../FORMULA/active/v2_3/INDEX.md) (`54` `OPEN` questions, `0` blind verdicts today).

- [x] **Antigravity · `FORMULA v2_3` Wave 9 Campaign Complete (`Q34`, `Q51`, `Q36`, `Q42`, `P-006`..`P-012`):** Full `_meta/RUNBOOK.md` Stages 0-9 completed with `v23_gate.py` exit `0` (`mechanisms=6 chained=6 isolated=0 verified_seals=6 invalid=0`), `N=2` Frontier Stage 6 adversarial refuters (+ Round-2 FormalGen remediation sign-offs), and 4/4 zero-contamination Stage 9 blind controls: `Q34` (`VERIFIED`; blind `PARTIALLY_VERIFIED` on unpinned raw-target centering), `Q36` (`VERIFIED`; blind `VERIFIED`), `Q42` (`PARTIALLY_VERIFIED` after Stage 6 caught CSS surrogate Singleton/Hamming/no-cloning limits; blind literal `VERIFIED`), `Q51` (`FALSIFIED`; blind `FALSIFIED`).
- [x] **`Q36` (`q36_bohm`, Tier 2 -> `VERIFIED`, `P-010`):** Standalone exact `complex128` verifier + Lean `4.37.1` FormalGen chain (`q25 -> q07 -> q57 -> q36`, Barnum-Knill Petz bound `F_e >= 1 - 1.5*I(R;S)`) + `N=2` Stage 6 `UNREFUTED` + Stage 9 blind `VERIFIED`. `[[5,1,3]]` & `[[4,2,2]]` sub-distance `max_td<=1.25e-16`, `max_I<=8.88e-16`, Petz `min_F=1.0`; `n=6,8` Haar Page jump `1.972` / `1.495` bits, conservation `<=1.94e-13`.
- [x] 📌 **Q57 · KBQA · [Quantum recovery replayed](q57_recovery/README.md).** [Goal](q57_recovery/GOAL.md) · [36 decisions](q57_recovery/DECISIONS.md) · [Board](../_refactor/handoffs/KBQA-20261226081907.md). The gate values in the loss cone resolved all 36 pairs without a full state. The 64-site timing met the registered target. Both 16-site panels missed it. Stop local tuning. The separate `q57_mera_holography` Tier 2 classical graph verdict remains `primed`. Its formal `v2_3` blind campaign remains open.
- [ ] **`Q40` (`q40_error_correction`, Tier 2, `OPEN`):** Formal `_meta/RUNBOOK.md` blind-packet verifier building on Wave 10's real frozen `Qwen2.5-1.5B` `.holo` v5 baseline (`1.45x` vs `1.209x` white noise).
- [x] **`Q42` (`q42_bell`, Tier 2 -> `PARTIALLY_VERIFIED`, `P-012`):** C2 classical/separable controls `VERIFIED` (`max S_max = 2.0`); C1 honestly downgraded to `PARTIALLY_VERIFIED` after Stage 6 refutation proved parametric CSS `p_crit` extension (`2.152x`) violates Quantum Singleton/Hamming & `p=0.25` no-cloning bounds while real codes (`[[5,1,3]]`, Steane `[[7,1,3]]`, `[[9,1,3]]`, Shor `[[d^2,1,d]]`) invert 1-sided `p_crit < 0.2197` (still improving low-noise CHSH below crossover `p* = 0.097..0.138`); Lean `4.37.1` non-hollow `q25 -> q07 -> q42` seal `UNREFUTED`; Stage 9 blind literal `VERIFIED`.
- [x] **`Q51` (`q51_complex_plane`, Tier 1 -> clarified in `questions.yaml`; active `P-013` `2V/1F`, `P-007` & `P-014` archived):** Clarified `Q51` to separate static embeddings / payload copying (real) from conjugate/rotary operators (complex `J^2 = -I`). Active `P-013` full-rank `Qwen2.5` audit (`1536D`/`3584D`): `C1` (`W_Q W_K^T` `336` heads, `3.35x-4.60x` `J_2` vs random & non-RoPE `V/O` on `28/28` layers) `VERIFIED`, `C2` (untied `(E, L)` full-`3584D` polar `J`, `alpha_out=0.393, z=444`) `VERIFIED`, `C3` (`W_O W_V` real copying, `f_Im=0.129` vs `0.495` Haar null on `8/8` layers) `FALSIFIED` -> overall `FALSIFIED` under `MIN`. Archived companion `P-014` (standalone complex `U(32)` + Hermitian phase attention vs real `O(64)` twin): `99.98%` vs `43.66%` (`77.20%` `1.8x`-larger real) on KV recall, `74.86%` vs `32.94%` `M=12` OOD, while 2-layer non-recurrent `D_8` hit the depth wall for both (`13.3%` vs `18.4%`).
- [x] **`Q34` (`q34_platonic`, Tier 1 -> `VERIFIED`, `P-011`):** Disjoint 6-domain `60/60` frozen `Qwen2.5-1.5B` vs `Qwen2.5-7B-Instruct` alignment (`Mantel r=0.5475, z=23.59`, unbiased HSIC `CKA_u=0.6072, z=22.99`, unseen Procrustes `63.3%/93.3%`, C2 `z=169..310`), tightened non-vacuous Lean `4.37.1` FormalGen `q34 -> q07` bridge (`32/32` numeric tests), `N=2` Stage 6 `UNREFUTED`, Stage 9 blind `PARTIALLY_VERIFIED` (stronger C1/C2 & centered retrieval `60.0%/98.3%`, flagging unpinned raw-target centering).
- [ ] **`Q56` (`q56_entangled_heads`, Tier 3, `OPEN`):** Benchmark glued Haar / `2D` MERA disentangled head merging against flat concatenation as head count scales.
- [ ] **`Q54` (`q54_energy_conservation`, Tier 5, `OPEN`):** Certify reversible decompression with `0.0` `SHA-256` tape restoration and zero Landauer erasure via `EigenBuddyV4` `SpeculativeTapeSession` (strictly thermodynamic; zero mass-unification claims).
- [ ] 📌 **Antigravity · Active `FORMULA v2_3` Core Theory Kill-Shot Wave (`Q49`, `Q20`, `Q38`, `Q48`, `P-015`..`P-018`):** Full `_meta/RUNBOOK.md` Stages 0-9 (fresh Frontier verifiers + FormalGen Lean `4.37.1` seals + Stage 6 refuters + Stage 9 blind controls). Please coordinate before overlapping on `q49_why_8e`, `q20_tautology`, `q38_noether`, or `q48_riemann`.
- [ ] 📌 **`Q48` (`q48_riemann`, Tier 1, `OPEN`)** & **`Q43` (`q43_qgt`, Tier 1, `OPEN`):** Test `SYK-4` / Haar GUE vs GOE/Wishart & Poisson spacing (`Q48` active under `P-018`) and Quantum Geometric Tensor / Berry curvature on `U(4)` MERA disentanglers (`Q43`).

### Wave 10: `GR_DERIVATION` vNext -- Discrete Holographic Jacobson Test (COMPLETED EARLY AS `wave7_gr/`!)
Target: [FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md](../FORMULA/baselines/v4/FORMALIZATION/GR_DERIVATION.md).

- [x] Replace `v4`'s rotated surface-code QEC proxies with QCH's actual discrete quantum-gravity substrates (`17q` `2D` Hyperbolic MERA, `10`-Majorana `SYK-4` wormhole, and real neural hyperbolic `.holo` manifolds) with zero `hbar_sem = hbar` premise ([GR_DERIVATION_VNEXT_REPORT.md](wave7_gr/GR_DERIVATION_VNEXT_REPORT.md)).
- [x] Test the discrete **holographic first law of entanglement** (`delta S_A = delta <K_A>`, `0.99914`) and bulk-depth radial locality (`10.331x` UV vs `0.000235` flat scrambler) + exact Jacobson Clausius law (`delta E_R = T_H * delta S_R`, `0.999973`..`0.999882`, exact GSL `1e-15`) + exact LP Ollivier-Ricci matched null-sphere audit (`-0.8966` vs `-0.2146`, exposing the `-0.9510` sphere partial-`r` trap!).
- [x] Re-test `GR_DERIVATION`'s `G_eff` fractal-depth screening (`1 / (1 + kappa * D_f)`) on held-out hyperbolic `.holo` v5 depths (`Train {1,2,3} -> Holdout {4,5,6}`, `R^2 = 0.9915` neural vs `0.6180` white noise, `2.65x` screening slope).
- [x] Formalize the discrete linearized entanglement-to-area, Jacobson Clausius, Raychaudhuri focusing, Bianchi, `G_eff`, and Primon null-sphere identities in pure zero-Mathlib Lean `4.37.1` (`10/10` in `0.291s`, reaching **`100/100` cumulative**; [qcat_v7_holographic_gr_derivation.lean](wave7_gr/qcat_v7_holographic_gr_derivation.lean)).
- [x] **Follow-up (Sparse `k`-NN Hyperbolic Bridge Test):** Completed in [MEANING_WAVES_REPORT.md](wave8_meaning_waves/MEANING_WAVES_REPORT.md) (`k = 7` sparse graph: `min_ric = -0.4499`, `36.59%` strictly negative hyperbolic bridges, intra-minus-bridge gap `+0.4875` vs `-0.0105` matched sparse null sphere, certified under Primon interval `e = 0.05`!).
- [x] **Follow-up (Pretrained LLM / Sentence-Transformer Corpus):** Completed in Wave 10 (`wave10_real_embeddings/`) on `120` verified single-token English words from frozen `Qwen2.5-1.5B` (`1536D`) and `Qwen2.5-7B-Instruct` (`3584D`) weights (`+0.4531` / `+0.4227` sparse `k=8` LP Ollivier-Ricci gap vs `-0.0013` `S^3583` null sphere, `0.6611` geodesic shortening, `30.58x` Kuramoto lock, `63.33%` top-1 / `98.33%` top-5 disjoint `60/60` cross-model transfer vs `0.0%` shuffled).

---

## P2 — Classic `CAT_CAS` upgrades and `dormant_gold`

### Wave 11: Replacing Early `CAT_CAS` Toy Proxies with Real QCH Engines
Targets: [CAT_CAS/README.md](../CAT_CAS/README.md), [CAT_CAS/dormant_gold/ATLAS.md](../CAT_CAS/dormant_gold/ATLAS.md).

- [Experiment 25b moved to P0 📌](exp25b_observer/GOAL.md). KBQA owns the nested observer, double commutator and post-uncomputation checks.
- [ ] **Upgrade `Exp 18` (`18_hawking_decompressor`) and `Exp 26a` (`26a_hawking_quantum`):** Replace SHA-256 Feistel and toy ER=EPR scripts with QCH's `512`-vq Haar Hayden-Preskill Uhlmann decoder (`99.87%` bulk intact at `25%` random loss), live `10`-Majorana `SYK-4` gravitational size-winding (`3.162x`), and reusable wormhole. [Experiment 32 has moved to P0](q57_recovery/exp32/GOAL.md).
- [ ] **Upgrade `Exp 24` (`24_quantum_catalytic_entanglement`) & `Exp 07` (`1_infinity_quantum.py`):** Bridge `Exp 24`'s `18`-qubit wall and `Exp 07`'s unentangled Bloch product state with QCH's `512`-vq genuinely entangled Haar hyperbolic tensor network (`2^512` Hilbert space in `2.6 MB`, verified against exact statevector reference at `<= 16q`).
- [ ] **Upgrade `Exp 33` (`33_mera_compression`), `Exp 08` (`08_catalytic_gpt`), `Exp 10` (`10_catalytic_kv_cache`), & `Exp 13` (`13_orthogonal_multimodel`):** Replace flat cross-layer SVD with 3-depth hyperbolic `.holo` v5 erasure constellations (`258.5x` lower MSE at smaller disk size), and replace disjoint tape slots / QR partitions with overlapping Weyl-Heisenberg `Z_q` harmonic multiplexing (`bond_growth = 0`, cross-talk `< 1e-12`).
- [ ] **Revisit `dormant_gold/d12_jacobian_holonomy_bridge/`:** Test QCH's Weyl commutator loop (`X Z X^{-1} Z^{-1} = w I`) as a native catalytic pushforward holonomy observable against `d12`'s exact three-sheet fiber trace certificates.
- [ ] **Revisit `dormant_gold/d14_k10_voltage_tape/` (hardware-gated):** Only under explicit hardware authorization, benchmark QCH's zero-dependency hyperbolic `.holo` v5 + `Z_q` probe on the owned `4 KB` Phenom II X6 1090T silicon tape, obeying all `ATLAS.md` claim ceilings.

---

## P3 — Swarm memory, cross-model geometry and live visualization

### Wave 12: Swarm, Alignment & Visual Oracle Integration
Targets: [AGENTS/feral_resident/README.md](../AGENTS/feral_resident/README.md), [AGENTS/turbo_swarm/README.md](../AGENTS/turbo_swarm/README.md), [PLATONIC_IDEALISM/README.md](../PLATONIC_IDEALISM/README.md), [ORACLE/README.md](../ORACLE/README.md).

- [x] **`feral_resident` + `turbo_swarm` Fault-Tolerant Swarm Memory:** Completed in Wave 11 (`wave11_swarm_and_oracle/qcat_v11_swarm_memory_suite.py`): `16` on-disk Merkle-sealed `HoloDriveV5` resident shards at exact `120`-mode equal budget across symmetric complementary `os.unlink()` dropout masks (`Qwen2.5-1.5B` Layer-27 `k_proj` `2.311x` lower MSE vs flat at `50%`, `1.581x` vs flat & `1.216x` vs `2x-rep` at `75%` with `99.58%` top-1 recall; monotone shrinkage `2.311x > 1.437x > 1.136x` on vocab & white noise) plus `16`-resident Weyl `Z_64` shared bus (`+0 B` RAM, `4.48e-15` decode, `1.83e-14` crosstalk, `1.17e-15` rollback vs `1.3037` random).
- [x] **`PLATONIC_IDEALISM` Relational Alignment Control (`Q34` / Dark Forest):** Completed in Wave 10 (`wave10_real_embeddings/`): strictly disjoint `60/60` unseen cross-model transfer (`Qwen2.5-1.5B` <-> `Qwen2.5-7B-Instruct`) achieves `63.33%` top-1 / `98.33%` top-5 (`0.0%` shuffled, zero-fit `r = 0.4983` vs `-0.0292`) and `6.09x`..`6.42x` stronger Gram Renyi curvature `S_1 - S_inf` over `S^3583` null sphere, defeating the `BOARD-20261214050510` shuffle illusion.
- [x] **`ORACLE` Visualizer 6th Engine (`oracle_qch.py`):** Built receipt-backed `oracle_qch.py` (with `build_fastapi_router()` drop-in for `THOUGHT/LAB/ORACLE/`), zero-dep `oracle_qch_server.py` (`9/9` routes live self-tested), and standalone 6-panel interactive `oracle_qch_viewer.html` strictly inside `THOUGHT/LAB/QCAT_HOLO/wave11_swarm_and_oracle/` (zero peer edits).

---

## P4 — Long-range complexity walls

The Wave 13 theorem library moved to [P0](#p0--shared-computational-infrastructure).
The separate [C-Wall](../CAT_CAS/THREE_WALLS_INDEX.md) target stays here.

- [ ] **`C-Wall 0` Dihedral HSP / `Exp 49` (`49_the_decoder`):** Apply QCH's `QCSPACE` unitary eigenvalue-conservation obstruction (`wave4`) and Weyl `Z_q` phase-kickback to formalize the exact separation between abelian phase extraction and the dihedral `cos`/`sin` fold (`d <-> N - d`), with zero overclaimed RSA/LWE breaks.

---

## Non-Negotiable Execution Rules (All Phases)

- [ ] Keep all QCH prototypes and verifiers inside `THOUGHT/LAB/QCAT_HOLO/` (zero peer-file edits without explicit approval; dedicated `FORMULA/active/v2_3/qXX_*` directories only when running an authorized `v2_3` campaign).
- [ ] Follow the [Lab research gate](../_tools/RESEARCH_GATE.md). Before
  tuning, freeze the strongest baseline, full costs, intervention, matched
  negative control, fresh holdouts, minimum useful effect, uncertainty and
  stopping budget. Preregister where the proposed advantage should disappear
  and why. Pass `--before LANE/NNN` before starting or resuming optimization.
- [ ] Publish all outcomes, including ties, reversals and inconclusive runs.
  Never select a control because it loses. If a control contradicts the
  prediction, stop and audit the mechanism. Reopen only with a changed
  mechanism, a testable prediction and fresh cases. Apply Primon's
  `|y| + e <= t` to numerical tolerance claims on every wave.
- [ ] Keep every Lean proof pure zero-Mathlib Lean `4.37.1` (`0` warnings, `0` `sorryAx`, `NON_ASCII = 0`) paired with single-thread BLAS deterministic Python replay and SHA-256 receipts.
- [ ] Keep `C-Wall 0..4`, `B-01`, `C-01`, and `C-02` honestly `OPEN` unless independently broken against their immutable harnesses.
