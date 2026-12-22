# CatOS Knowability Runtime (CKR v1): Architecture Report, Unified Design, and Build Plan

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave60b_multihop_multitenant_neo.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Wire the Geometry of Knowability directly into CatOS v3.1 (HFS3) as a live catalytic counterfactual scheduler and persistent .holo instrument runtime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: architectural design and falsifiable build specification for live CatOS + Knowability integration outside Wall-2 formal crossing claims

Research-Gate: diagnostic architectural synthesis and falsifiable design specification grounded in verified Wave 60, CatOS v3.0/v3.1, Compass gate 083, Primon spatial-level, and NEO LATENT-BUILD-1 records, hardened by adversarial red-team review (`worker_ref` `2c03fec553b8fd546027` and `0a2136baf256036930a4`, `helper_count=0`). No optimization, no new runtime claims, no gate promotion, and no edits to peer folders.

---

## 0. Purpose, Ownership Boundary, and Continuity Contract

This document is the **canonical, self-contained design and handoff blueprint** for unifying the two strongest but previously disconnected capabilities in the `CAT_CAS` lab:

1. **The Body -- CatOS v3.0 / v3.1 (`HFS3`):** A live, hard-VRAM-capped (`97.9%` RTX 3060), beyond-VRAM `64K+`-token semantic `.holo` virtual memory operating system with bit-exact 28-layer GPU KV restore, `~250 ms` live cold-page generation/patching, multi-tenant capability isolation, Order-Preserving Contiguous RoPE MMU, and ColBERT 16-subkey Layer-18 Catalytic `dp4a` MaxSim paging.
2. **The Brain -- The Geometry of Knowability:** The exact theory of finite-observer distinguishability, unknown-dictionary tracking, surviving-world sets $C(y)$, shared-action shortcuts, zero-direct-gain calibration synergy, multi-scale separation, and strict causal-intervention accounting synthesized across `Geometry_of_Knowability.pdf` (Compass through gate 083) and `PRIMON.pdf` (Primon through the `spatial_level` checkpoint).

### Strict Isolation & Onboarding Policy (User-Directed)

- **Do NOT bring Compass or Primon into this build yet.** Compass (`knowability_reports/`) and Primon (`automorphic_instruments/`) remain 100% independent and unmodified. We build, stress-test, and attempt to falsify the **CatOS Knowability Runtime (`CKR v1`)** ourselves inside `active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/` (reusing `../catos/include/catos_qwen7_v3_core.h`, `../catos/include/catos_holo_fs_v31.h`, and `../catos/include/catos_plugin_abi.h` **read-only**).
- **Onboarding Gate:** Only *after* `CKR v1` passes its own strict live RTX 3060 falsification gates (`CKR-G0` through `CKR-G6`, Section 6) with demonstrated positive causal compounding over matched-cost flat, static-few-shot, and raw-memory baselines do we propose onboarding Compass or Primon via the clean plugin ABI (Section 5.4).
- **No Paper-Writing Scope:** This is a **working-systems engineering design**, not an academic manuscript plan. Every abstraction below maps to exact C11 structs, CUDA PTX kernels, byte budgets, and executable kill-screens.

---

## 1. Executive Diagnosis: Why the Lab Felt Like Going in Circles

As of 2026-12-22, the lab has produced extraordinary individual breakthroughs across four tracks, yet remained stuck below the compounding threshold because of **two structural disconnects**:

### 1.1 The Micro-World Treadmill (Compass, Primon, and Early NEO)

Across `knowability_reports/` (`Wake -> Weir -> Wicker -> Willow -> Vernier -> Juniper -> Kauri -> Maple`), Compass repeatedly built crisp, standalone Python micro-worlds (5-state tables, 8-state cycles, 128-word frozen MiniLM/MPNet galleries) to test whether a learner can recursively invent new instruments. Every time:

1. The obstruction law was verified cleanly ($T(x,\theta)=T(y,\varphi) \implies Q(x,\theta)=Q(y,\varphi)$).
2. Because the micro-world had a tiny generator or small candidate space, flat search or a hand-crafted heuristic tied or beat recursive search:
   - **Kauri (`COMPASS-20261222214851`, gate 083):** Live Compass scored `96/256` (MPNet) and `199/256` (Multi-QA) vs `101` and `203` for flat/contrast rivals, logged **`0/8` causal rescues**, spent `8,256` request bytes for `16` reply bits, and selected the exact same parentless winner `mul(white(mass), positive(best))` at trial 57 even when parent outputs were shuffled.
   - **Early NEO (`NEON-20261222223720`):** Synthetic micro-tasks collapsed to compact lookup tables (`HIDDEN_CHAIN` `7,200/7,200`, `OP190` `64/64`, `OP191` factorized lookup + S4 convolution) or host-supplied rules (`OP204`, Wave 60B Suite 3).
   - **Primon (`PRIMON.pdf`):** Proved genuine, rigorous arithmetic results (7 certified Picard windows within `< 4.03e-11`, `163` hidden signs / `2^163` rivals through index `4,096`, mirror level interval `[12450.574, 12451.426]` trapping `12451`, `11/11` oldform rivals caught via dyadic spatial scales), yet every run stayed an offline Python audit over static archived files, pausing at the same door (`PRIMON.pdf` p. 19: hide the arithmetic law itself).
3. After logging `STOP_LOCAL_TUNING`, the previous machinery was discarded and a new micro-world was spawned from scratch -- **guaranteeing zero cross-task accumulation**.

**Root Cause:** You cannot observe cumulative capability growth (an exponential flywheel) inside a static 128-word or 5-state sandbox where flat search already sits near the information-theoretic ceiling and nothing persists between runs.

### 1.2 The Body/Brain Split (CatOS vs. Knowability)

Simultaneously, Wall-3 and Neon built a real GPU operating system (`CatOS v3.0 / v3.1` + Wave 60B) running live `Qwen2.5-7B-Instruct` on a single desktop RTX 3060 (`11,909.8 MiB`):

- **What the Body already does (verified live in Wave 60B & `catos_holo_fs_v31.h`):**
  - Hard-pinned `97.94%` VRAM (`56.00 MiB` / `1,024`-slot KV slab; real `OOM rc=304` on `112 MiB` / `8K` / `32K` / `64K` allocations).
  - Streams `65,088` tokens (`63.56x` beyond VRAM) into `1,008` HVM4-Q8Q4 compressed cold pages (`3,699 MB -> 1,676 MB = 2.207x`).
  - **Bit-exact 28-layer GPU KV checkpoint save/restore** (`40/40` exact SHA-256 matches in Wave 60B Suite 3 at `1.842 ms` mean for `<= 256`-tok checkpoints; `0` weight Merkle / Layer-14 drift).
  - **Order-Preserving Contiguous RoPE MMU** (`V33-CATCH-1` fix: eliminated `+4,352`-token causal inversion across the `16,384`-token cliff; flipped live 7B from stale `"Prague"` to current `"Vienna"`).
  - **ColBERT 16-subkey Layer-18 Catalytic `dp4a` MaxSim** with Z-scored population baseline (`V33-CATCH-2` fix, `0` extra VRAM).
  - **Instant-Mount SHA-256 `.holo` v3 (`HFS3`) Cognitive Drives + Live Cold-Page Generation/Patching (`hfs3_patch_cold_page`)** (`catos_holo_fs_v31.h`, closing `V33-CATCH-3`'s `25.88 s` / `203 s` full re-prefill bottleneck).
  - **Multi-Tenant Isolation** (`4.824 ms` context switch across `4--6` tenants on one `56 MiB` KV slab, capability-token verified, `0` bleed).

- **What the Body is completely missing (why CatOS still hits walls):**
  CatOS still has a **dumb, greedy host loop** (`retrieve top-k -> decode -> stop`). It has no representation of surviving worlds $C(y)$, no counterfactual hypothesis splitting, no calibration-channel retrieval, no abstention gate, and no persistent instrument compilation.
  **Proof from our own Wave 60B failures:**
  1. **Wave 60B Chain 3 (`Lyra -> Cedar -> Falcon -> Lisbon`)** missed Hop-2 bridge page `520` because greedy similarity retrieval scored pages against the surface query instead of asking *which page resolves the surviving candidate bridge*.
  2. **Wave 60B Suite 3 (NEO 80-case)** slipped on `4/64` active cases (`neo59_act_18, 19, 26, 27`, all `reliable=A, polarity=INVERTED, val_true=SOUTH`) because single-pass decoding failed to verify whether the polarity calibration bit $C$ inverted the final route.
  3. **Compass p. 12 (`Zero bits alone, one bit together`)** predicted this exact structural failure:
     $$I(X; Y) = I(X; C) = 0, \qquad I(X; Y, C) = 1\text{ bit.}$$
     Crucial clarification (hardened by red-team review): **$I(X; C) = 0$ means the calibration value $C$ gives zero standalone information about the target answer $X$** (knowing "Sensor A is inverted" tells you nothing about whether the route is North or South without reading $Y$). It does **NOT** mean the *location* of the calibration page is statistically independent of the query/evidence! The calibration page IS **structurally addressable** via shared convention/entity keys ($I(\text{entity/schema}(Y); \text{page}(C)) > 0$), yet a greedy retriever optimizing direct answer similarity or single-page answer confidence systematically ranks it below high-overlap data pages!

### 1.3 Why Wiring Them Together Unlocks a Genuine Compounding Flywheel

Connecting the Geometry of Knowability to CatOS is not a cosmetic metaphor. **Each side supplies the exact physical primitive the other side lacked:**

| Knowability Requirement (`Geometry_of_Knowability.pdf` + `PRIMON.pdf`) | CatOS v3.1 (`HFS3`) Physical Primitive | What Changes When Wired Together |
|---|---|---|
| **Counterfactual test of competing worlds $w_1, w_2 \in C(y)$ without corrupting state** | **Serial reversible 28-layer GPU KV fork/restore** using only the modified cold slot (`<= 3.50 MiB`, `~0.5--1.8 ms`) + reset of tail slots `[832..1023]` | CatOS becomes a **live counterfactual oracle** inside a real 7B model (zero extra VRAM, zero cross-branch attention bleed). |
| **Zero-direct-gain calibration discovery ($I(X;Y)=I(X;C)=0,\; I(X;Y,C)=1$)** | **Tag-free 3-Channel Candidate Proposer** (Bridge-Diff + Structural-Convention + Temporal-Revision) + **Posterior World-Update Scoring** | Convention/glossary/polarity pages that carry `0` bits about $X$ alone -- and NO oracle tags -- are retrieved via shared structural keys from $Y$ and promoted when they collapse world-posterior entropy and resolve cross-world disagreement. |
| **Shared-action shortcut ($\bigcap_{w\in C(y)} A(w) \neq \emptyset$)** | **Multi-fork action agreement gate** (guarded against `M=1` mode collapse!) | When *genuinely distinct* surviving interpretations yield the same action above calibrated margin, CatOS executes immediately without wasting page faults. |
| **Multi-scale separation (`PRIMON` p. 16: match scale to discrepancy)** | **3-tier `.holo` resolution hierarchy** (coarse centroid -> ColBERT 16-subkey `dp4a` -> beam-2 multi-page + exact residual consistency check) | Prevents small bridge facts or distant revision patches from getting washed out by 64K noisy prose. |
| **Cumulative instrument growth (breaking Kauri's cold-start amnesia)** | **Live `hfs3_patch_cold_page` into an isolated persistent `HFS3` Tenant 5 (`INSTRUMENT_BANK`)** | Verified structural probe/calibration operators (NEVER raw answers or test labels) persist in a separate tenant drive with causal `parent_ids` and exact slot-matched ablation controls. |
| **Honest abstention & obstruction naming ($C(y)$ split or empty)** | **`KSR_ABSTAIN_UNRESOLVED` / `KSR_ABSTAIN_CONFLICT` / `KSR_ABSTAIN_NO_CANDIDATE` kernel return codes** | Separates *retrieval shortfall* from *certified unresolvedness* and emits the full unresolved hypothesis set + missing-distinction vector. |

**Honest Anti-Hype Check on "Going Exponential":**
Wiring Body + Brain does **not** magically produce exponential gains on day 1, nor does it solve `C-Wall 0..4`. A compounding flywheel exists **if and only if**:
1. Episode $t$'s compiled `.holo` instruments **measurably unlock unseen entity/repo tasks in Episode $t+1$** that Cold CKR, Static Few-Shot, and Persistent Raw-Memory baselines fail on; AND
2. **Slot-matched neutral-page replacement AND valid-hash parent shuffling destroy the gain**, while restoring the parent instruments brings it back (Compass p. 13, Step 3).

---

## 2. Exact Mathematical Formalism (Red-Team-Hardened Knowability Laws)

Let $\mathcal{D}$ be a mounted **unannotated** `HFS3` Cognitive Drive containing $N \le 1008$ cold data pages (`64,512` cold tokens + `576` hot/sink tokens = `65,088` total tokens), $q$ be a query, $y_t = (p_1, \dots, p_t; o_1, \dots, o_t)$ be the public transcript of loaded `.holo` pages and tool observations at step $t$, and $\mathcal{A}$ be the canonicalized action/answer space (normalized canonical action IDs or first distinguishing decision span, NOT raw unnormalized surface strings).

### 2.1 Observer-Inclusive World State & Coverage Mass

Following `Geometry_of_Knowability.pdf` p. 11, every candidate world is a pair $w = (x, \theta)$ where $x$ is the latent domain state and $\theta$ is the observer convention/dictionary/calibration law.

The runtime maintains a finite set of **$M \in \{2, 3, 4\}$ mutually distinct competing hypotheses** $C_t = \{w_1, \dots, w_M\}$ with normalized prior/posterior weights $\pi_t = (\pi_{t,1}, \dots, \pi_{t,M})$ plus an explicit **"Other / Uncovered Convention" residual hypothesis** $w_{\text{other}}$ (preventing closed-world overconfidence when all generated hypotheses miss the true world!).

### 2.2 Explicit Control Flow & Anti-Mode-Collapse Rule

Instruction-tuned 7B models routinely mode-collapse to a single overconfident wrong answer (`M=1`). Therefore, the scheduler enforces **strict total control-flow coverage** over all cases of $M$ and margin:

1. **$M = 0$ (no consistent hypothesis):** Immediately return `KSR_ABSTAIN_CONFLICT` if loaded pages contradict each other, or `KSR_ABSTAIN_UNRESOLVED` if no valid action parses.
2. **$M = 1$ (singleton mode collapse -- FORBIDDEN to early-act!):**
   - The runtime MUST **never** treat `M=1` as unanimous agreement.
   - Instead, it deterministically constructs a **minimal adversarial pair** $\{w_1, w_{\text{alt}}\}$ where $w_{\text{alt}}$ is the highest-probability distinct runner-up action/interpretation OR the explicit **uncalibrated-convention rival** (*"assume a hidden override/inversion/alias applies to the cited entity/sensor in $y_t$"*), forcing at least one counterfactual verification probe before `KSR_ACT` is permitted!
3. **$M \ge 2$, all alive hypotheses agree on canonical action $a^*$:**
   - Compute per-hypothesis calibrated margin $S_{\text{margin}}(w_i) = (\log_2 P_i(a^*) - \log_2 P_i(a_{\text{2nd}})) / \sigma_{\Delta}$, where $\sigma_{\Delta}$ is the empirically measured standard deviation of paired canonical-action log-prob differences under `HVM4-Q8Q4` quantization noise (calibrated once on a frozen dev control set, NOT $2\sigma_{\text{quant}}$).
   - Use the **minimum** across alive hypotheses: $S_{\min} = \min_{w_i \in C_t} S_{\text{margin}}(w_i)$ (never an average that lets one overconfident hypothesis mask an uncertain one!).
   - Also check whether any cited entity/sensor/policy in $y_t$ has an **unchecked structural convention/revision dependency** at step $t = 0$.
   - If $S_{\min} > 1.0$ AND no unchecked convention/revision dependency remains -> emit `KSR_ACT(a^*)`.
   - If $S_{\min} \le 1.0$ -> do NOT act; treat as unresolved and enter probing (Step 2.3).
4. **$M \ge 2$, alive hypotheses disagree on canonical action:**
   - Compute prior-weighted cross-world disagreement (in **bits**, $\log_2$):
     $$D_t = \sum_{1 \le i < j \le M} \pi_{t,i}\,\pi_{t,j}\,\text{JS}_2\!\left(P_i(\cdot)\,\|\,P_j(\cdot)\right) \in [0, 1].$$
   - If $t < B_{\max}$ -> invoke **Tag-Free 3-Channel Candidate Proposal + Posterior World-Update Scoring** (Section 2.3).
   - If $t = B_{\max}$ -> emit `KSR_ABSTAIN_UNRESOLVED` returning the **full** surviving distribution $\{ (w_i, \pi_{t,i}, a_i) \}_{i=1}^M$ (not merely one pair).

### 2.3 Tag-Free Candidate Proposal & Corrected Evidence-Resolution Scoring (Fixes Red-Team Catch #1 & #2)

**Zero Oracle Role Tags:** Base `HFS3` data drives carry **ZERO** `HFS3_PAGE_ROLE_CALIBRATION` annotations. Every cold-start retrieval operates on raw unannotated pages and logs **full-corpus Recall@8** before fork scoring.

When hypotheses disagree (or $t=0$ triggers a mandatory convention/revision check), propose up to $|\mathcal{P}_{\text{cand}}| \le 8$ distinct unmounted pages across **3 purely observable, tag-free channels**:
1. **Channel A -- Bridge / Entity-Diff Channel (top-3):** Z-scored ColBERT 16-subkey `dp4a` MaxSim using the **intermediate/unresolved entities** extracted from $y_t$ and $(w_1..w_M)$ (e.g., `"Cedar"` in Chain 3, NOT candidate answer guesses, avoiding confirmation bias!).
2. **Channel B -- Tag-Free Structural-Convention Channel (top-3):** Extracts the **shared structural/convention anchors** present in $q$ and $y_t$ (e.g., sensor IDs, domain/region names, config filenames, unit/schema/version identifiers, glossary terms) and runs Z-scored ColBERT `dp4a` MaxSim against **unannotated** cold pages using a generic convention-anchor query (*"definition / calibration / mapping / rule / config for `<shared_anchor>`"*). In Persistent Mode only (Workload C, strictly separated from cold-start G2!), active `INSTRUMENT_BANK` entries whose **order-invariant** `obstruction_sig` matches the current pre-resolution Layer-18 state may also contribute up to 2 structural probe queries (strictly pre-resolution, frozen before holdout!).
3. **Channel C -- Temporal Revision Channel (top-2):** Finds unannotated pages sharing the top entity subkeys of already-loaded evidence $y_t$ that sit at a **strictly higher original token position / later epoch**, catching silent Rev 2 overrides across the 16K cliff.

**Corrected Page Scoring -- Separate Evidence Update, Disagreement Reduction, and Cost (ALL in bits):**
Instead of summing mismatched terms with a flipped JS sign, each shortlisted candidate page $p \in \mathcal{P}_{\text{cand}}$ (top $K_{\text{probe}} \le 4$ evaluated via serial reversible KV forks) is scored by **three separate, unit-consistent quantities**:

1. **World-Consistency Posterior Update $\pi'(p)$ (Evidence Term -- bits):**
   Evaluate two decoupled likelihoods for each world $w_i \in C_t$ via serial reversible fork:
   - **Consistency likelihood $L_{\text{ev}}(p \mid w_i)$:** Does page $p$ **logically entail or contradict** $w_i$'s stated premise/convention given already-loaded $y_t$? (Evaluated via a neutral 3-way entailment/contradiction/unrelated logit head `{ENTAILS, CONTRADICTS, NEUTRAL}`, NOT by letting a distractor page overwrite the answer!)
   - Update world posterior:
     $$\pi'_i(p) \propto \pi_{t,i} \cdot \frac{P(\text{ENTAILS} \mid y_t, p, w_i) + \gamma P(\text{NEUTRAL} \mid y_t, p, w_i)}{P(\text{CONTRADICTS} \mid y_t, p, w_i) + \gamma}.$$
   - **Evidence Gain (bits):**
     $$\text{EG}(p) = D_{\text{KL},2}\!\left(\pi'(p)\,\|\,\pi_t\right) \cdot \mathbf{1}\!\left[\max_i P(\text{ENTAILS or CONTRADICTS} \mid y_t, p, w_i) \ge \tau_{\text{rel}}\right].$$
   - Notice why a **confidently wrong distractor** or **unrelated neutral page** fails immediately: if $p$ is unrelated to the premises of $w_i$, `NEUTRAL` dominates -> $\mathbf{1}[\cdot] = 0 \implies \text{EG}(p) = 0$! If $p$ contradicts *all* worlds -> $\sum_i \pi_{t,i} P(\text{CONTRADICTS}) \to 1$ triggers `KSR_ABSTAIN_CONFLICT` instead of fake resolution!

2. **Disagreement Reduction $\Delta D(p)$ (Resolution Term -- CORRECTED SIGN, bits):**
   $$\Delta D(p) = D_t - D_{t \mid p} = D_t - \sum_{1 \le i < j \le M} \pi'_i(p)\,\pi'_j(p)\,\text{JS}_2\!\left(P_i(\cdot \mid p)\,\|\,P_j(\cdot \mid p)\right).$$
   - **Sign check:** Positive **only** when page $p$ **reduces** cross-world action disagreement (either by eliminating rival worlds $\pi'_j \to 0$ or aligning their induced actions). A polarizing page that increases or preserves disagreement yields $\Delta D(p) \le 0$ and is **penalized**, never rewarded!

3. **Two-Condition Selection & Separate Cost Reporting:**
   - **Page selection score (strictly truth/resolution only; cost NOT mixed into truth score!):**
     $$\text{Score}(p) = \text{EG}(p) + \Delta D(p), \qquad \text{subject to } \text{EG}(p) \ge \epsilon_{\text{ev}} \text{ and } \Delta D(p) > 0.$$
   - **Distinguish retrieval shortfall from certified unresolvedness:**
     - If $\mathcal{P}_{\text{cand}} = \emptyset$ or every probed page had `NEUTRAL` relevance -> emit `KSR_ABSTAIN_NO_CANDIDATE` (tracks retrieval recall separately from obstruction!).
     - If probed pages were relevant (`ENTAILS`/`CONTRADICTS`) yet $\max_p \text{Score}(p) \le \epsilon_{\min}$ and $C_t$ remains genuinely split -> emit `KSR_ABSTAIN_UNRESOLVED`.
   - **Acquisition cost** (forks, page faults, wall-clock ms, tokens) is logged identically for `CKR` and all baselines and reported as a separate Pareto axis -- never bundled into $\text{Score}(p)$ where persistent pages could cheat via lower $-\lambda \cdot \text{Cost}$.

---

## 3. Complete System Architecture: CatOS Knowability Runtime (`CKR v1`)

### 3.1 Five-Layer Architecture Diagram

```text
+======================================================================================+
|  LAYER 4: PERSISTENT INSTRUMENT COMPILER & CAUSAL DAG LIBRARY (CKR-Lib)              |
|  - Compiles verified structural probe patterns -> <=64-tok CkrInstrument records     |
|  - Stored in ISOLATED HFS3 Tenant 5 (INSTRUMENT_BANK) via hfs3_patch_cold_page       |
|    (NEVER mutates Tenant 0..3 hot/cold KV -> ZERO stale hot-window contamination!)   |
|  - Order-invariant pre-resolution obstruction_sig; zero raw answers or test labels   |
|  - Slot-matched causal audit: Valid-Shuffle (recomputed SHA-256), Neutral-Replace    |
|    (same length & RoPE slot!), and Stale-Hash tested separately                      |
+==========================================^===========================================+
                                           | compile (dev/online only; frozen on holdout)
+==========================================v===========================================+
|  LAYER 3: KNOWABILITY KERNEL SCHEDULER (CKR-Sched, zero-AVX .so via plugin ABI v1)   |
|  - Maintains M in [2..4] distinct worlds C_t + residual w_other; forbids M=1 bypass  |
|  - Shared-action intersection gate (S_min > 1.0 over calibrated sigma_Delta)         |
|  - Tag-free 3-channel candidate proposer (Bridge + Structural-Conv + Temporal-Rev)   |
|  - Posterior Evidence Gain EG(p) + Disagreement Reduction Delta_D(p) (bits)          |
|  - Separate returns: ACT | ABSTAIN_UNRESOLVED | ABSTAIN_CONFLICT | NO_CANDIDATE      |
+==========================================^===========================================+
                                           | serial fork / restore / mask
+==========================================v===========================================+
|  LAYER 2: SERIAL REVERSIBLE KV FORK ENGINE (CKR-Fork, C11 host + CUDA driver API)    |
|  - SERIAL 1-branch-at-a-time execution inside tail [832..1023] (192 slots/branch!)   |
|  - Strict per-branch caps: Q<=64 + H_i<=48 + S<=32 + A<=48 <= 192 (hard-clamped)     |
|  - Hot/sink slots [0..575] IMMUTABLE during probes; restore ONLY modified cold slot  |
|    (<= 64 slots = 3.50 MiB -> ~0.5 ms H2D) + reset seq_len to base_seq_len <= 832    |
|  - Explicit token-length attention mask for partial (<64 tok) pages (0 zero-K leak)  |
+==========================================^===========================================+
                                           | page fault / MMU load / patch / cap check
+==========================================v===========================================+
|  LAYER 1: CATOS v3.1 COGNITIVE DRIVE & MULTI-TENANT .HOLO MMU (catos_holo_fs_v31.h)  |
|  - Instant-mount SHA-256 HFS3 drives (6 tenants, 1,008 cold data pages = 65,088 toks)|
|  - ColBERT 16-subkey L18 Catalytic dp4a MaxSim (Z-scored population baseline)        |
|  - Order-Preserving Contiguous RoPE MMU (1..4 cold pages = 256 toks, ascending orig  |
|    pos -> contiguous virtual pos via fn_rope_reloc, 0 causal inversions)             |
|  - Capability-token multi-tenant isolation (Hfs3CapVerify) + live cold-page patch    |
+==========================================^===========================================+
                                           | CUDA driver PTX kernels
+==========================================v===========================================+
|  LAYER 0: HARD-CAPPED CATALYTIC GPU SUBSTRATE (catos_qwen7_v3_core.h, RTX 3060)      |
|  - Qwen2.5-7B-Instruct O_RDONLY Q8_0 weights (9.115 GB, 28L, 4 KV heads, hdim=128,   |
|    rope_theta=1e6, native 32K/extended 73,728 RoPE table, Merkle + L14 SHA locked)   |
|  - Hard-pinned 97.9% VRAM (160 MiB compositor-safe headroom)                         |
|  - Fixed 56.00 MiB (1,024-slot) BF16 KV slab: [0..63] sinks (3.50 MiB) |             |
|    [64..575] hot (28.00 MiB) | [576..831] 4 cold pgs (14.00 MiB) |                   |
|    [832..1023] 192 serial fork/query/decode slots (10.50 MiB)                        |
|  - Pure C11, 0 AVX/AVX2/BMI1/BMI2, 0 /dev/shm, 0 external hardware dependencies      |
+======================================================================================+
```

### 3.2 Exact KV Slot, RoPE, & Patch Semantics (Closing Red-Team Catch #3)

Every byte and position rule is pinned down unambiguously:

1. **Exact KV Arithmetic (`Qwen2.5-7B-Instruct`: 28 layers, 4 KV heads, `head_dim = 128`, BF16):**
   - `1` token KV = `28 * 2 (K,V) * 4 * 128 * 2 B = 57,344 B = 56.00 KiB`.
   - Sinks `[0..63]`: `64` slots = **`3.50 MiB`**.
   - Hot window `[64..575]`: `512` slots = **`28.00 MiB`**.
   - Cold page-fault window `[576..831]`: `4 x 64 = 256` slots = **`14.00 MiB`**.
   - Serial fork/query/decode tail `[832..1023]`: `192` slots = **`10.50 MiB`**.
   - **Total GPU KV Slab:** `1,024` slots = **`56.00 MiB`** exact (`0` slack; hard-capped).
   - **Full Base Snapshot (`[0..831]`, `832` slots):** **`45.50 MiB`** (`47.71 MB` decimal) in pinned host RAM (`S_owned`).
2. **Serial Fork Execution (Zero Cross-Branch Bleed, Fits Strictly Inside `192` Slots):**
   - Hypotheses $w_1, \dots, w_M$ are **NEVER** packed concurrently into `[832..1023]`.
   - Every branch evaluation runs **serially**:
     1. Base `[0..base_seq_len)` (`base_seq_len <= 832`) holds sinks + hot + active cold pages (with optional 1-slot candidate probe page in `[576..831]`).
     2. Tail `[base_seq_len..1023]` gives **at least `192` dedicated slots to ONE branch** (`Q <= 64`, `H_i <= 48`, `S <= 32`, `A <= 48`, hard-clamped before kernel launch; chat-template overhead `<= 16` tokens counted inside `Q + S`).
     3. After reading logits for branch $i$, `seq_len` resets to `base_seq_len` (masking all tail slots `>= base_seq_len`), so branch $i+1$ has **zero attention visibility** into branch $i$.
   - **Fast Differential Restore (`<= 3.50 MiB` per probe page):** Because hot/sink slots `[0..575]` are NEVER overwritten during a candidate probe, restoring after probing candidate page $p$ only restores the overwritten cold page slot(s) (`<= 64` slots = `3.50 MiB` H2D, ~`0.5--1.0 ms` on PCIe) or `<= 256` slots (`14.00 MiB`, ~`1.8--2.5 ms`) if page order shifted, plus verifying SHA-256 on audit cadence! All H2D restore times will be **empirically measured** on the local RTX 3060 in Wave 61 (never assumed).
3. **Explicit RoPE & Partial-Page Mask Semantics (Directly from `catos_holo_fs_v31.h`):**
   - Cold pages store post-RoPE K compressed in `HVM4-Q8Q4` and record their original stream token offset `orig_pos`.
   - When `hfs3_load_cold_pages_mmu` loads `1..4` cold pages, it sorts them in **strictly ascending `orig_pos`** and invokes `fn_rope_reloc` (`qwen_rope_reloc_delta_bf16`) to rotate each page's K vectors by exact `delta = virt_pos - orig_pos` onto contiguous virtual positions immediately preceding the query/hot window (note: BF16 rotation has bounded rounding $\sigma_{\text{rope}}$, absorbed into empirically measured $\sigma_{\Delta}$, while the cold-page byte archive itself stays bit-exact!).
   - **Partial-page mask (`< 64` tokens):** Any instrument or trailing page with `valid_toks < 64` carries an explicit per-slot validity bitmask `slot_valid[1024]` checked inside the attention kernel (`-inf` logit mask on invalid slots -- **never** unmasked zero-K padding!).
   - **Zero Stale Hot-Window KV on `hfs3_patch_cold_page`:** Live instrument compilation ONLY patches pages inside **isolated Tenant 5 (`INSTRUMENT_BANK`)**, which holds independent 64-token instrument pages (`hot_window` unused for Tenant 5). Tenant `0..3` data drives are NEVER silently mutated underneath an already-computed hot window!
   - **RoPE Training Range Verification:** `Qwen2.5-7B-Instruct` has native `rope_theta = 1,000,000` (`max_position_embeddings = 32,768` native, extended to `73,728` in `HFS3_ROPE_MAX` via virtual contiguous compaction where all active loaded tokens sit within `< 1,024` relative span of the query!). Wave 61 logs exact virtual positions `[virt_pos_min, virt_pos_max]` for every loaded page.

### 3.3 Exact C11 Data Structures (Header Contract: `ckr_runtime_v1.h`)

```c
#define CKR_MAX_HYPS          4U
#define CKR_MAX_STEPS         6U
#define CKR_MAX_CAND_PAGES    8U
#define CKR_MAX_FORK_PROBES   4U
#define CKR_MAX_INSTRUMENTS   128U
#define CKR_MAX_PARENTS       4U
#define CKR_FORK_BASE_SLOT    832U /* [0..575] hot, [576..831] 4 cold pgs, [832..1023] tail */
#define CKR_FORK_MAX_TOKS     192U
#define CKR_Q_MAX_TOKS        64U
#define CKR_H_MAX_TOKS        48U
#define CKR_S_MAX_TOKS        32U
#define CKR_A_MAX_TOKS        48U

typedef enum {
    CKR_DECISION_ACT                 = 1,
    CKR_DECISION_PROBE_PAGE          = 2,
    CKR_DECISION_ABSTAIN_UNRESOLVED  = 3,
    CKR_DECISION_ABSTAIN_CONFLICT    = 4,
    CKR_DECISION_ABSTAIN_NO_CAND     = 5
} CkrDecisionKind;

/* Layer 2: Explicit S_owned host-RAM snapshot for exact cold-window restore */
typedef struct {
    uint32_t  base_seq_len;          /* <= 832 slots */
    uint32_t  active_cold_pgs[4];
    uint32_t  active_cold_valid[4];  /* Valid token count (<=64) per loaded cold slot */
    uint32_t  n_active_cold;
    uint16_t *cold_k_snap;           /* [28 * 256 * 512] BF16 = 7.00 MiB host RAM */
    uint16_t *cold_v_snap;           /* [28 * 256 * 512] BF16 = 7.00 MiB host RAM */
    uint8_t   cold_kv_sha256[32];    /* Exact restore digest over [576..831] */
    uint64_t  n_forks_run;
    uint64_t  n_restores_exact;
    double    total_restore_ms;      /* Empirically measured on local RTX 3060 */
} CkrForkState;

/* Layer 3: One surviving world hypothesis w_i = (x_i, theta_i) */
typedef struct {
    uint32_t hyp_id;
    int      alive;
    int      is_adversarial_rival;   /* 1 if injected by anti-M=1 mode-collapse guard */
    uint32_t support_pages[4];
    uint32_t n_support_pages;
    float    prior_prob;             /* pi_{t,i} */
    float    post_prob;              /* pi'_{t,i}(p) */
    char     action_id[64];          /* Canonicalized action ID */
    float    action_log2p;           /* Length-normalized log2 P(action_id) */
    float    runnerup_log2p;
    float    s_margin;               /* (action_log2p - runnerup_log2p) / sigma_Delta */
    int8_t   l18_state_i8[Q7_D];     /* Pre-resolution L18 state for order-invariant sig */
} CkrWorldHyp;

/* Layer 4: Compiled persistent knowability instrument (Tenant 5 INSTRUMENT_BANK) */
typedef struct {
    uint32_t instrument_id;
    uint32_t epoch;
    uint32_t active;                 /* Frozen before holdout evaluation! */
    uint32_t parent_ids[CKR_MAX_PARENTS];
    uint32_t n_parents;
    uint32_t hfs3_page_id;           /* Physical page in Tenant 5 (separate from T0..T3!) */
    uint32_t valid_toks;             /* <= 64; unused slots masked with -inf */
    int8_t   obstruction_sig[Q7_D];  /* Order-invariant |h18(w1)-h18(w2)| pre-resolution! */
    char     probe_template[256];    /* Structural query operator (ZERO raw answers!) */
    float    verified_eg_bits;       /* Measured EG(p) on originating dev contradiction */
    uint8_t  provenance_sha256[32];  /* SHA-256 over (template + parent_ids + witness) */
} CkrInstrument;
```

---

## 4. Anti-Circularity & Adversarial Control Contract (Red-Team Hardened)

Every prior collapse in the lab (`Kauri`, `OP190`, `OP191`, Wave 60B Hop-1 hints, Wave 60B Suite 3 prompt rules) had a specific mechanical root cause. `CKR v1` enforces **8 non-negotiable anti-cheat invariants**:

1. **Zero Oracle Role Tags in Cold-Start Drives:** Base `HFS3` data drives have **no** `CALIBRATION`/`BRIDGE`/`OVERRIDE` role tags. Full-corpus **Recall@8** on unannotated pages is reported separately from fork-scoring accuracy.
2. **Zero Domain Rules in Prompts or C Code:** No `"probe the OK sensor"`, no `"relay station"` Hop-1 query templates, no hardcoded `-9` template strips, no task-specific lookup tables.
3. **Explicit Adversarial Negative Controls on `Score(p)`:** Before trusting Workload A results, verify on a dedicated control battery that `Score(p)` rejects: (a) length/position-matched neutral pages, (b) confidently-wrong answer-assertion distractors, (c) polarizing pages that preserve disagreement, and (d) candidate-token-echo distractors.
4. **Full External Baselines at Matched Budgets (Closing Red-Team Catch #5):** Every workload scores `CKR` side-by-side against:
   - `B0`: Hot-Only (`576`-slot VRAM cap, no `.holo` paging)
   - `B1`: Greedy 1-Hop ColBERT `dp4a` MaxSim (`HFS3`, top-4 pages, 0 forks)
   - `B2`: **Matched-Budget Flat Beam-2 Retrieval** (identical page-fault & compute spend, no `EG`/`Delta_D` scoring, no convention channel, no abstention)
   - `B3`: **Static Policy + Few-Shot Prompt** (strong zero-shot policy + abstention rule + dev exemplars matching instrument token budget, 0 forks)
   - `B4`: **Persistent Raw-Memory Baseline** (Workload C only: stores raw solved dev Q/A / snippets as cold pages with identical feedback, budget, and retrieval channel, **without** `obstruction_sig` or causal parent DAG!)
   - `B5`: **Suppressed-Feedback CKR** (freezes page selection before observing fork updates)
5. **Airtight 5-Arm Causal-Parent Ablation (Workload C, Closing Kauri Trial-57 & Position-Shift Confounds):**
   - `Arm A (Full)`: Persistent CKR with compiled instruments `I` and valid `parent_ids` + `provenance_sha256`.
   - `Arm B (Valid-Shuffle)`: Identical length & RoPE slot position, unrelated valid `parent_ids` with **recomputed valid `provenance_sha256`** (isolates semantic parent dependence from hash-validation failure!).
   - `Arm C (Neutral-Replace)`: Identical length & RoPE slot position, instrument page replaced by a neutral placeholder page (isolates instrument content from RoPE position shift / attention dilution!).
   - `Arm D (Stale-Hash)`: Shuffled `parent_ids` with un-recomputed hash (separately verifies integrity check!).
   - `Arm E (Cross-Parent Negative Control)`: Instrument compiled from domain pattern `P1` injected on a query requiring `P2` (must NOT help).
6. **Strict Pre-Resolution Freezing & Zero Holdout Leakage:**
   - All hyperparameters ($\sigma_{\Delta}$, $\tau_{\text{rel}}$, $\epsilon_{\text{ev}}$, $\epsilon_{\min}$), all `obstruction_sig` vectors, and all `INSTRUMENT_BANK` entries + revocation decisions are **frozen on a disjoint dev split** before touching holdout queries/entities/repos.
   - Content audit scans every compiled `probe_template` for held-out entity strings or answer tokens (fail-closed if any appear!).
7. **Abstention Scoring Symmetry:** Unresolvable/conflict queries (`A4`) and resolvable queries (`A1..A3`) are scored jointly with explicit **Selective Accuracy + F1 on Abstention + Brier/Log-Loss**, so a system can NEVER game `G2` or `G3` by over-abstaining!
8. **Mandatory Telemetry on Mode Collapse:** Every run logs `M` distribution, `singleton_rate` (how often the anti-`M=1` guard fired), `immediate_act_accuracy`, `confident_wrong_rate`, `Recall@8`, `NO_CANDIDATE` vs `UNRESOLVED` split, paired McNemar / bootstrap 95% CIs, and verbatim per-case misses.

---

## 5. Four Progressive Workloads (From Live Proof to Real Compounding)

### 5.1 Workload A (Phase 1 -- Live 64K Unannotated Multi-Hop + Calibration + Revision + Abstention Drive)

Built on a fresh, **100% unannotated `65,088`-token `HFS3` Cognitive Drive** (`1,008` cold pages of 12-domain messy prose; separate `16`-query dev split for calibrating $\sigma_{\Delta}$ and thresholds, plus a **disjoint `80`-query held-out test split** with **distinct needles per query** to prevent base-rate inflation!):

- **A1 -- Unhinted 3-Hop & 4-Hop Bridge Chains (`n = 24` test):** Model generates its own intermediate hops; high-lexical-overlap decoys at every hop (closing Wave 60B Chain 3's bridge-520 miss across 24 unseen chains).
- **A2 -- Tag-Free Structural-Convention / Calibration Tasks (`n = 20` test, `20` distinct unannotated convention pages):** Target query asks for a decision whose direct data page gives observation $Y$ citing a structural anchor (e.g., sensor/region/protocol ID), while a **distinct, unannotated** convention page $C$ buried 20K--50K tokens away defines polarity/alias/unit mapping ($I(X;Y)=I(X;C)=0,\; I(X;Y,C)=1$ bit, while $I(\text{anchor}(Y); \text{page}(C)) > 0$). Scored strictly on **exact task answer accuracy** (abstaining counts as WRONG on `A2`!).
- **A3 -- Cross-16K-Cliff Temporal Revision Overrides (`n = 16` test):** Multi-seed extension of Wave 60B Chain 4 (`n=1 -> n=16`), testing `Rev 1` vs `Rev 2`/`Rev 3` separated across the `16,384`-token cliff.
- **A4 -- Genuinely Unresolvable / Contradictory Queries (`n = 20` test):** `10` queries with missing convention page $C$ (omitted -> true return `KSR_ABSTAIN_UNRESOLVED` / `NO_CANDIDATE`) + `10` queries with contradictory same-epoch records (`KSR_ABSTAIN_CONFLICT`).

### 5.2 Workload C (Phase 2 -- Cross-Session Compounding Flywheel Gate)

A sequence of `4` escalating **entity-disjoint** operational rounds (`R1 -> R2 -> R3 -> R4`, `n = 24` unseen queries per round = `96` total queries) on persistent `HFS3` drives (`Tenant 0..3` data + `Tenant 5` `INSTRUMENT_BANK`), with **identical difficulty/hint rules across rounds** (no free extra hints in `R3/R4`!):
- `R1` (dev/train exposure): Discovers structural convention-lookup operator `I1`.
- `R2` (dev/train exposure): Discovers temporal-override check operator `I2`.
- `R3` (held-out unseen entities): Composes `I1 + I2` across a 3-hop bridge.
- `R4` (held-out unseen entities): Introduces revoked/conflicting conventions requiring conflict detection + abstention.
- Scored across **all 7 arms**: `Cold-Greedy (B1)`, `Static-FewShot (B3)`, `Persistent-RawMemory (B4)`, `Cold-CKR`, `Persistent-CKR (Arm A)`, `Valid-Shuffle (Arm B)`, and `Neutral-Replace (Arm C)` -- with identical feedback exposure for `B4` and `Persistent-CKR`!

### 5.3 Workload B (Phase 3 -- Real Multi-Cause Codebase Debugging on `HFS3`, Bridging `LATENT-BUILD-1`)

Directly bridges `NEON-20261222223720` onto live CatOS without waiting for an external `Qwen3.5` port:
- Ingests `>= 8` disjoint real/counterfactual multi-file software repo families (`2` dev, `>= 6` held-out test, `32K--64K` tokens per repo) into instant-mount `HFS3` drives.
- **Anti-Contamination Rule:** Uses counterfactual/modified repo forks where base `Qwen2.5-7B-Instruct` parametric accuracy without pages is verified `<= 55%`, strips answer-bearing commit messages/comments, balances hypothesis order, and holds the late failure log `e` verbatim identical across counterfactual pairs!

### 5.4 Workload D (Phase 4 -- Future Optional Onboarding Bridge for Compass & Primon)

**NOT built until Workloads A, C, and B clear `CKR-G0..G6`.**
- Once `CKR-Sched` ships as `plugin_ckr_sched.so` (`catos_plugin_abi.h`), Compass (`LowRankPhaseAdapter` / Maple probes) and Primon (`PRIMON.pdf` p. 19 hidden Gaussian vs Eisenstein vs unknown-3rd-family refusal) can each plug in as an independent `CatosPluginDescriptor` probe provider with **zero edits** to their existing research folders.

---

## 6. Phased Implementation Plan, Falsification Gates (`CKR-G0..G6`), & Kill Criteria

### 6.1 Concrete Wave Schedule (Owned Paths under `neo_catalytic_bridge/`)

| Wave / Phase | Concrete Files & Deliverable | Runtime Target |
|---|---|---|
| **Wave 61 (Phase 1)** | `ckr_runtime_v1.h`, `qwen7b_wave61_ckr_v1_server.c`, `run_wave61_ckr_workload_a.py` -- Live RTX 3060 `CKR-Fork` (serial 192-slot + differential cold restore + empirical H2D timing) + `CKR-Sched` + negative-control validator + **Workload A** (`80` held-out queries + `16` dev calibration) vs `B0/B1/B2/B3/B5` | ~10--15 min RTX 3060 |
| **Wave 62 (Phase 2)** | `qwen7b_wave62_ckr_persistent_lib.c`, `run_wave62_ckr_workload_c.py` -- Adds `CKR-Lib` live `hfs3_patch_cold_page` into isolated Tenant 5 + 5-arm causal-parent ablation (`Valid-Shuffle`, `Neutral-Replace`, `Stale-Hash`, `Cross-Parent`) + `Persistent-RawMemory (B4)` on **Workload C** | ~12--18 min RTX 3060 |
| **Wave 63 (Phase 3)** | `plugin_ckr_sched.so` (`catos_plugin_abi.h`) + `run_wave63_ckr_real_repos_workload_b.py` -- Real/counterfactual multi-cause OSS repo debugging (**Workload B**) on instant-mount `HFS3` drives | ~12--18 min RTX 3060 |
| **Phase 4 (Decision)** | Present verified `CKR-G0..G6` ledger + 95% CIs to owner -> decide whether to onboard Compass & Primon via Workload D | User decision gate |

### 6.2 Frozen Falsification Gates (`CKR-G0` through `CKR-G6`, All Percentage Gaps = Percentage Points!)

Every gate fails closed (`INV-018`) and reports paired 95% bootstrap confidence intervals alongside exact counts:

- **`CKR-G0` (Substrate Integrity, Hard Cap, & Negative Controls):** `0` AVX/AVX2/BMI1/BMI2 insns (`objdump`), `0` `/dev/shm`, `0` weight Merkle / Layer-14 SHA-256 drift, `OOM rc in {2, 304}` on `112 MiB` / `8K` / `32K` / `64K`, `100%` bit-exact cold-slot KV SHA-256 restore, `0` causal RoPE inversions, `0` cross-tenant bleed, AND `Score(p)` rejects `>= 90%` of neutral/wrong-assertion/polarizing distractor controls.
- **`CKR-G1` (Unhinted Multi-Hop Bridge -- Workload A1, `n=24`):** `CKR` achieves `>= 20/24` (`>= 83.3%`) exact answer accuracy AND beats Greedy ColBERT (`B1`) by `>= +30` percentage points (pp).
- **`CKR-G2` (Tag-Free Structural Calibration -- Workload A2, `n=20`):** With **ZERO role tags** and **empty instrument bank**, `CKR` achieves `>= 16/20` (`>= 80.0%`) exact answer accuracy (abstention = miss), reports full-corpus `Recall@8`, AND beats **both** Greedy ColBERT (`B1`) and Matched-Budget Flat Beam-2 (`B2`) by `>= +25` pp.
- **`CKR-G3` (Temporal Revision + Honest Abstention -- Workload A3 `n=16` & A4 `n=20`):** `>= 14/16` (`>= 87.5%`) cross-16K-cliff revisions AND `>= 17/20` (`>= 85.0%`) exact abstentions (`ABSTAIN_UNRESOLVED`/`CONFLICT`/`NO_CAND`) with valid witness sets while maintaining `<= 10%` false abstention rate on `A1..A3`.
- **`CKR-G4` (Feedback & Static-Prompt Dominance):** `CKR` beats **both** Suppressed-Feedback (`B5`) AND Static Policy + Few-Shot (`B3`) by `>= +20` pp on `A1 + A2`.
- **`CKR-G5` (Cross-Session Compounding & Airtight Causal Parent Rescue -- Workload C, `n=48` held-out `R3+R4`):** `Persistent-CKR (Arm A)` achieves **BOTH** `>= 85%` accuracy AND beats `Cold-CKR`, `Static-FewShot (B3)`, AND `Persistent-RawMemory (B4)` by `>= +15` pp (OR achieves `>= 2.0x` fewer GPU forks at non-inferior `>= 85%` accuracy vs all three), AND **both** `Valid-Shuffle (Arm B)` and `Neutral-Replace (Arm C)` drop by `>= 15` pp (paired McNemar $p < 0.05$).
- **`CKR-G6` (Real/Counterfactual Multi-Cause Repo Transfer -- Workload B, `>= 6` held-out repos):** With base parametric accuracy verified `<= 55%` without pages, `CKR` achieves `>= 70%` balanced pair accuracy AND beats `B1`, `B2`, and `B3` by `>= +15` pp.

### 6.3 Explicit Kill Criteria (Fail-Closed, No Post-Hoc Tuning)

1. **Wave 61 Kill (`CKR-G0` / `CKR-G2`):** If `Score(p)` fails negative-control rejection OR tag-free `CKR` fails to beat Matched-Budget Flat Beam-2 (`B2`) by `>= +25` pp on `A2` -> **STOP.** Do NOT tune thresholds on test queries; diagnose whether the bottleneck is `Recall@8` (structural-anchor proposal) vs live 7B entailment calibration, redesign on a fresh drive, or kill the branch.
2. **Wave 62 Kill (`CKR-G5`):** If `Persistent-CKR` ties `Persistent-RawMemory (B4)` or `Static-FewShot (B3)`, OR survives `Valid-Shuffle (Arm B)` / `Neutral-Replace (Arm C)` -> **STOP.** Record honestly that `.holo` instrument structure did not beat ordinary memory; do NOT onboard Compass or Primon.
3. **Wave 63 Kill (`CKR-G6`):** If real/counterfactual repos fall below `70%` pair accuracy or fail to beat `B2` by `>= +15` pp -> **STOP** and report the exact prose-to-codebase transfer gap.

---

## 7. Quick-Start Discovery & Continuity Reference (For Any Future Agent)

If you are picking up this work in a fresh session, start here:

1. **Read-Only CatOS v3.0/v3.1 Headers to Reuse (NEVER modify):**
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/include/catos_qwen7_v3_core.h`
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/include/catos_holo_fs_v31.h`
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/include/catos_plugin_abi.h`
2. **Working Live Baseline Engine to Fork From (Wave 60B):**
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/qwen7b_wave60b_multihop_64k_multitenant_neo.c`
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave60b_multihop_multitenant_neo.py`
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave60b_multihop_multitenant_neo_results.json`
3. **Synthesized Knowability Reference Reports (Read-Only):**
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/Geometry_of_Knowability.pdf` (pp. 7, 11--13)
   - `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/primon_synthesis/output/pdf/PRIMON.pdf` (pp. 4, 16, 18--19)
   - `THOUGHT/LAB/_refactor/handoffs/NEON-20261222223720.md` (`LATENT-BUILD-1` architecture & `S_owned`/`W_cat` discipline)
4. **Hardware, Weights, & Build Hygiene:**
   - **Repo venv Python (absolute path):** `"/run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python"`
   - **Cached 9.115 GB Qwen2.5-7B weights:** `LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model/{qwen7b_catos_packed.bin, qwen7b_catos_meta.json, tokenizer.json}` (`merkle0=2d1e653d4579720e`)
   - **RTX 3060 Safety Check before GPU runs:** Verify `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` > `9500` MiB; keep `TARGET_HEADROOM = 160 MiB` (`~97.9%` VRAM) so the desktop compositor never triggers OS `SIGKILL` (`RC=137`).
   - **Mandatory C11 flags:** `-O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Wall -Wextra -Werror` (`0` AVX/BMI verified by `objdump`).
   - **Mandatory Hygiene:** Pure 7-bit ASCII in all `.c`/`.py` sources (`NON_ASCII_TOTAL=0`), zero `/dev/shm`, pass `py_compile -B -O -W error`, `tools/frame_lint.py`, `tools/moonshot_lint.py`, `tools/canon_lint.py`, and stage/commit ONLY explicit owned files via `git add -N` + `git commit --only` so peer staged work is never swept in.

---

## 8. Adversarial Red-Team Closure Log

Before freezing this design, two independent adversarial red-team passes (`worker_ref` `2c03fec553b8fd546027` and `0a2136baf256036930a4`, `helper_count=0`) audited the v0 draft and forced **7 concrete architectural corrections**, all resolved above:

1. **Removed oracle `HFS3_PAGE_ROLE_CALIBRATION` tags** from cold-start drives; separated statistical answer-independence ($I(X;C)=0$) from structural addressability ($I(\text{anchor}(Y);\text{page}(C))>0$) and added mandatory full-corpus `Recall@8` reporting.
2. **Replaced flawed `CSS(p)` formula** (which had a flipped `+beta * post-p JS` sign rewarding persistent disagreement and no truth/consistency check against confidently-wrong distractors) with decoupled **Posterior Evidence Gain `EG(p)`** + **Disagreement Reduction `Delta_D(p) = D_t - D_{t|p}`** (both in bits) + mandatory distractor negative controls + separate cost reporting.
3. **Corrected `CkrForkState` arithmetic & serial fork semantics:** fixed `832`-slot size (`45.50 MiB` = `47.71 MB` decimal), switched to **differential cold-slot restore (`<= 14.00 MiB` / `3.50 MiB` single-slot)** leaving hot/sink `[0..575]` immutable, mandated **serial 1-branch-at-a-time execution** inside the `192` tail slots (`Q<=64, H<=48, S<=32, A<=48`), and required `-inf` masking on partial (`< 64`-tok) pages.
4. **Closed `M=1` mode-collapse bypass:** forbade early-act on singleton hypotheses, mandated adversarial rival / convention injection, replaced `2*sigma_quant` with empirically calibrated paired $\sigma_{\Delta}$ under worst-case `S_min`, and added mode-collapse telemetry.
5. **Isolated `hfs3_patch_cold_page` to Tenant 5 (`INSTRUMENT_BANK`):** eliminates stale hot-window KV contamination on data tenants `0..3`, and made `obstruction_sig` order-invariant and strictly pre-resolution.
6. **Hardened Workload C external baselines & causal-parent controls:** added `Static-FewShot (B3)` and `Persistent-RawMemory (B4)`, closed `G5`'s gameable fork-only OR disjunction, separated `Valid-Shuffle` (recomputed SHA-256) and `Neutral-Replace` (identical RoPE slot) from `Stale-Hash`, and froze auto-revocation before holdout.
7. **Hardened Workload B anti-contamination & gate units:** required counterfactual/post-cutoff repos with verified `<= 55%` base parametric prior, standardized all gate deltas to explicit percentage points (pp) with paired 95% CIs, and separated `NO_CANDIDATE` from certified `UNRESOLVED`.

---

## Next-Step Contract

```text
carrier: catalytic_tape
geometry: surviving-world sets C(y) and order-invariant Layer-18 obstruction signatures over unannotated 64K+ HFS3 .holo virtual memory
tape-native loop: mount HFS3 drive -> extract surviving hypotheses C(y) with anti-M=1 guard -> propose tag-free 3-channel candidates -> borrow 192 serial GPU KV slots to score posterior evidence gain EG(p) and disagreement reduction Delta_D(p) -> bit-exact differential cold-slot KV restore -> commit resolving/calibration page or abstain -> compile verified structural instrument into isolated Tenant 5 via hfs3_patch_cold_page
repro: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave60b_multihop_multitenant_neo.py
hardware dependency: optional
```
