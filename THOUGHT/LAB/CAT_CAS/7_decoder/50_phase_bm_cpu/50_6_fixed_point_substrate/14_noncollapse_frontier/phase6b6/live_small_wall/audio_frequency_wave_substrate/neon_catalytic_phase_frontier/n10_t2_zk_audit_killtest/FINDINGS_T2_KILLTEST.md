# Stage N10 Track T2 Findings -- Time-Boxed Blind ZK-Bug-Tracker Recall Kill Test

**Branch:** `neon/catalytic-phase-frontier`  
**Assigned Directory:** `n10_t2_zk_audit_killtest/`  
**Prime Fields Evaluated:**
- **BN254 scalar field:** $p_{\text{BN254}} = 21888242871839275222246405745257275088548364400416034343698204186575808495617$ (254-bit)
- **BabyBear:** $p_{\text{BB}} = 2^{31} - 2^{27} + 1 = 2013265921$ (31-bit)
- **KoalaBear:** $p_{\text{KB}} = 2^{31} - 2^{24} + 1 = 2130706433$ (31-bit)  
**Hardware / Toolchain:** AMD Ryzen 9 5900X (capped strictly to $\le 4$ POSIX threads in C99 accelerator), `gcc 15.2.0` (`-O3 -Wall -Wextra -Werror -shared -fPIC -pthread`), Python 3.14.4.  
**Final Kill-Test Recommendation:** **`KILL`** ("do not build a standalone ZK auditing tool"; the money question -- whether agent-assisted manual review can earn bounties -- remains unanswered without a live, in-scope audit contest).

> **Evidence-Quality Caveats (Stage N10 Closure -- Strategist Audit `#28`, mirrored verbatim from `evidence_t2.json::evidence_quality_caveats`):**
> - **Self-reconstructed toy corpus (`587` total lines of circuit source, ~21 lines/case):** All 28 cases (20 vulnerable + 8 safe controls) were re-written from public bug descriptions by the **same agent** that authored `zk_auditor_n10.py`. They are toy re-creations, not the original upstream production circuits.
> - **Self-graded recall (`recall_is_self_graded: true`):** While `19/20` recall, `0/8` FP, and `19/19` independently verified forged witnesses are mechanically valid on this corpus, the same author wrote both the corpus and the auditor, so these metrics **cannot** establish an edge over existing tools on real upstream code.
> - **Documentation-only baseline comparison:** The `Circomspect`, `Picus`, and `Picus+LLZK` figures are drawn from published papers and tool documentation; neither tool was executed head-to-head on this corpus.
> - **Effect on verdict -- none on tool-building, money question open:** `KILL` stands strictly as **"do not build a standalone ZK auditing tool"** (the moat was never the algebraic solver; Class A is covered by `Circomspect + Picus`, and Class B requires a real Rust `SymbolicAirBuilder` frontend plus a compiled backend). Whether **agent-assisted manual review** can earn bounties is **not answered** by this kill test -- the only honest test of that is a time-boxed entry into one live, in-scope audit contest (a user decision, not a lab track).

---

## 1. Executive Summary & Ruthless Verdict

We constructed a self-reconstructed, frozen, name-blinded 28-case toy benchmark (`corpus_zk_bugs/blind/`: **20 reconstructed historical ZK bug patterns + 8 safe controls**, 587 lines of circuit source total, split evenly between **Class A Circom/R1CS** and **Class B Plonky3/SP1/OpenVM/Halo2 AIR & LogUp**), built a hybrid **Static IR Analyzer + Concrete Finite-Field Witness Forgery Engine** (`zk_auditor_n10.py` + 4-thread C99 small-field accelerator `ff_witness_forge.c`), and mechanically verified witness correctness and scaling through four gates in `verify_t2.py`. Because the same agent authored both the 587-line corpus and the auditor, recall is **self-graded** and the `Circomspect`/`Picus`/`Picus+LLZK` baseline counts come from published documentation rather than head-to-head execution.

### Headline Verified Metrics (`evidence_t2.json`)

| Slice | Vulnerable / Safe | Forged-Witness Recall | Forged-Witness FP Rate | Static-Only Recall | Static-Only FP Rate | `Circomspect` (documented) | `Picus` PLDI'23 (documented) | `Picus+LLZK` '25 (documented) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Class A (Circom / R1CS, BN254)** | 10 V / 4 S | **10 / 10 (100.0%)** | **0 / 4 (0.0%)** | 8 / 10 (80.0%) | 2 / 4 (50.0%) | 5 F + 3 P | 8 F + 1 P *(9 F w/ BitSplit'24)* | 9 F |
| **Class B (Plonky3 / SP1 / OpenVM / Halo2 AIR)** | 10 V / 4 S | **9 / 10 (90.0%)** | **0 / 4 (0.0%)** | 7 / 10 (70.0%) | 1 / 4 (25.0%) | 0 / 10 (N/A) | 0 / 10 (N/A) | 5 F + 2 P |
| **Combined Blind Corpus** | **20 V / 8 S** | **19 / 20 (95.0%)** | **0 / 8 (0.0%)** | **15 / 20 (75.0%)** | **3 / 8 (37.5%)** | 5 F + 3 P | 8 F + 1 P | 14 F + 2 P |

*(F = full catch; P = partial catch / requires manual modeling or emits non-specific warning. Combined `Circomspect + Picus (2023 + BitSplit 2024)` already catches **10 / 10 (100%)** on Class A.)*

### Four Hard Verification Gates (`verify_t2.py` -- ALL PASS)

1. **Anti-Leakage Gate (`PASS`):** Zero references to `ground_truth_manifest.json`, `build_corpus_t2`, internal IDs, or historical bug names in `zk_auditor_n10.py` / `ff_witness_forge.c`; all 28 blind source files match frozen SHA-256 digests and contain zero comments or bug/fix strings.
2. **Independent Raw-Equation Verification Gate (`PASS`):** An independent Python AST evaluator (zero shared code with `PolyFp`) re-parsed every raw `.circom` and `.rs` file, confirming **28 / 28** honest witnesses `w_1` and **19 / 19 (100.0%)** forged witnesses `w_2` satisfy 100% of raw polynomial equations mod $p$ AND exact LogUp pole-residue balance + 256 independent Python Schwartz-Zippel trials + 2,048 C99 Schwartz-Zippel trials.
3. **Oblivious Alpha-Renaming Invariance Gate (`PASS`):** Bijectively replacing every variable/signal/column with opaque tokens `z_000 .. z_NNN` across all 28 cases yielded the **exact same 19 / 20 forged detections and 0 / 8 FP** (proving zero variable-name dependence in the algebraic engine).
4. **Honest Scaling Stress Benchmark (`PASS` -- exposes scaling wall):** Scaling a 5-column BabyBear AIR from $T=4$ to $T=32$ rows revealed **$O(T^{3.1})$ safe-control blowup** (`69 ms` at $T=4$ $\to$ `39,487 ms` at $T=32$ for just 160 variables).

### Why the Ruthless Verdict is **`KILL`** ("Don't Build a Tool"; Money Question Unanswered)

Even though our prototype achieved **19/20 (95.0%) self-graded recall, 19/19 (100%) mechanically verified forged witnesses, and 0/8 (0.0%) FP** on this self-reconstructed 587-line corpus, applying Opus 5.5's anti-rendered-wall standard yields an unambiguous **`KILL`** for building a standalone ZK auditing tool:

0. **Self-graded toy benchmark cannot prove a real-world edge:** Both the 28 toy re-creations (~21 lines/case) and `zk_auditor_n10.py` were written by the same agent, and `Circomspect`/`Picus`/`Picus+LLZK` were compared via documentation rather than executed head-to-head. The high recall measures internal consistency on the reconstructed corpus, not an external benchmark win.
1. **Class A (Circom/R1CS) has ZERO defensible edge:** `Circomspect + Picus (PLDI 2023 + BitSplit CAV 2024)` already cover **10 / 10 (100%)** of these Class A bug classes per published documentation and handle real multi-thousand-constraint Circom codebases via mature compiler + SMT/BitSplit frontends.
2. **Class B's apparent 9/10 vs 5-7/10 gap against documented `Picus+LLZK` does NOT survive contact with real production Plonky3/SP1 codebases without multi-week infrastructure rebuilding:**
   - **Frontend gap:** Real SP1 / OpenVM / Plonky3 crates use Rust traits (`SP1AirBuilder`, `SubAir`, `#[derive(AlignedBorrow)]`, macros, `Word<AB::Var>`), not our clean textbook `.rs` subset. Parsing real repos requires hooking Plonky3's Rust `SymbolicAirBuilder` directly (rebuilding Veridise's `air-llzk` pipeline).
   - **Scaling wall:** Our own scaling test proves pure-Python perturbation-propagation hits **39.5 s at just 160 variables ($T=32$ safe AIR)**; real SP1 chips (50-250 columns $\times$ 16-64 rows = 1,000-16,000 vars) would time out without a compiled C++/Rust solver or `cvc5`/BitSplit backend.
   - **Protocol-layer blind spot (`B-V10`):** Our auditor **honestly missed `B-V10`** (the Soukhanov & Kilic Plonky3/SP1 Fiat-Shamir observation omission), where AIR `eval()` polynomials are locally 100% sound. The actual highest-payout Plonky3/SP1 critical bugs in 2024-2025 (Fiat-Shamir transcript omissions, FRI final-poly degree bounds, Rust$\leftrightarrow$Gnark FFI recursion wraparound) sit *outside* local AIR polynomial uniqueness checking.
   - **Tooling EV vs live-contest money question:** Veridise already runs `Picus+LLZK` on SP1 for Succinct, so funding a standalone solver clone has negative EV vs T1. Meanwhile, the **money question** (whether agent-assisted manual code review can earn bounties) is **not answered** by this synthetic benchmark; the only honest test of that is one time-boxed entry into a live, in-scope audit contest (strictly a user decision, not a lab track).

**One narrow technical insight preserved (without funding T2):** The sole non-redundant mathematical capability demonstrated here is **joint cross-table LogUp pole-cancellation & domain-tag forgery (`B-V7`, `B-V8`)** over BabyBear/KoalaBear. If anyone ever audited a Plonky3 zkVM manually, checking LogUp send-multiplicity booleanity/cancellation via a thin Rust `SymbolicAirBuilder` hook is the only component worth salvaging.

---

## 2. Frozen Blind Corpus & Complete Per-Case Results

All 28 blind cases were shuffled deterministically (`seed=20261204`) into neutral IDs `case_01`..`case_28` with comments, bug titles, and provenance stripped. Ground truth was sealed in `corpus_zk_bugs/ground_truth_manifest.json` and read only by `verify_t2.py`.

### Class A -- Circom / R1CS over BN254 (10 Vulnerable + 4 Safe Fixed Controls)

| ID (Blind) | Historical Source / Bug Family | Label | Auditor Verdict | Strategy | Concrete Forgery (`w_1` $\to$ `w_2`, identical fixed I/O) | Time (ms) | `Circomspect` | `Picus` |
|---|---|---|---|---|---|---:|---|---|
| **A-V1** (`case_26`) | `0xPARC`: MiMC `<--` without `===` | Vuln | **CONFIRMED** | `S1_zero_support_target` | `out`: `4107` $\to$ `4108` | 0.10 | CATCH | CATCH |
| **A-V2** (`case_10`) | `0xPARC`: `IsZero` missing `in*out===0` | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `out`: `0` $\to$ `1` (`inv`: $7^{-1} \to 0$) | 0.26 | CATCH | CATCH |
| **A-V3** (`case_24`) | `0xPARC`: Circom-Pairing unused `lt.out` | Vuln | **CONFIRMED** | `S5_perturb_and_propagate` | `(q,r)`: `(3,2)` $\to$ `(2,7)` (`lt.out=0`) | 39.71 | CATCH | CATCH |
| **A-V4** (`case_21`) | `0xPARC`: Dark Forest v0.3 missing range check before `LessThan` | Vuln | **CONFIRMED** | `S5_perturb_and_propagate` | `(q,r)`: `(3,2)` $\to$ `(4, p_{\text{BN254}}-3)` (`lt.out===1` passes!) | 33.09 | PARTIAL | CATCH |
| **A-V5** (`case_05`) | `0xPARC`: `circomlib` `Num2Bits(254)` alias bug | Vuln | **CONFIRMED** | `S4_bit_decomposition_aliasing` | `bits`: `bits(42)` $\to$ `bits(42 + p_{\text{BN254}})` | 689.29 | PARTIAL | PARTIAL *(BitSplit: CATCH)* |
| **A-V6** (`case_22`) | `0xPARC`: `circom-ecdsa` unconstrained limb packing | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `lo`: `44` $\to$ `45`, `hi` wraps mod $p$ | 0.26 | PARTIAL | CATCH |
| **A-V7** (`case_23`) | `0xPARC`: MACI 1.0 / `MerkleMux` missing `s*(1-s)===0` | Vuln | **CONFIRMED** | `S3_symbolic_elim_cantor_zassenhaus` | `s`: `0` $\to$ $-5/4 \bmod p$, `(outL,outR)`: `(3,7)` $\to$ `(-2,12)` | 1.69 | MISS | CATCH |
| **A-V8** (`case_02`) | `0xPARC`: StealthDrop nondeterministic nullifier ($sk$ vs $-sk$) | Vuln | **CONFIRMED** | `S3_symbolic_elim_cantor_zassenhaus` | `nullifier`: `107` $\to$ `93` (`sk`: $7 \to p-7$) | 1.26 | MISS | CATCH |
| **A-V9** (`case_15`) | `0xPARC`: Unconstrained zero-divisor `out*b===a` | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `out`: `0` $\to$ `1` at `(a,b)=(0,0)` | 0.10 | CATCH | CATCH |
| **A-V10** (`case_03`) | `0xPARC`: Tornado/Semaphore unconstrained public input | Vuln | **CONFIRMED** | `S1_zero_support_target` | `recipient`: `12345` $\to$ `12346` (all constraints unchanged) | 0.09 | CATCH | MISS |
| **A-S1** (`case_14`) | Safe control: canonical `IsZero` (uses `<--`) | Safe | `STATIC_WARNING_ONLY` | -- | *None (0 FP on forgery; static `<--` warn)* | 1.40 | SAFE/WARN | SAFE |
| **A-S2** (`case_25`) | Safe control: `LessThan(4)` w/ `Num2Bits(4)` | Safe | `CLEAN` | -- | *None (0 FP)* | 91.20 | SAFE/WARN | SAFE |
| **A-S3** (`case_11`) | Safe control: `MerkleMux` w/ `s*(1-s)===0` | Safe | `CLEAN` | -- | *None (0 FP)* | 45.07 | SAFE | SAFE |
| **A-S4** (`case_09`) | Safe control: `DivMod` w/ range checks + `lt.out===1` | Safe | `STATIC_WARNING_ONLY` | -- | *None (0 FP on forgery; static `<--` warn)* | 4925.87 | SAFE/WARN | SAFE |

### Class B -- Plonky3 / SP1 / OpenVM / Halo2 AIR & LogUp over BabyBear / KoalaBear (10 Vulnerable + 4 Safe Fixed Controls)

| ID (Blind) | Historical Source / Bug Family (Field) | Label | Auditor Verdict | Strategy | Concrete Forgery (`w_1` $\to$ `w_2`, identical fixed I/O) | Time (ms) | `Picus+LLZK` '25 |
|---|---|---|---|---|---|---:|---|
| **B-V1** (`case_07`) | SP1/Plonky3: missing `assert_bool(is_real)` (BabyBear) | Vuln | **CONFIRMED** | `S5_perturb_and_propagate` | `is_real`: `[1,1,0,0]` $\to$ `[2,0,0,0]`, `acc_r3`: `30` $\to$ `20` | 10.61 | CATCH |
| **B-V2** (`case_27`) | Plonky3/SP1: missing `when_first_row` anchor (KoalaBear) | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `state_r0`: `1` $\to$ `1025895691`, `out_r3`: `104` $\to$ `105` | 0.27 | CATCH |
| **B-V3** (`case_20`) | OpenVM/Plonky3: `is_real==0` padding-row leakage (KoalaBear) | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `sq_val_r2`: `0` $\to$ `1`, `total_r3`: `13` $\to$ `14` | 0.73 | CATCH |
| **B-V4** (`case_19`) | Plonky3/SP1: row-local ALU check inside `when_transition` (BabyBear) | Vuln | **CONFIRMED** | `S1_zero_support_target` | `c_r3` (last row): `44` $\to$ `45` | 0.13 | PARTIAL |
| **B-V5** (`case_01`) | SP1 BabyBear ALU carry / limb range omission (`GHSA-f77q-r5qm-w4m8` class) | Vuln | **CONFIRMED** | `S3_symbolic_elim_cantor_zassenhaus` | `(carry_r0, out_lo_r0)`: `(1, 14464)` $\to$ `(0, 80000)` | 1.06 | CATCH |
| **B-V6** (`case_04`) | OpenVM/SP1 KoalaBear timestamp monotonicity wraparound mod $p$ | Vuln | **CONFIRMED** | `S5_perturb_and_propagate` | `clk`: `[100,101,102,103]` $\to$ `[100, 2, 102, 103]` | 1.18 | PARTIAL |
| **B-V7** (`case_06`) | Plonky3/SP1 LogUp multiplicity cancellation (BabyBear) | Vuln | **CONFIRMED** | `S6b_logup_multiplicity_cancellation` | `x`: `[2,2]` $\to$ `[999,999]` (out-of-table!), `send_mult`: `[1, p-1]`, `2048/2048` C99 SZ pass | 578.49 | **MISS** |
| **B-V8** (`case_16`) | SP1/OpenVM LogUp missing opcode/domain tag (KoalaBear) | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `op_tag=0` (ADD): `res_r0`: `5` $\to$ `6` (MUL row!), `2048/2048` C99 SZ pass | 3.45 | **MISS** |
| **B-V9** (`case_18`) | Halo2/Scroll zkEVM missing `s_mul` custom gate (BabyBear) | Vuln | **CONFIRMED** | `S2_jacobian_nullspace_flat` | `c_r1`: `32` $\to$ `33` (row with `s_mul=1` unconstrained) | 0.38 | CATCH |
| **B-V10** (`case_28`) | **Plonky3/SP1 Fiat-Shamir transcript omission** (Soukhanov & Kilic, BabyBear) | Vuln | **`CLEAN` (FN)** | -- | **HONEST MISS:** `eval()` AIR is locally sound; bug is in `verify_openings()` challenger order | 14.44 | **MISS** |
| **B-S1** (`case_17`) | Safe control: `is_real` accumulator w/ `assert_bool` (BabyBear) | Safe | `CLEAN` | -- | *None (0 FP)* | 163.30 | SAFE |
| **B-S2** (`case_12`) | Safe control: KoalaBear clock w/ 4-bit diff range check | Safe | `CLEAN` | -- | *None (0 FP)* | 195.52 | SAFE |
| **B-S3** (`case_13`) | Safe control: BabyBear LogUp w/ `send_mult == is_real` | Safe | `STATIC_WARNING_ONLY` | -- | *None (0 FP on forgery; static anchor warn refuted)* | 195.00 | SAFE |
| **B-S4** (`case_08`) | Safe control: KoalaBear tagged LogUp + complete `s_add`/`s_mul` gates | Safe | `CLEAN` | -- | *None (0 FP)* | 109.43 | SAFE |

*(Note: `Circomspect` and `Picus` PLDI 2023 are Circom-only and score `0/10 (N/A)` on Class B.)*

---

## 3. Scaling Stress Benchmark (Honest Failure-Mode Disclosure)

To prevent rendered-wall self-deception on $T=4$ toy traces, `verify_t2.py` scaled the BabyBear `is_real` accumulator AIR (`B-V1` vs `B-S1`, 5 columns) across $T \in \{4, 8, 16, 32\}$ rows:

| Trace Height $T$ | Variables | Constraints | Mode | Forged? | Strategy | Wall Time (ms) | Growth vs Prev $T/2$ |
|---:|---:|---:|---|---|---|---:|---:|
| 4 | 20 | 12 / 16 | VULN / SAFE | True / False | `S5` / -- | 6.77 / 68.66 | -- |
| 8 | 40 | 24 / 32 | VULN / SAFE | True / False | `S5` / -- | 145.46 / 758.01 | 21.5$\times$ / 11.0$\times$ |
| 16 | 80 | 48 / 64 | VULN / SAFE | True / False | `S5` / -- | 1,722.77 / 5,095.95 | 11.8$\times$ / 6.7$\times$ |
| **32** | **160** | **96 / 128** | **VULN / SAFE** | **True / False** | `S5` / -- | **5,659.74 / 39,487.04** | **3.3$\times$ / 7.7$\times$** |

**Takeaway:** Safe controls require exhausting all perturbation probes across free variables, scaling empirically as $\sim O(T^{3.1})$ in Python (`39.5 s` at just 160 variables). A single real SP1 CPU chip (100-250 columns, 16-64 unrolled rows $\approx$ 1,600-16,000 variables) is 10$\times$-100$\times$ larger -- well beyond this prototype's solver envelope without an SMT/BitSplit or compiled symbolic-propagation backend.

---

## 4. Exact Reproduction Commands

All artifacts reside strictly inside `n10_t2_zk_audit_killtest/`:

```bash
gcc -O3 -Wall -Wextra -Werror -shared -fPIC -pthread ff_witness_forge.c -o libff_witness_forge.so
python3 build_corpus_t2.py
python3 zk_auditor_n10.py
python3 verify_t2.py
```

---

## 5. Final Verdict & Resource Recommendation

- **Track T2 Verdict:** **`KILL`** (specifically: **do not build a standalone ZK auditing tool**).
- **Evidence-quality scope:** The `19/20` forged-witness recall and `0/8` FP are mechanically verified on the frozen 587-line self-reconstructed corpus, but because the corpus was written by the same agent as the auditor and `Picus`/`Circomspect` baselines were read from documentation (not executed head-to-head), these metrics are self-graded and do not prove superiority on real upstream code.
- **Unanswered money question:** This kill test does **not** answer whether agent-assisted manual review can earn audit bounties. The only honest test of that question is one time-boxed entry into a live, in-scope audit contest, which is a user call rather than a lab track.
- **Action:** Archive `n10_t2_zk_audit_killtest/` as a closed negative tool-building kill-test result. Do **not** spend lab budget engineering a standalone ZK circuit auditor or competing against Veridise's `Picus+LLZK` on Circom/Plonky3. Reallocate Stage N10/N11 lab focus to genuine frontier work.
