# NEON_BOUNTY_EXPANSION_LEDGER.md -- Track 8 Expansion (Exps 61-63) & Engine-Fit Ranking

**Date:** 2026-12-04
**Scope:** Companion expansion to `GOALPOST_LEDGER.md` and `EXTERNAL_PRIZES.md` (pure ASCII, zero modification to legacy Track 8 ledgers to avoid merge conflicts).
**Purpose:** Add high-EV live cash bounty tracks that directly match the lab's **actually proven** local machinery (C/AVX2 finite-field & polynomial solvers + `Kissat 4.0.4` SAT + FLINT/fpylll LLL + zero-Mathlib Lean 4.35.0 kernel proving + Opus 5.5 adversarial verification).

---

## 1. New External Frontier Tracks Added (Exps 61-63)

| Exp | Frontier | Status | Adjudication | Minimum Cash-Bearing Artifact | Fit With Proven Neon/Lean/SAT Engine | Activation Priority |
|---:|---|---|---|---|---|---|
| 61 | Production ZK-Circuit & Protocol Soundness Bounties (`61_zk_circuit_soundness_bounties/`) | OPEN | Class A | Concrete forging witness accepted by unmodified production verifier (Immunefi / protocol bounty) | **VERY HIGH** -- direct finite-field polynomial / SAT / SMT / adversarial soundness hunting (explicitly rejects retired Stage N10 `T2` regex scanning) | **HIGHEST** |
| 62 | Formal Verification & Lean 4 Bounties (`62_formal_verification_lean_bounties/`) | OPEN | Class A | CI-checked Rust stdlib safety proof or machine-checked Lean 4 kernel proof (`0` sorry, `leanchecker` clean) | **VERY HIGH** -- directly leverages the zero-Mathlib Lean 4.35.0 + Opus vacuity-audit workflow proven in Stages N9-N11 | **HIGHEST** |
| 63 | Active Algebraic ZK-Hash & Cryptanalysis Bounties (`63_zk_hash_algebraic_bounties/`) | OPEN | Class A | Exact collision / preimage / CICO / Zero-Test witness verified by live funded official verifier (MiMC, active AO hashes, live-verified Poseidon tracks) | **HIGH** -- reuses Stage N9-C C/AVX2 sparse Macaulay + closed-form resultant deflation engine | **HIGH (after Gate 0 payout check)** |

---

## 2. Live Status Warnings (Snapshot: 2026-12-04)

1. **Poseidon (`51_poseidon_cryptanalysis`) payout check required before activating:** Live search on 2026-12-04 indicates the Ethereum Foundation shifted its L1 roadmap away from Poseidon toward SHA/BLAKE in mid-2026 and paused the Poseidon collision bounty early. Gate 0 MUST re-verify from official primary sources whether Zero-Test / CICO pools remain actively funded before committing compute.
2. **No prize amount from memory or snapshots is guaranteed open:** Every candidate in Exps 51-63 MUST pass Gate 0 (live primary-source verification of active pool, scope, eligibility, KYC/disclosure rules, and official verifier commit) before running search or proof workloads.
3. **Hard lessons from Stage N10 preserved:**
   - Do NOT build generic toy ZK bug scanners (Stage N10 `T2` = `KILL`). Only hunt real production constraint systems against unmodified official verifiers (Exp 61).
   - Do NOT chase general SAT-Comp rankings with custom solvers (Stage N10 `T0`: `GEN5` frozen at `21/50` vs. `Kissat 4.0.4` `31/50`). Use `Kissat 4.0.4` as an industrial workhorse inside Exps 57, 61, and 63.

---

## 3. Realistic Speed-to-First-Dollar Ranking Across All Track 8 Frontiers (51-63)

1. **Tier 1 (Best immediate fit for current hardware + proven engine):**
   - **Exp 61** (Live Immunefi / protocol ZK-circuit soundness bounties -- real USDC payouts, deterministic verifier pass/fail).
   - **Exp 62** (CI-checked Rust stdlib / Lean 4 formal verification bounties -- deterministic kernel pass/fail, zero academic gatekeeping).
2. **Tier 2 (Strong engine fit, requires live payout check or targeted problem picking):**
   - **Exp 63 / Exp 51** (Live-verified EF ZK-hash / MiMC / remaining Poseidon tracks).
   - **Exp 57 / Exp 52** (Targeted open Erdos finite-to-Lean problems & Reed-Solomon Proximity Prize boundaries).
3. **Tier 3 (Poor fit for current engine; requires building unrelated ML/CV/compression stacks or waiting years):**
   - **Exp 53** (Vesuvius CV/3D mesh), **Exp 54** (ARC Prize), **Exp 55** (Hutter compression), **Exp 56** (AIMO Kaggle), **Exp 58/59** (ECDSA/QDay), Clay Millennium / Beal.
