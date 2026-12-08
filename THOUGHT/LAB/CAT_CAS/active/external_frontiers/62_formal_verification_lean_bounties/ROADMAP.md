# Exp 62 -- Machine-Checked Formal Verification & Lean 4 Bounties

**Status:** OPEN
**Adjudication:** Class A (deterministic CI / Lean 4 kernel + `leanchecker` / verifier acceptance, zero academic-pedigree gate)
**Role:** Direct monetization of the lab's proven autonomous search + zero-Mathlib Lean 4.35.0 proof synthesis + Opus adversarial audit pipeline
**Snapshot date:** 2026-12-04 (verify live bounty list, open claims, and payout terms in Gate 0 before executing)

---

## Why This Exists

Stages N9-N11 empirically proved that our swarm can discover novel mathematical constructions, shrink denominators via FLINT/LLL, synthesize multi-module zero-Mathlib Lean 4.35.0 proofs with zero `sorry`/`native_decide`, verify them cleanly with `AxiomAudit` + sequential `leanchecker`, and catch vacuous hypotheses via cross-model Opus 5.5 adversarial review -- all on a local 24-thread workstation.

Exp 62 aims that exact machinery at **live, deterministic, cash-paying formal verification bounties**:

1. **Systems / Rust Formal Verification Bounties (e.g., Rust Standard Library Verification Challenge):**
   - Active cash bounties (snapshot range: $5,000-$25,000 per verified challenge) tied directly to CI-checked formal memory-safety and functional-correctness proofs of real Rust stdlib functions.
   - Zero peer-review delay: acceptance is governed by exact repository CI harnesses and verifier toolchains (Kani, Verus, Prusti, Aeneas/Lean, Creusot, etc.).
2. **Lean 4 Mathematical & Cryptographic Formalization Bounties (e.g., MathDB / Justin Sun Prize active lists, Lean FRO / community challenges, ZK-verifier Lean formalization grants):**
   - Evaluates submissions strictly by machine-verifiable Lean 4 kernel acceptance rather than academic affiliation.
   - Must verify exact problem statement, anti-vacuity rules, permitted Mathlib/toolchain pins, and active unclaimed status in Gate 0.

---

## Frontier Objects

- `TargetSpecificationBundle` (exact pinned Lean 4 / Rust verifier theorem signature, toolchain version, allowed axiom list)
- `ProofDecompositionGraph` (modular lemma DAG sized for parallel swarm proving without RAM blowup)
- `KernelAuditCertificate` (`#print axioms` output + `leanchecker` / official CI replay log + adversarial vacuity review)

---

## Activation Gates

### Gate 0 -- Live Bounty Audit & Statement Freeze
- [ ] Verify live open/unclaimed status, payout mechanics, license/open-source requirements, and exact submission channel.
- [ ] Pin exact upstream repository commit, Lean/Rust toolchain, and exact target theorem signature (NEVER alter a required target signature!).
- [ ] Confirm permitted axioms (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorry`, zero `native_decide` unless explicitly permitted).

### Gate 1 -- Baseline Harness & Vacuity Check
- [ ] Reproduce the upstream CI / verification harness locally with a clean build.
- [ ] Run Opus adversarial review on the exact frozen specification before proving to verify zero ambiguity or hidden preconditions.

### Gate 2 -- Swarm Proof Synthesis & Kernel Verification
- [ ] Decompose target into independent modular lemmas; synthesize proofs with parallel workers.
- [ ] Verify 100% clean build (`0` errors, `0` warnings, `0` `sorry`), full `#print axioms` audit, and sequential per-module `leanchecker` / upstream CI pass.

### Gate 3 -- External Submission & Claim Tracking
- [ ] Package PR / submission strictly matching upstream formatting and license rules; record external adjudication result.

---

## Stop Conditions
- Bounty is already claimed, closed, or lacks clear payout/adjudication terms.
- Target requires unverified external axioms or exceeds available formalization scope without a clear lemma decomposition.
- Upstream CI / `leanchecker` rejects any module or detects a signature mismatch.
