# Exp 61 -- Production ZK-Circuit & Protocol Soundness Bounties

**Status:** OPEN
**Adjudication:** Class A (deterministic forging witness accepted by the target protocol's real production verifier)
**Role:** Highest-EV live cash frontier matching the lab's exact finite-field polynomial, SAT/SMT, and adversarial verification engine
**Snapshot date:** 2026-12-04 (verify live Immunefi / protocol bounty scope and payout terms in Gate 0 before running compute)

---

## Why This Exists (And How It Differs From Retired Stage N10 T2)

Stage N10 `n10_t2_zk_audit_killtest` hit an honest `KILL` verdict because it attempted a generic, self-reconstructed static/regex bug scanner.

Exp 61 takes the **exact opposite** architecture:
- **No toy corpora. No heuristic/regex scoring. No generic scanner.**
- Target **ONE real, live, in-scope production ZK/L2/privacy codebase** at a time (for example: Halo2, Plonky3, Circom, Cairo, Succinct SP1, RISC Zero, Scroll, zkSync, Starknet, Polygon, or Zcash circuits with active Immunefi or official foundation bug bounties).
- Extract the **exact production algebraic constraint system** over the target's actual prime field (`M31`, `KoalaBear`, `BabyBear`, `Goldilocks`, `BN254`, `BLS12-381`, `Pasta`).
- Hunt for **real soundness flaws** -- under-constrained polynomial identities, missing range/canonicality checks, non-unique limb decompositions, lookup-table boundary escapes, Fiat-Shamir transcript omissions, or field-wraparound aliasing -- using exact finite-field linear algebra, Macaulay/Groebner elimination, `Kissat 4.0.4` SAT, and SMT solvers.
- **Hard admissibility bar:** A candidate finding does not exist unless it compiles into a **concrete, end-to-end forging witness / proof that passes the target repository's unmodified production verifier binary** while violating the stated invariant.

---

## Frontier Objects

- `ProductionConstraintSystem` (exact R1CS / PLONKish / AIR polynomial identities extracted verbatim from a pinned commit)
- `WitnessForgingFiber` (distinct valid witness pairs `(w_1, w_2)` or illegal public-input transitions sharing the same verifier acceptance)
- `TranscriptBindingAudit` (exact Fiat-Shamir absorption trace vs. unconstrained prover challenges)
- `RangeWraparoundBoundary` (exact field modulus overflow/underflow checks on limb/bitwise gadgets)

---

## Activation Gates

### Gate 0 -- Target Selection & Scope Freeze
- [ ] Select one live production protocol with an active, verified bug bounty program (Immunefi or official security policy).
- [ ] Pin exact repository commit SHA, official scope rules, out-of-scope exclusions, KYC/payout terms, and disclosure rules in `SOURCE_MANIFEST.md`.
- [ ] Confirm responsible disclosure / non-exploitation rules (100% local offline reproduction on pinned source; NEVER test against live mainnet contracts or RPC nodes).

### Gate 1 -- Unmodified Production Verifier Harness
- [ ] Build and run the target protocol's official verifier locally on benign reference proofs.
- [ ] Record exact build command, toolchain versions, and SHA-256 of verified test vectors.

### Gate 2 -- Algebraic Extraction & Targeted Soundness Hunt
- [ ] Extract exact constraint polynomials / AIR transitions / lookup checks for high-risk gadgets (division, comparison, keccak/sha/poseidon decomposition, EC scalar mul, range checks, recursion verifier, Fiat-Shamir transcript).
- [ ] Run targeted SAT (`Kissat 4.0.4`), SMT, and exact finite-field algebraic solvers to search for dual witnesses or illegal state transitions.
- [ ] Run cross-model adversarial review (Opus 5.5) on any candidate exploit to eliminate spec misunderstandings and duplicate/known issues.

### Gate 3 -- End-to-End Local Forgery PoC & Disclosure
- [ ] Produce an independent, deterministic local PoC script that generates a forged proof and passes the unmodified official verifier.
- [ ] Submit strictly through the target's official responsible disclosure channel; log external triage verdict.

---

## Stop Conditions
- Target bounty program pauses, changes scope, or marks the target module out of scope.
- Candidate bug fails to reproduce on the unmodified official verifier binary.
- Candidate bug duplicates a public audit report, known issue, or non-exploitable informational warning.
