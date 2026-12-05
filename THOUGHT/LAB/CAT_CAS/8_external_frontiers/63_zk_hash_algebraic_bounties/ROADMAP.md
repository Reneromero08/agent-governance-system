# Exp 63 -- Active Algebraic ZK-Hash & Cryptanalysis Bounties (Post-Poseidon Audit)

**Status:** OPEN
**Adjudication:** Class A (exact verified collision, preimage, CICO, or algebraic distinguisher witness against official verifier)
**Role:** Generalize the lab's C/AVX2 finite-field resultant, Macaulay, and Groebner engine beyond Poseidon1 to whichever algebraic cryptanalysis bounties are confirmed live and paying
**Snapshot date:** 2026-12-04 (MANDATORY live re-check of payout status before activating any specific target)

---

## Critical 2026 Live-Status Notice (Why Exp 63 Exists Alongside Exp 51)

A live check on 2026-12-04 flagged that the Ethereum Foundation shifted its Layer 1 roadmap away from Poseidon toward traditional hashes (SHA/BLAKE) in mid-2026 and paused the Poseidon collision bounty early.

Before spending further compute on `51_poseidon_cryptanalysis`:
1. Re-verify live on official channels (`poseidon-initiative.info`, `ethereum.org`, `khovratovich/poseidon-tools`) which Poseidon tracks (Zero-Test, CICO-1, Density, Poseidon2) are still actively paying vs. paused/closed.
2. Check whether our existing Stage N9-C **`RF=6, RP=14` KoalaBear Poseidon1 CICO-1** solver (`n9c_poseidon_non_disjoint_attack/`) already matches or improves any still-open official track.
3. Track active non-Poseidon algebraic cryptanalysis bounties where our exact C/AVX2 resultant + Macaulay + SAT + LLL stack applies directly:
   - **Ethereum Foundation / Protocol Labs MiMC Hash Challenge** (snapshot: $20,000 per challenge category for MiMCSponge / MiMC-Feistel collisions or structural breaks over prime fields).
   - **Other active EF ZK-Hash / Arithmetization-Oriented (AO) Hash Bounties** (Rescue-Prime, Anemoi, Griffin, Tip5, Reinforced Concrete, Monolith, Arion, Skyscraper, etc. -- activate only targets with verified live cash pools).
   - **Exact Lattice / Post-Quantum Algebraic Challenges** (where FLINT/fpylll LLL/BKZ + exact algebraic structure give measurable verifier-checked records).

---

## Frontier Objects

- `ActiveBountyRegistry` (live-verified payout status, deadline, official verifier commit, current public record)
- `AlgebraicBypassEngine` (reusable C/AVX2 sparse Macaulay, Sylvester resultant deflation, degree-drop fiber parameterization, and root-finding pipeline ported from Stage N9-C)
- `OfficialWitnessBundle` (exact witness verified directly by the official challenge verifier)

---

## Activation Gates

### Gate 0 -- Live Payout Verification & Source Freeze (NON-NEGOTIABLE)
- [ ] Confirm directly from official primary sources that the target bounty is **currently open and funded** (never assume a snapshot prize is still open!).
- [ ] Freeze exact target parameters, field modulus, round constants, and official verifier script in `SOURCE_MANIFEST.md`.
- [ ] Record the current public record and the exact threshold required to earn a payout.

### Gate 1 -- Official Verifier Parity
- [ ] Reproduce official reference test vectors bit-for-bit using an independent fast C/Python implementation.

### Gate 2 -- Degree-Drop / Structural Attack Search
- [ ] Benchmark baseline algebraic complexity (resultant/Groebner/Macaulay degree) vs. current public record.
- [ ] Require a **genuine structural degree/complexity reduction** (not brute-force scaling) before running long compute sweeps; pass Opus adversarial review on the asymptotic math.

### Gate 3 -- Witness Verification & Submission
- [ ] Verify any record-breaking witness directly against the unmodified official verifier and submit via official channel.

---

## Stop Conditions
- Target bounty is paused, closed, or discretionary without active funding.
- Attack collapses to brute-force scaling with no new structural degree reduction over published attacks (including CRYPTO 2025/2026 Graeffe/resultant attacks).
- Independent verifier disagrees with official reference vectors.
