# SCOPE — Universal Verification of the 07 Quantum Simulator

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Base:** `4866d1764` (`main`-lineage control plane)
- **Mode:** verification / evidence audit
- **Status:** active
- **Claim ceiling:** simulator correctness and measured scaling only. No `P = BQP` claim. No general BQP-simulation claim. No physical entropy-resource claim.

## 1. The question

The 07 experiment claims that a catalytic tape can carry a quantum state, that the
25-qubit run exceeds the practical ceiling, and that the tape is restored byte-for-byte.
The notes go further: the dirty tape is "entropy as the dirty tape", and a screenshot
claims this implies `P = BQP`.

This audit separates four claims that have been conflated:

| # | Claim | What would verify it |
|---|-------|----------------------|
| C1 | The engine implements **universal** quantum dynamics | state-level agreement with Qiskit on random universal circuits |
| C2 | The catalytic tape is a **computational resource** | a measured advantage over a clean tape of the same size |
| C3 | The 25-qubit run is a **general** simulation | scaling of memory/time, and a dense random circuit at 25 qubits |
| C4 | The moire/grating method is a **polynomial** factoring algorithm | measured scaling against Pollard rho and trial division |

`P = BQP` is not a fifth experiment. It is a complexity-class statement. C1–C4 can
falsify the *evidence offered for it*; none of them can prove it.

## 2. Steelman first

Assume the user is right. The strongest version of the claim is:

> A reversible machine with a large dirty tape can represent and evolve a quantum
> state without paying the usual initialization/erasure cost, and a phase-native
> representation (the grating) can extract a period with work that grows like
> `sqrt(N)` rather than `N`. If either representation is closed under general
> quantum circuits, the tape is doing quantum work with classical hardware.

This is a real research direction. Catalytic space complexity is a real model, and
`sqrt(N)` period search is a real classical strategy. The audit tries to push both
as far as the hardware allows before declaring a wall.

## 3. Hypotheses and falsifiers

### H1 — Universality

**H1:** the tape-backed engine reproduces the exact statevector of any circuit built
from a universal gate set (`H`, `S`, `T`, `Rx/Ry/Rz`, `CNOT`, arbitrary 1q/2q
unitaries) for 4–12 qubits.

**Falsifier:** any state infidelity `> 1e-10` against Qiskit after global-phase
alignment, or any norm drift `> 1e-10`.

### H2 — Catalytic advantage

**H2:** a dirty tape gives a measurable advantage over a zeroed tape of the same
size for the same reversible computation.

**Falsifier:** identical operation counts, identical wall-clock within noise, and
identical restoration success for dirty and clean tapes. This is the null control
for "entropy is the resource".

### H3 — General 25-qubit simulation

**H3:** the 25-qubit run demonstrates a general 25-qubit simulation, and the method
scales beyond it.

**Falsifier:** memory/time follow `2^n`; a dense random circuit at `n = 25` costs
`2^25` amplitudes and the next qubit doubles it; the 54-bit grating result is a
different representation, not a 108-qubit statevector.

### H4 — Polynomial factoring

**H4:** the moire/grating method factors random semiprimes in time polynomial in the
bit length.

**Falsifier:** measured time grows like `2^(bits/2)`; success depends on a fallback
scan whose cost grows with `sqrt(N)`; Pollard rho is faster at every measured size.

### H5 — Entropy as compute

**H5:** the thermodynamic entropy of the tape is the fuel or the source of the
speedup.

**Falsifier:** the same reversible circuit on a maximum-entropy tape and a
zero-entropy tape produces the same result with the same work. Entropy is a
bookkeeping quantity of the tape's state space, not a gate.

## 4. Experiments

1. **Gate conventions.** Compare every built-in matrix (`X`, `Y`, `Z`, `H`, `S`, `T`,
   `Rx`, `Ry`, `Rz`) with Qiskit's `Operator`.
2. **Random-circuit cross-validation.** 4–12 qubits; Clifford, universal (`H/T`),
   Haar-random 1q and SU(4) gates; compare full statevectors, norms, and entanglement
   entropy.
3. **Structured states.** Bell, GHZ, W, QFT, Grover; CHSH on the Bell state.
4. **Restoration.** Forward + inverse for permutation circuits (expect byte equality)
   and universal circuits (expect floating-point tolerance, not hash equality).
5. **Scaling.** `n = 10..26`: initialization, one `H`, one `CNOT`, peak RSS, and
   time per amplitude. Fit `log(time)` vs `n`.
6. **Entanglement wall.** Schmidt spectrum across a cut for random circuits; the
   bond dimension needed for a fixed fidelity. This is the quantitative reason a
   tensor-network shortcut cannot be free.
7. **Mean-field control.** Reproduce the `1_infinity_quantum.py` update for small `n`
   and compare with the exact state. The "1M qubits, exact" claim should fail
   immediately on GHZ.
8. **Dirty vs clean tape.** Same reversible XOR workload on a random tape and a
   zeroed tape; compare work, time, and restoration.
9. **Moire factoring.** Re-run the 20.11d method at 16–48 bits, instrument which
   stage finds the factor, and compare with Pollard rho and trial division.
10. **Report.** Every number above goes into `REPORT.md`, including the failures.

## 5. Deliverables

- `catalytic_statevector.py` — tape-backed universal statevector engine.
- `verify_universal.py` — Qiskit cross-validation and structured-state suite.
- `bruteforce_campaign.py` — scaling, entanglement, mean-field, dirty/clean, moire.
- `REPORT.md` — results, verdict per hypothesis, and the remaining boundary.
- `results/*.json` — machine-readable run records.

## 6. Non-claims

This audit does **not** claim:

- that `P = BQP`, or that any complexity class collapses;
- that a classical statevector simulator is a quantum computer;
- that a 25-qubit ideal statevector exceeds a logical-qubit record;
- that SHA-256 equality proves zero thermodynamic entropy production;
- that the 54-bit grating factorization is a 108-logical-qubit simulation;
- that the dirty tape's entropy is a computational resource.

## 7. Environment note

The CAT_CAS phase-lock validator currently fails on an unrelated control-plane check:
the registered audio branch head `6c1875b2` has diverged from the local
`codex/audio-frequency-wave-substrate` head `50a44aa6`. This branch's own context is
registered and the implementation checkout matches the target. The audio divergence
is recorded as an environmental blocker, not repaired here.
