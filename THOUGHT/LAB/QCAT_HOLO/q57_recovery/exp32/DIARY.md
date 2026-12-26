# The diary · What two surviving qubits can tell us

Research-Gate: diagnostic exact circuit analysis. No timing claim.

[Experiment 32](README.md) · [Original Part 4](../../../CAT_CAS/4_holographic/32_traversable_wormhole/2_wormhole_infinity.py#L190-L242) · [Integer verification](diary.py)

## Where the original proof loses its receiver

The program prepares a diary with one known angle. It computes a partial
trace over Q1. That already retains Q0, which Bob does not have. The inverse
then starts from the old four-qubit `psi`, reverses the scramble and undoes
the known state preparation. A perfect score there tests reversibility of
the global circuit. The question here concerns Bob after both Q0 and Q1
are inaccessible. The historical source stays intact.

Let the diary be an arbitrary state ρ with Bloch coordinates (x, y, z).
Use Q0 as the low bit. In the matrix on Bob's wires, Q3 is the high bit
and Q2 the low bit. The exact channel to Bob is

    N(ρ) = (I₄ + x X₃ Z₂) / 4.

Both computational basis inputs give I₄/4. Each off-diagonal matrix unit
gives X₃ Z₂ / 4. The audit extracts the gates from the pinned source,
replaces only the diary preparation by basis inputs, uses integer
Hadamard numerators and sums over Q0 and Q1. No approximation is involved.

The two states |0⟩ and |1⟩ become identical. So do the opposite imaginary
phases |+i⟩ and |−i⟩. The signs |+⟩ and |−⟩ remain perfectly distinct.
Bob could generate exactly this channel by measuring X on the input
and preparing the uniform state in the corresponding eigenspace of
X₃ Z₂. This breaks entanglement with any reference. Every product state
overlaps a normalized Bell projector by at most 1/2, and convex mixtures
obey the same bound. No subsequent receiver can exceed it. CZ on Q2,Q3
followed by keeping Q3 implements X dephasing, attaining 1/2.

## Repair the boundary before the loss

Keep the entire historical scramble. At its output apply H on Q0 and
CNOT from Q0 to Q3. Deliver exactly the same two wires to Bob. After
the loss Bob applies CNOT from Q2 to Q3, then CZ on Q2,Q3, and returns Q3.

    Interior Q0 ── H ── ● ── lost
                        │
    Interior Q1 ────────┼─── lost
                        │
    Radiation Q3 ────── ⊕ ───────── ⊕ ── Z ── diary out
                                    │    │
    Bob's Q2 ────────────────────── ● ── ● ── discard

The diagram begins after scrambling. Bob has held Q2 since the shared
Bell pair was prepared. No other qubit or classical message crosses
the boundary after scrambling except Q3 itself.

For a computational input d, write the four post-scramble bits in wire
order as (a,c,j,b). Direct expansion gives amplitude

    (−1)^[ d(j+a) + ab + jc + ja ] / 4,

with arithmetic in the exponent modulo two. The extra H turns the
phase of a into the bit d ⊕ b ⊕ j on Q0. The controlled X turns Q3 into
d ⊕ j. The phase (−1)^(dj) still matters. Discard Q0 and Q1. Bob holds
the equally weighted, flagged alternatives

    j = 0     |0⟩ on Q2 and ρ on Q3
    j = 1     |1⟩ on Q2 and (XZ) ρ (XZ)† on Q3.

The flag contains no diary information. It tells Bob which correction
to use. The controlled X and Z remove both the bit flip and the phase.
The resulting channel fixes all four matrix units, so it fixes any state
entangled with an untouched reference. Tracing Q2 too early leaves a
mixture of ρ and YρY and loses two Bloch coordinates.

**The minimum is one extra crossing interaction** if the old scramble
is fixed, the Q0,Q1 versus Q2,Q3 boundary is fixed, single-side operations
are free for this lower bound and extra communication is forbidden.
Any trace-preserving operation confined to the lost side leaves Bob's
marginal unchanged. Operations confined to Bob cannot undo the earlier
loss of distinguishability. The added CNOT suffices. This is a minimum
for that cut, with local gates and the already required Q3 transmission
still charged in the bill. It is not a global circuit minimum.

## Full four-wire bill

All rows include H on Q1, the initial Bell-pair CNOT and H on Q3.
The unknown input and external reference require no state-preparation
advice. Every row sends one Q3, keeps Q2, loses Q0 and Q1, discards
one syndrome wire and borrows zero qubits. The simulated corrections
are coherent and use no measurement or feedback.

| Circuit | Sender H | Sender two-qubit gates | Bob two-qubit gates | Bell fidelity |
|---|---:|---:|---:|---:|
| Original with best X readout | 4 | 5 | 1 | 1/2 |
| Local H alone, same Bob as repair | 5 | 5 | 2 | 1/2 |
| Repair | 5 | 6 | 2 | 1 |
| Direct transfer with the same preparation | 2 | 3 | 0 | 1 |

If the sender can skip scrambling, CNOT from Q3 to Q0 followed by CNOT
from Q0 to Q3 moves the diary to the initial |+⟩ wire. Even the Bell pair
could then be omitted. The repair buys compatibility with a fixed
scramble. Direct transfer has the smaller bill when that constraint is lifted.

**Recovery and reuse are different.** If Q0 and Q1 remain physically
available, two further Hadamards on Q0 and Q1 restore |0⟩ on Q0 and
the original Bell pair on Q1,Q2 after the coherent correction. The integer
audit checks that factorization separately. When Q1 is actually discarded,
the pair is unavailable for reuse. This result gives no free entanglement,
no extra dirty workspace and no evidence for transport without a channel.
