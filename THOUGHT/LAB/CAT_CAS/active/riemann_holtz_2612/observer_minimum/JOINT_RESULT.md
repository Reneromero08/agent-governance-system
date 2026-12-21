# A clock can keep a record without telling us who received a signal

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B emergence.py --verify && python3 -B emergence_check.py && python3 -B emergence_view.py
Research-Gate: diagnostic synthesis, three rounds complete, stopped

[Persistent question](JOINT_GOAL.md) · [Interactive replay](emergence.html) · [Ledger](emergence.json) · [Cross-check](emergence_check.py) · [Lab history](GOAL.md)

**Joint emergence was not established.** One undivided reversible system
can support a fixed distinction that starts blank, acquires information
and keeps it. The exact examples here required specially timed initial
states. Even there, agreeing records left open who the receiver was.
The same physical change to a candidate sender could appear to reach
the receiver in one tick or have no effect on it. The difference came
from how the receiver was identified outside its observed history.

The strongest conclusion is about **identifiability**. A rule for
selecting which information belongs to the same observer across
different possible histories is missing from this particular test.
A physical apparatus with a fixed definition makes a definite prediction.
No unique pair of observers, causal distance or spatial dimension was
derived. No universal impossibility follows.

## What went in

[The prior study](FOUNDATIONS_RESULT.md) asked about static consistency.
Here a global step U and a nonstationary density matrix rho were the
only data given to the search. Both were conjugated by the same random
basis change, twice per case. No sites, local observables, links or
tensor decomposition were provided. The sole evolution is autonomous,
orthogonal in the real control and unitary in the complex cases.
This is a discrete closed-system model.

The nonzero eigenvalues of rho are simple and proportional to q through
1 in descending order. Their rays psi_j supply q distinguishable
alternatives. That choice gives the test a time origin, alternatives and
a preferred ordering. It does not derive a unique physical preparation
ensemble from a mixed state. We also supplied the question a record has
to answer, perfect reliability, and a three-tick retention window.
Nothing here assumes consciousness or shows self-maintenance.

## 1 · When can the dynamics write an exact record?

Use one fixed projective readout. Zero doubles as blank and as the first
event's symbol. All alternatives must read zero initially and j on
U^t psi_j for every t from 1 through K. Form the spans

- S_0 of every initial ray together with the first K advances of psi_0
- S_j of the first K advances of psi_j for every j greater than zero.

**A readout exists exactly when these spans are mutually orthogonal.**
Necessity follows because a deterministic answer places a vector in
that outcome subspace. For sufficiency project onto each nonzero
symbol span and give the remaining space to zero. This searches all
fixed projective readouts without picking a subsystem. It proves a
possible reading, without constructing an autonomous reader.

| Global space | Generic step | Periodic step, generic rays | Timed rays | Maximal exact ticks, timed | Unfixed dimensions after three ticks |
|---|---:|---:|---:|---:|---:|
| Real 32, two events | 98.81% | 97.33% | 100% | 11 | 24 |
| Complex 32, two events | 94.52% | 97.15% | 100% | 11 | 24 |
| Complex 243, three events | 99.41% | 99.61% | 100% | 61 | 231 |

Percentages give the optimum **one-tick binary** success probability
on events 0 and 1 with equal prior weights and an exact blank on all
initial rays. Let x_j be U psi_j projected off the entire initial span.
The success probability is half of one plus the sum of positive
eigenvalues of x_1 x_1* − x_0 x_0*. This follows by maximizing the
trace against the projector for answer 1 in that complement. The
positive eigenspace attains it. The code uses a two-vector formula and
the checker diagonalizes the full difference independently. No claim
of ternary accuracy or long retention follows from those percentages.

All six untimed cases failed at the first exact write. In the timed
controls the complete set of D equally spaced phases and equal spectral
weights give orthogonal clock translates by the sum of roots of unity.
The initial rays occupy slots (0,11) or (0,61,143). At tick 11 or 61
event zero reaches the next blank slot, which still allows answer zero.
One tick later it reaches the slot that already required answer one at
tick one. This proves the maxima. At tick four every tested timed ray
lies outside the fitted spans. The minimal nonzero spans give zero for
all of them. Other extensions can still read them correctly. The
longest possible lifetime and prediction after three ticks differ.

**General finite bound.** The K advances for any j greater than zero
are linearly independent. Otherwise divide a dependence by its lowest
power of U using reversibility. This puts psi_j in S_j, contradicting
its blank reading. Different symbols require orthogonal spans and the
q initial rays all occupy S_0. Consequently

    D >= q + (q - 1) K.

A finite closed system cannot support this exact permanent write for
q greater than one. The argument allows any reversible unitary step.
It does not cover approximate records, time-dependent readers or resets.

## 2 · Can a written distinction affect a later measurement?

At tick two apply the reflection I − 2P_1 on the inferred symbol-one
subspace. Its action commutes with all the record projectors. The
immediate symbol probabilities stay fixed. For a launch with equal
amplitudes on the first two alternatives, measure return to the same
superposition after D steps. Compare an equal incoherent mixture using
the same final measurement.

| Input | No pulse | Pulse while blank | Pulse at tick two |
|---|---:|---:|---:|
| Coherent pair | 1 | 1 | 0 |
| Incoherent pair | 1/2 | 1/2 | 1/2 |

All three clocks and both rotations agree. U^D is identity. Only the
written pulse puts a minus sign on one occupied component, making the
coherent return orthogonal. Coherence matters to this global question.
The reference for preparation and detection, the pulse and the return
measurement are external resources. The initial mixed state alone
does not perform this test. There is no evidence of autonomous agency.

## 3 · Can two records determine even a one-tick influence?

Only now consider hypothetical independent q-level factors. For m such
factors each joint answer occupies D/q^m dimensions when q^m divides D.
The three-tick clocks force ranks (5,3) and (6,3,3). Thus the all-zero
answer needs at least q+3 dimensions. This suffices here since every
other required answer fits as well, and we can extend orthonormal bases.
At most two agreeing binary factors or three agreeing ternary factors
fit. These are capacities conditional on the chosen factor model.

There is also a direct lifetime cost. For two agreeing factors a
nonzero joint symbol needs K independent vectors in a cell of size
D/q². Thus K is at most 8 or 27 respectively, already less than
11 or 61. This upper bound need not be attainable. Two such factors
cannot both keep the single readout's longest exact record.

### Two receiver definitions that give different answers

Use the orthogonal translates of psi_0 as clock addresses. Label each
address by (A,B,z), with z a residual index. The labels are a test of
possible completions, never an input to the record search. They define
commuting full matrix factors because each triple occurs exactly once.
Assign event j at ticks 2,3,1 to (j,j,0), (j,j,1), (j,j,2) respectively,
and its initial blank to (0,0,3+j). Put (1,0,0) at slot 4.
Flip A by exchanging 0 and 1 at every fixed (B,z). On event zero,

| Action at tick 2 | Slot immediately | B immediately | Slot at tick 3 | B at tick 3 |
|---|---:|---:|---:|---|
| None | 2 | 0 | 3 | 0 |
| Flip A | 4 | 0 | 5 | Any allowed symbol |

Slot 5 belongs to an unused column. Permuting unused (B,z) columns
whole preserves all A matrix units, the physical flip, all required
histories and the immediate B reading. Only the definition of the
receiver and residual degrees of freedom changes. In particular, the
same evolution and flip permit either zero or unit total variation
between the two next B distributions for event zero.

| Conditional model | Free columns N | Choices giving B = 0, 1, 2 respectively |
|---|---:|---|
| Rebit or qubit | 8 | 3, 5 |
| Qutrit | 69 | 21, 24, 24 |

Each count multiplies (N−1)! assignments of the other free columns.
These count labels in a witness family, without a prior over observers
or a claim that all are physically distinct algebras. The checker
inspects every destination column. A longer calibration could exclude
particular witnesses. The ambiguity is for the frozen three ticks and
the specified tests. It does not exclude a selection principle based
on additional features of U or physical access to an intervention.

### Remove entanglement, keep the individual records

In each completion, an equal coherent launch across all q events at
tick two gives an equal-amplitude sum of |j,j,0> up to phases. Each
record has reduced state I/q. Dephasing gives the explicit separable
mixture of those product vectors with the same local states. Both the
flip and the next step permute clock slots, so coherent and dephased
inputs give identical next-symbol probabilities for either action.

For example, with the binary receiver that reports a change, the
distribution goes from (1/2,1/2) to (0,1) for **both** inputs. Another
receiver keeps (1/2,1/2) throughout. For ternary records the flip either
leaves the uniform distribution or moves the first third to symbol one
or two. The response survives this knockout. Entanglement is defined
relative to each conditional decomposition. No claim of absolute
separability in an undivided space is needed.

## Cost, verification and stop

Nine cases, two basis presentations each. Repeated presentations check
covariance and are not independent draws. The tolerance is 1e−8.
The ledger records the first obstruction, rank, return and conditional
pulse results as applicable. The independent calculation shares the
input generator and initial coordinate table. It checks the overlaps
with a full Gram matrix, the binary optimum by diagonalization, and
the clocks by exact integer address arithmetic after verifying the orbit.
The [interactive replay](emergence.html) uses the ledger.

The search assumes complete dense U and rho. Each complex 243 by 243
matrix uses 944,784 bytes at complex128 precision. The stored q(D+1)
history vectors use 2,846,016 bytes in that case, before work arrays.
Dense diagonalization takes order D³ work, and forming histories
requires D applications to q vectors. Each passing presentation has
three D-step return comparisons and conditional one-step pulse checks.
The factorial counts are analytic. No sampling, tomography, control
synthesis or physical timing advantage was measured.

The [protocol](JOINT_GOAL.md) was frozen in 6868facd5. Its replay
filenames were corrected to avoid a pre-existing QEMU filename.
No criteria changed. Ledger SHA-256
`d0fd69f65e94354f3c9e59cd23afce574bf90cd385fc471f42de0b3b44f7dbfc`.

**Stop at 3/3.** The missing ingredient is an operational reason to
identify the receiver across interventions. Reconstructing supplied
networks remains closed. Foundational physics only. OFF-FRAME for a
complexity crossing. No inference about the catalytic kernel or the
dimension of the universe.
