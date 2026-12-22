# Survival permits a record of motion. It does not select the machinery of repair.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B selection.py --verify && python3 -B selection_check.py && python3 -B selection_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, stopped

[Persistent goal](GOAL.md) · [Frozen contract](SELECTION.md) · [Interactive example](selection.html) · [Ledger](selection.json) · [Calculation](selection.py) · [Independent check](selection_check.py)

**Answer for a finite closed system.** The survival requirement tested
here forces a mathematical separation between a moving quantum message
and a record of its motion. In those coordinates they evolve independently.
It does not force an interaction between them, a permanent entropy sink,
or a physical arrangement of parts. Even the number of degrees of freedom
belonging to the record can be ambiguous.

[Step through the counterexample](selection.html). Two descriptions of
the same evolution agree on the entire two-tick transformation. In one,
each part updates by itself. In the other, a carry from one part controls
the next. After six ticks the record is ready again and the qubit has
acquired a relative minus sign. The motion is real. Nothing fresh has
been erased.

## The test and its boundary

The [previous study](DAMAGE_RESULT.md) chose microscopic couplings and
a frequency-selective environment. That supplied actual damage and a
place for its record to go. Here the input is just a finite-dimensional
unitary step U. No partition, channel, instruments, initial ray, bath
or error distribution are supplied. We search over possible protected
messages. A complex inner product, reversibility and a discrete tick
are assumptions.

A closed step has a single future for any complete state. We therefore
distinguish two demands.

* Can a message remain coherent across all histories produced by
  taking different numbers of steps, with an internal record that
  renews itself?
* If there are also fresh, distinguishable damage alternatives at
  every renewal, where can their histories go?

The first is a condition on internal motion. The second is an information
budget. We cannot infer a source of independent faults from U alone.
No part of this experiment silently inserts one.

## 1 · Exact all-history survival

Let B embed an arbitrary q-level message, with q ≥ 2. Let V be its
one-tick logical advance, also unknown. Compare histories in the moving
frame by setting

    B_t = U^t B V^(−t),       B_s† B_t = g(s,t) I_q.

The scalar overlap condition says that even interference between
different elapsed times reveals no information about the message.
This is the same algebraic form as the [quantum error correction
criterion](https://arxiv.org/abs/quant-ph/9604034), applied here to
moving-frame histories. It is stronger than demanding a correct answer
only at a scheduled return. We require all histories together to span
the system. The record must move through at least two dimensions and
return exactly up to phase. At its first return the message must still
undergo a non-scalar transformation.

### Why the coupling disappears

The scalar matrix g is a positive Gram matrix. Take abstract unit vectors
r_t with these inner products. Neither their dimension m nor a physical
factorization is an input. The rule

    W(r_t ⊗ ψ) = B_t ψ

preserves inner products by the scalar condition. It extends linearly
even when histories are dependent. Their full span makes W a unitary
onto the system. Moreover U B_t = B_(t+1) V. Taking overlaps shows that
g(s+1,t+1) = g(s,t). Thus r_t → r_(t+1) is a well-defined isometry A
on their span, and in finite dimension a unitary. Necessarily

    W† U W = A ⊗ V,               D = m q.

Conversely a product of this form with a cyclic record vector gives all
the required scalar overlaps. The vector is cyclic exactly when A has
distinct eigenvalues and the vector has nonzero weight on all of them.
Record return requires a common power of those eigenvalues. This proves
necessity and sufficiency with the return and motion conditions imposed.

**Zero survivors require an irreducible message–record interaction.**
V can be nontrivial. What the proof excludes is a coupling to the
history that cannot be removed by a fixed change of coordinates.
This is a consequence of insisting on perfect all-history privacy.
It is not a theorem that arbitrary forms of biological or physical
survival eliminate interactions. If history span is smaller, the
argument applies on that span only.

### Exhaustive bounded census

For D = 12 the laws are all unordered spectra, with multiplicity, on
the twelve unit roots. Basis conjugates count once. We did not quotient
by overall phase. The grid favors recurrence. These counts are not
probabilities for nature.

If such a spectrum factors, move one record phase to zero and compensate
on the message. Every message phase is then on the grid, and all record
phases are differences of grid phases. Hence it suffices to enumerate
distinct record residues R containing 0 and message multisets S. The
whole spectrum must be their multiset sum modulo 12. The first record
return is T = 12/gcd(12,R). We require at least two distinct values of
T S modulo 12. Saying the message moves at an earlier time is weaker.

| Mutually exclusive laws | Count |
|---|---:|
| No spanning product with moving message and nontrivial cyclic record | 1,277,820 |
| Such a product exists, but only scalar message returns | 39,838 |
| Passing with one possible record size | 33,341 |
| Passing with more than one possible record size | 1,079 |
| Total | 1,352,078 |

**34,420 laws passed** the existence test. Counts below overlap across
columns and rows. Each cell counts spectra once for that size and return.

| Record levels | Message levels | T=2 | T=3 | T=4 | T=6 |
|---:|---:|---:|---:|---:|---:|
| 2 | 6 | 456 | 12,264 | 8,367 | 10,837 |
| 3 | 4 | 0 | 31 | 1,260 | 3,115 |
| 4 | 3 | 0 | 0 | 7 | 540 |
| 6 | 2 | 0 | 0 | 0 | 1 |

The identity fails. The off-grid step with phases 2π√2 j fails because
no two distinct eigenvalues have a root-of-unity ratio. This also
explains why exact cyclic records are exceptional for unrestricted
continuous spectra. We tested one representative of each of the ten
nonempty cells and every size/period choice on the complete spectrum
in two scrambled bases. The algebraic census covers all spectra.
A separate implementation instead puts zero in the message spectrum
and multiplies integer-packed cyclic count polynomials. All membership
and size/period results match by digest.

## 2 · An internal memory can recycle. Can it erase?

A closed system can move information out of a visible record. But two
orthogonal histories cannot both become the same complete state.
If the same arbitrary q-level message must be restored after h independent
binary events with all histories still distinguishable, the return space
must have dimension at least q·2^h. For each history all q basis states
are orthogonal, and distinct histories have orthogonal images under a
unitary. This argument also protects superpositions of the message.
If every trajectory must also pass through a common, perfectly
distinguishable away sector before returning, that sector needs the
same capacity, making the total at least 2q·2^h.

| Binary events | Distinct histories | At return, qubit intact | Including separate away sector |
|---:|---:|---:|---:|
| 1 | 2 | 4 | 8 |
| 2 | 4 | 8 | 16 |
| 3 | 8 | 16 | 32 |
| 4 | 16 | 32 | 64 |
| 5 | 32 | 64 | 128 |

The doubled bound is conditional on mutually orthogonal ready and away
sectors for all alternatives. There is no mandatory extra clock in the
first bound. At D = 12 at most two independent bits fit on return,
or one with the separate away requirement.

The bounds are tight for storage. A history label and the message
suffice at return. For the stronger bound use a flag and an h-bit
cyclic word. Alternate between entering the away sector and returning
while rotating the word once. The first h visits exhibit every binary
sequence over all possible initial words. We checked reversible
transport, the moving qubit and full return of the word. The entire
sequence was already in the initial word. Continuing the process
repeats it. This construction pays for its storage and illustrates
why apparent novelty during a finite window is not a renewable source.

A finite closed unitary has no proper attracting ready subspace. If
that subspace is invariant, so is its orthogonal complement, and its
population is constant. More generally powers of a finite unitary
return arbitrarily close to identity by simultaneous phase recurrence:
partition the eigenphase torus into small boxes and subtract two
powers visiting the same box. Thus even a state that temporarily
looks restored cannot converge irreversibly from outside. An exact
cyclic reset of a visible record can coexist with a reversible
rearrangement of other records. It cannot be an unlimited sink for
new independent information. Alternatives that coherently recombine
and leave no distinguishable history no longer meet the storage premise.

## 3 · Same law, same initial message, different geometry

Take the complete 12-root spectrum. It admits record sizes 2, 3, 4
and 6. Fix the six-dimensional history witness. In appropriate
coordinates one tick advances the slot t modulo six and acts on a
qubit by V = diag(1, exp(2πi/12)). The product spectrum consists of
all twelve roots once. After six ticks the slot returns and the qubit
has relative phase π. After twelve ticks everything returns.

Split the **same** slot states into two diagnostic registers in two ways.
The two-level register A is t mod 2 in both. The three-level
register B is 2t mod 3 in the first and floor(t/2) in the second.

| Slot | Independent (A,B) | Carry (A,B) |
|---:|---|---|
| 0 | (0,0) | (0,0) |
| 1 | (1,2) | (1,0) |
| 2 | (0,1) | (0,1) |
| 3 | (1,0) | (1,1) |
| 4 | (0,2) | (0,2) |
| 5 | (1,1) | (1,2) |

In both descriptions A flips. In the first, B advances by two modulo
three. In the second, B advances by the previous value of A. **The full
two-tick operator is identical in both coordinate descriptions**, even
on coherent inputs. It leaves A fixed and advances B by one. The
one-tick operators have operator Schmidt ranks 1 and 2 respectively.
The carry update is the sum of two independent control terms. In
their respective coordinates the product input |+⟩|0⟩ remains a
product in the first description and has reduced eigenvalues 1/2, 1/2
in the second. These are coordinate-specific test inputs. They are
not asserted to be the same physical superposition.

For the stronger fixed-state comparison, the launch embedding, qubit,
global operator and physical state at each tick are identical for all
input messages in the two readings. We checked the entire evolving
embedding through 36 ticks, including all returns. The distinction
between interaction and independence here comes from the choice of
parts. Survival did not select between them.

Even the protected algebra need not be intrinsic to U alone.
In energy coordinates a phase flip on just the second eigenvector
commutes with U but changes the proposed logical flip on only one
of six energy pairs. Its squared Hilbert–Schmidt distance from the
closest common logical operator is 20/3. A construction determined
uniquely by U and covariant under changes of basis would have to
respect this symmetry. This second comparison varies the embedding.
The [earlier symmetry argument](FOUNDATIONS_RESULT.md) gives broader
context.

### Does checking only returns escape the theorem?

Yes, but it loses the inference. On the same spectrum give one
logical basis vector weights 1/2, 1/10, 1/10, 1/10, 1/10, 1/10 on
the even levels. Keep the other uniform on odd levels. Amplitudes
are square roots of these weights. Six turns still return the code
with exactly the same logical phase flip, and the six translates
span all twelve dimensions. Yet the moving-frame one-step overlap
is diag(0.4, 0), so intermediate histories no longer have equal
overlaps for different messages. Exact renewal can hide dependence
on the message. A scheduled recurrence alone does not certify private
damage correction.

## Provenance and stop

The AGS graph led to [Reader 45](../../birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader45_popper_observability_and_cp_em.py)
and the [Compass recurrence card](../../../../_refactor/handoffs/COMPASS-20261215105247.md).
[Reader 64](../../birth_of_a_compass/self_expanding_compass/learning_to_question_the_instrument/REPORT.md)
distinguishes the map from its instrument setting. The same recurrence
can have different capacity limits. Here even the complete return map
leaves the one-step coupling ambiguous. The [prior damage card](../../../../_refactor/handoffs/KBQA-20261222002646.md)
records the open-system comparison.

Protocol frozen at `6d344e55b`. Seeds 77431 and 77432. Tolerance 1e-8.
Main replay about 1.1 s and 65 MiB peak resident memory on this host.
Ledger SHA-256 `6bcbaf08a07d89708006904937fcbf58d53518229e9939ae5b15d875d1c706fa`.
The digest inside the ledger covers sorted spectral memberships, distinct
from the ledger hash. No claim of experimental resource efficiency.

**Stopped at 3/3.** Coherent survival constrains compatible laws. It
does not generate a mechanism that chooses among those laws. To claim
self-repair one must account for a source of fresh damage and the fate
of its information. The closed model cannot supply indefinite irreversible
renewal on its own. OFF-FRAME for a complexity crossing.
