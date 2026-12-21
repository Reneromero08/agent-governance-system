# One uninterrupted history contains the alternatives but leaves the receiver ambiguous

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B endogenous.py --verify && python3 -B endogenous_check.py && python3 -B endogenous_view.py
Research-Gate: diagnostic theory, three rounds complete, stopped

[Contract](ENDOGENOUS.md) · [Interactive comparison](endogenous.html) · [Ledger](endogenous.json) · [Calculation](endogenous.py) · [Cross-check](endogenous_check.py) · [Lab history](GOAL.md)

**The clock visits all the comparison states by itself.** No outside
switch chooses the input. In a candidate description, a record A takes
different values while B and C are the same. The next B changes in
response. But two descriptions can agree on those exact physical
visits and on every A and B symbol everywhere, yet disagree on whether
C gets a copy. Internal variation alone did not identify an intervention
or its geometry.

The distinction from [the preceding result](INTRINSIC_RESULT.md) is
important. That counterexample matched one coherent trajectory but had
to prepare different physical alternatives in the two descriptions.
Here even the alternative states being compared are identical across
the two readings. They occur at different times, never as different
futures of an identical complete state.

## What the geometric algebra document contributed

Raúl's *The Development of Geometric Algebra: From Hamilton and
Grassmann to Clifford and Beyond*, sections 3 and 4, separates two
questions. Grassmann's exterior product measures independent directions.
Clifford's discussion of products acting on vectors motivates asking
what transformation actually carries one configuration to another.
We used both questions, with U as the only physical transformation.

For columns X = [x_1 ... x_k], compute the squared norm of their
exterior product as det(X* X). This works in the real or complex field
with its given inner product. The antisymmetric coefficients of
x wedge y change sign if the two vectors are exchanged. For rays that
sign is not a physical arrow of influence. Replacing one representative
by its negative also changes the sign. We verified the wedge norm,
transport by U and reversal separately. No general multivector inverse,
quaternion coordinate system or three-dimensional space is assumed.

Local source in Downloads/Pierce is
`The Development of Geometric Algebra_ Grassmann, H....docx`, SHA-256
`400cfd5d34be556e1ae6993929be4e8f35453cf3c327ab001528e6e0fd21012d`.
The source inspired the test. No historical assertion is needed for it.

## 1 · Which alternatives occur without intervention?

Input to the fresh test is a single reversible step U in a random
basis. No initial state, observer, tensor split, measurements, graph
or control alphabet. We test existence of a particular kind of orbit.
We do not assume that every launch realizes it.

**Criterion.** Some unit vector x has squared wedge volume one for
x, Ux, ..., U^(D−1)x exactly when U's eigenvalues are a complete
regular D-gon on the unit circle, up to a common phase compatible
with the field. Unit volume is equivalent to orthonormality because
each column is normalized. In that basis U advances one slot at a
time and sends the last slot to a phase times the first, proving
necessity. Conversely, choose equal weight 1/D on every eigendirection.
All nonzero lags below D have zero overlap by summing roots of unity.
Use conjugate pairs for a real vector. These are witness states,
with no preferred starting point.

The numerical test uses vanishing traces of powers 1 through D−1.
Newton's identities then leave only the leading and constant terms of
the characteristic polynomial. The checker separately inspects angular
gaps and obtains another orbit by Fourier projection. Exact conclusions
for the ideal clock follow from the proof, not floating-point zeros.

| System | Identity and generic controls | Root clock | Internal visits | Rank across three visits per symbol |
|---|---|---|---|---:|
| Real 16 | Both fail | Pass | 0, 8 | 6 |
| Complex 16 | Both fail | Pass | 0, 8 | 6 |
| Complex 45 | Both fail | Pass | 0, 15, 30 | 9 |

The generic draws and identity had nonzero first trace. This only
excludes the specified full orthogonal history. It does not exclude
other kinds of record. Two random presentations per law agreed. For
each passing presentation, two choices of spectral phases and every
cyclic origin gave unit squared volume on the 3q columns. Repeating
a column gave zero. Advancing each q-dimensional span by U gave the
next span. Overlap with the preceding span was zero.

**Prior counterexample.** The matched involutions have U² = I. Their
shared physical trajectory only visits two rays, with squared overlap
1/4 for binary or 1/9 for ternary. The corresponding squared areas
are 3/4 and 8/9. Every consecutive triple has zero volume. Neither
interpretation supplies the previously separate orthogonal alternatives
on that trajectory. The extra requirement excludes both interpretations
as examples of the desired internal comparison. It does not pick a winner.

## 2 · Does an earlier record make a subsequent difference?

The clock has no labeled parts. Search for consistent descriptions of
the orbit with B as a q-symbol source, A as a q-symbol record and C
as a possible second record. We chose D = q²(q+2) to leave room for
these labels. This is an explicit test family, not a derivation of the
number of roles. One step always advances the same clock by one.

At equally spaced times t_b seek these consecutive labels in order
(B,A,C). The letters denote coordinate readings only.

    (b,0,0) -> (b,b,1) -> (0,b,f(b)).

At the first tick A captures b. On the next tick B returns to zero
and A still contains b. This event is part of U, with no reset command.
Observing only the middle states would confound B with A. Therefore
also require all q² combinations with C = 1 on the **same orbit**.

    (b,a,1) -> (g_a(b),a,f(a)),     g_a a permutation, g_a(a) = 0.

All comparison times below are zero-based. Rows give current A and
columns give current B. Off-diagonal comparison times follow the frozen
first-available rule.

| A | Binary B=0 | Binary B=1 | Ternary B=0 | Ternary B=1 | Ternary B=2 |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 3 | 1 | 3 | 5 |
| 1 | 5 | 9 | 7 | 16 | 9 |
| 2 | — | — | 11 | 13 | 31 |

**Concrete binary comparison.** At tick 1 the readings are (0,0,1).
At tick 5 they are (0,1,1). Only A differs. The next B is respectively
zero and one. Every binary witness implements B next = B XOR A in
these contexts. More generally, at fixed B = b the choice a = b gives
zero. Every other a gives a nonzero result because g_a is a permutation.
Thus the dependence is exact, but it is forced by the tested record
requirements. It is not independent evidence of agency.

The unconditional process can be calculated by advancing one integer
modulo D. No second history, externally actuated choice or measurement
occurs. The matching of contexts is a property of an assignment on
that history. A genuine experimental intervention would need independent
grounds for holding the rest fixed. Here the outside analyst supplies
the criterion for comparing visits.

## 3 · Same physical comparisons, different destinations

In the binary case compare these two completions. They also agree on
which physical alternative represents each input.

| Visit | Current B A C | Next B A | Next C in I | Next C in II |
|---:|---|---|---:|---:|
| 1 | 0 0 1 | 0 0 | 2 | 2 |
| 5 | 0 1 1 | 1 1 | 2 | 0 |
| 3 | 1 0 1 | 1 0 | 2 | 2 |
| 9 | 1 1 1 | 0 1 | 2 | 0 |

At the diagonal visits 1 and 9, the source returns to zero. In I
only A identifies the earlier B. In II both A and C independently
identify it. This difference survives a global permutation of symbol
names. Even the number of individually readable copies differs.

**What is fixed.** For a given g, the algorithm first assigns each
slot (B,r), with r a residual index. It then assigns each r a distinct
(A,C) label. Changing f preserves the entire B operator algebra, as
it is a common relabeling of r in every B column. It also preserves
all the A symbol projectors at all times. In the sorted completion,
the number of unfilled C labels per A is independent of f. All paired
inputs have identical labels, including C = 1. The physical vectors
and their exterior products are exactly the same.

**What changes.** The two C definitions are related by a permutation
of C that depends on A. This can alter which information is visible
in C alone. It is more than changing names by one permutation of C.
The complete A operator algebra need not stay fixed. Once a physical
C apparatus is specified, there is no contradictory prediction.
The missing information is what makes one C the same receiver across
these contexts.

### Exact enumeration

For each a, there are (q−1)! permutations sending a to zero. Thus
there are ((q−1)!)^q tables g. For the residual cells, the blank
(A,C) = (0,0) and comparison row (a,1) are already occupied. Hence
f(0) has q choices and each other f(a) has q+1. Distinct a values
never collide. There are q(q+1)^(q−1) assignments per g, including
q constant and q times q! injective assignments.

| Symbols | g tables | Total (g,f) | C constant | C partial | C identifies A |
|---|---:|---:|---:|---:|---:|
| 2 | 1 | 6 | 2 | 0 | 4 |
| 3 | 8 | 384 | 24 | 216 | 144 |

The enumeration covers the frozen functions with sorted leftover
slots, not all factorizations. These counts are neither priors nor
independent experimental trials. Even fixing the first g, there are
constant and perfectly informative readings of C.

### Separable controls and the earlier geometry

After labeling, take the equal coherent sum over the q visits and
compare the fully dephased mixture of the same product states. This
is an analyst control, never an operation required to generate the
visits. At capture both individual A and B states are I/q and C is
fixed. The separable mixture keeps those local states. After B returns
to zero, the coherent state is a sum over |0,b,f(b)>. The purity of
A and of C is the sum of squared frequencies of f's values. It ranges
from one for constant f to 1/q for injective f. Dephasing keeps C's
reduced state and all symbol probabilities. A loses off-diagonal terms
when f repeats. Perfect symbol transfer survives removal of entanglement.
Neither the entanglement assignment nor the copy count selects the
physical split.

### Why the symmetry matters

On an unmarked cycle, translating every visit by one tick preserves
the law. Any scalar test of a fixed-length window invariant under
simultaneously changing basis with U must give the same value on
the next window, since applying U advances every vector in the window.
Relative spacings and families of possible contexts survive this
symmetry. A distinguished intervention time does not follow. The
different f tables show a further ambiguity even after agreeing to
compare the same moments. Detecting independent directions is weaker
than identifying a source and destination.

## Audit and stopping decision

Preregistered in `94710dbd1`. The ledger covers 18 fresh presentations,
six previous cases, 390 rule pairs and one table per copy category
for each q. It checks the full B matrix units and A symbols over the
enumeration. The separate checker shares the global input generator,
reads the prior ledger, reconstructs an alternative orbit from Fourier
components, counts by inclusion-exclusion and checks the stored tables
and reduced states directly. Numerical tolerance 1e−8.

At D = 45 a dense complex128 step or orbit basis occupies 32,400 bytes.
The eigenanalysis uses order D³ work. Each origin checks 3q columns
by a Gram determinant. The catalog uses q+2q² distinct constrained
slots, 10 of 16 or 21 of 45. The full label maps, search and phase
controls are analyst costs. The ledger run took 0.86 seconds and
45,008 KiB peak resident here, excluding the independent checks and
viewer. There is no measured physical or computational advantage.

Ledger SHA-256 `9c0e2e4bd83b946da6b1126d552191951fdb2f527aa48cc646c8363ff6b35a17`.

**Stop at 3/3.** The tested systems admit internally occurring
comparisons and conditional record use. They did not uniquely generate
an intervention, observer or causal geometry. The result does not rule
out other dynamics or establish any spatial dimension. No fourth round
or supplied-network follow-up. OFF-FRAME for a complexity crossing.
