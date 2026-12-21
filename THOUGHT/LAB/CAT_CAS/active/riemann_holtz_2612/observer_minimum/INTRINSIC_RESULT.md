# One physical trajectory admits both perfect transfer and isolation

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B intrinsic.py --verify && python3 -B intrinsic_check.py && python3 -B intrinsic_view.py
Research-Gate: diagnostic theory, three rounds complete, stopped

[Contract](INTRINSIC.md) · [Interactive comparison](intrinsic.html) · [Ledger](intrinsic.json) · [Calculation](intrinsic.py) · [Independent construction](intrinsic_check.py) · [Lab history](GOAL.md)

**The law determines relations between times. It did not determine who
can observe what.** In particular we matched the very same global step
and the same coherent state at every tick in two descriptions. In one,
a blank A could learn every input symbol of B exactly. In the other,
B could have no influence on A. The descriptions differ in which
degrees of freedom count as A and B, hence in what it means to vary B.
A trajectory can be identical while those counterfactuals differ.

This rules out a general inference from the law to a unique writing
relation under the criteria here. It leaves room for other kinds of
relational structure. Neither the input state used in the counterexample
nor any measurement is supplied to the law-only calculation.

## What changed

[The previous study](HISTORIES_RESULT.md) supplied a pure starting ray
and the ability to test return to it. Here the input is one reversible
step U on a finite inner product space. The field, dimension, inner
product and tick are given. No initial state, measurement alphabet,
split, observer, graph or intervention is given. The analyst can inspect
the whole matrix. The system is never assumed to run our diagnostics.

We require that changing basis simply change the coordinates of anything
inferred. Multiplication of U by a common phase is irrelevant to ray
motion. Using just symmetries commuting exactly with U already gives
the obstruction below. Including projective symmetries can only impose
more constraints. All primary lag scores were checked under a global
phase change, or sign change in the real case.

## 1 · Motion gives a geometry of elapsed time

The overlap of an actual ray with itself after k steps needs a starting
ray. Instead compute the *range* of

    |x* U^k x|²,     ||x|| = 1,

and the state-independent score S(k) = |tr(U^k)/D|². These are
different questions. S is the squared overlap of the normalized
evolution matrices under the Hilbert-Schmidt inner product. It need
not equal the experience of any specified trajectory. The chord
distance sqrt(1 − S(t−s)) is a pseudometric on times. Indeed the
rank-one projectors on the normalized matrices have Frobenius
distance sqrt(2) times that expression. Two times coincide under it
exactly when their steps agree up to a scalar phase.

For a complex space, x* U^k x ranges over the convex hull of the
eigenvalues of U^k. Expansion in the eigenbasis gives arbitrary
probability weights. The maximum squared modulus is one. The minimum
is zero if the hull contains zero. Otherwise the smallest covering
arc has width w below pi and its endpoint chord gives cos²(w/2).
For real x only the symmetric part contributes. Take the interval
between its extreme eigenvalues before squaring.

| Law and field | Possible one-step squared overlaps | Trace score |
|---|---:|---:|
| Identity, all | 1 only | 1 |
| Generic real 4 | 0 to 0.642068 | 0.034831 |
| Generic complex 4 | 0 to 1 | 0.017737 |
| Generic complex 9 | 0 to 1 | 0.008928 |
| Clock, all | 0 to 1 | 0 |
| Two-step return, both 4s | 0 to 1 | 0 |
| Two-step return, complex 9 | 0 to 1 | 1/9 |

The real generic step forces *every* ray to move, yet it tells us
nothing about which ray was prepared. The clocks give equal maximal
distance between all distinct times modulo D. Thus these distances
do not even recover the order of ticks in those examples. The time
step was supplied. There is no spatial inference.

## 2 · Could a symmetry carry an observer along with it?

Let a selected operator F obey F(V U V*) = V F(U) V* for every basis
change V. Taking V=U gives U* F(U) U = F(U). Its expectation is
constant on every trajectory. Likewise any invariant scalar of U
and a single current state is unchanged by advancing that state.
Comparing two times is different because it introduces a relative lag.

The important loophole is an **unordered family**. It might be selected
uniquely even when no member is individually distinguished. Let the
family be finite, with distinct members such as projectors or operator
algebras. Every continuous path of symmetries starting at identity must
fix each member. A continuous image in a finite set cannot jump between
distinct members.

* In complex space diagonalize U and turn on each eigenphase continuously
  from zero. The path commutes with U and ends at U.
* In real space use planar rotation blocks. Pair minus-one lines into
  rotations by pi when possible. If the determinant is positive this
  reaches U. With negative determinant, doubling the rotation angles and
  leaving all sign lines unchanged reaches U². All paths commute with U.

Consequently, in the complex case and the positive-determinant real
case every such role is individually preserved. For a preserved
operator algebra M, U* M U = M. Two states agreeing on M agree there
forever. An initially blank role cannot acquire a distinction from
outside. An operation commuting with M cannot affect its later
statistics either. This allows internal evolution of an existing record.

In the remaining real case a role may exchange with another. After
two steps it must return as a set. A difference visible there after
one tick was already present in the partner. The law can select
transport without selecting a newly created record across the family.

**A real exception was actually found.** In the four-cycle take unit
vectors x and y along the simple +1 and −1 eigenlines. The unordered
lines through (x+y)/sqrt(2) and (x−y)/sqrt(2) survive every real sign
choice and are swapped by U. Replacing U by −U exchanges the original
eigenlines and leaves the pair intact. In the complex control, changing
y to i y commutes with U and gives another pair having squared overlap
1/2 with each original line. That construction no longer identifies
a unique pair.

These arguments concern finite identifiable families of fixed roles.
They do not exclude a continuous orbit of possible descriptions,
a state-selected reference, open dynamics or approximate records.

## 3 · Same law, same state history, incompatible accounts of writing

An independent test of sufficiency uses the two-step return law. It
has q eigenvalues −1 and q²−q eigenvalues +1, with q = 2 or 3.
Only for this counterexample introduce two possible q by q coordinate
systems. Both use an initial symbolic blank |0> for A. Write
R(v) = I − 2 vv* for reflection in the direction of a unit vector v.

**I · Isolation.** Choose w with its first two entries
sqrt((1+1/q)/2) and sqrt((1−1/q)/2), the rest zero. Use R(w) on A
and identity on B. A changes but its output is identical for every B
input. The full evolution factors, so no influence between these
roles is possible for independent preparations.

**II · Transfer.** Conditional on symbol b in B, use R(|0>) on A
for b = 0. For b > 0 use R((|0>−|b>)/sqrt(2)), which exchanges A's
levels 0 and b. Thus on the blank input the first tick gives

    |0,0> -> −|0,0>         |0,b> -> |b,b>  for b > 0.

The sign matters for superpositions. Every symbol survives in B.
A perfectly records it for one tick. Both descriptions return to the
blank on the second tick. Each conditional block has precisely one
negative direction, giving the same global multiplicities as I.

### Why the physical trajectory really is identical

Let x be the product of blank A and the equal coherent sum of B
symbols. For either law L, x* L x = −1/q. For an involution the
negative and positive projections are (I−L)/2 and (I+L)/2. The squared
norms of the two pieces of x are therefore (1+1/q)/2 and (1−1/q)/2
in both descriptions. Match the normalized pieces inside each eigenspace
and extend each match to orthonormal bases. This gives coordinate maps
F_I and F_II into the same physical matrix U satisfying

    U F_i = F_i L_i,          F_I x = F_II x.

It follows that every physical vector U^t F_i x coincides, including
phase. There is no cutoff. The independent checker constructs the
map again by reflecting one negative normal onto another and correcting
the launch within the two eigenspaces. It verifies the matrix identities.

**What does not coincide.** The separate alternatives F_i |0,b> and the
operators defining the two records are different in physical space.
Only the coherent launch is matched by design. We did not hold a
specified sender intervention fixed and obtain conflicting physical
predictions. Choosing that intervention would give additional structure.
This example shows precisely what a complete state history leaves out.

| Conditional descriptions | A response to varying B at ticks 0, 1, 2 | A purity at tick 1 on matched launch | Symbols retained in B |
|---|---|---:|---:|
| Isolated, all | 0, 0, 0 | 1 | all |
| Transfer, real or complex 4 | 0, 1, 0 | 1/2 | 2 of 2 |
| Transfer, complex 9 | 0, 1, 0 | 1/3 | 3 of 3 |

Response is maximum trace distance between conditional A states for
different input symbols. It diagnoses distinguishability under a
candidate split. It grants no access to a measurement.

**Separable knockout.** In II the coherent output is a signed equal
sum of |b,b>. Both reduced states are I/q. Dephasing the input symbols
gives an explicit separable mixture of those product outputs, with the
same two reduced states and the same perfect symbol correlations.
Projection onto the coherent output would accept that mixture with
probability 1/q. This is an analyst's comparison. In I the coherent
state stays a product. Entanglement here is relative to which roles
are chosen. The two dephased mixtures need not be the same physical
preparation.

## Reproducibility and limits

Preregistered in `55df3fcd8`. Twelve laws, each in two globally rotated
bases. The three generic draws are examples. Repeating their presentation
tests covariance. The ledger contains 272 triples over lags 1 through
2D. The independent checker shares only the input generator and paths
from the calculation. It uses eigenvalue segments and triangles, Fourier
projectors on the four-cycle and a second reflection construction for
all six matched presentations. The algebraic arguments cover arbitrary
times where stated. Floating checks use absolute tolerance 1e−8.

Only U is required by the first two tests. At D = 9 a complex128 matrix
takes 1,296 bytes. The main lag sweep makes 2D dense updates and spectral
calculations per presentation, order D⁴ work. Generator checks sample
17 path parameters in addition to verifying the endpoints and
commutation. Conditional constructions use complete dense frames and
test all q symbols, coherent sums and mixtures. The ledger run took
0.23 seconds and 46,280 KiB peak resident here, excluding the replay
and independent verification. This is a mathematical diagnostic with
no physical implementation or timing advantage claimed.

Ledger SHA-256 `33f66a933ec23e3af7a04fa50c84b1f245add7ab97fe6189fe502c7910cd45d7`.

**Stop at 3/3.** Dynamics alone determines possible motion and some
symmetry relations. In this model it does not identify which
counterfactual alternatives constitute a change to one observer while
leaving another fixed. No spatial dimension or universal impossibility
claim follows. Earlier supplied-network studies remain closed.
OFF-FRAME for a complexity crossing.
