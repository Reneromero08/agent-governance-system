# When the angle between pairs matters

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B orientation.py --verify && python3 -B orientation_check.py && python3 -B orientation_rank.py && python3 -B orientation_view.py
Research-Gate: diagnostic matched marginal counterexamples and exact local response bounds

[Switch the coupling](orientation.html) · [Frozen test](ORIENTATION_PLAN.md) · [Ledger](orientation.json) · [Previous result](PROPAGATION.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**Handedness belongs in the geometry. It is sufficient for four modes.**
With six modes and two unequal couplings, even all possible measurements
on up to three modes together can miss which receiver wins. The missing
information can itself be represented as an angle between two pairs of
modes. This is a statement about the order of correlations in a quantum
state. The experiment requires no extra physical spatial dimension.

## The deciding example

Six modes A through F. A and C have the extra couplings, with strengths
1 and 1/2. B sends the bit. In both states every distinct pair has
correlation −1/5 and distance √(12/5). Both have exactly the same signed
triple correlations, including nonzero ones. We checked all 6 single,
15 pair and 20 triple reduced density matrices. No classifier given all
those matrices can tell these states apart.

| Receiver at t = π/2 | State + | State − |
|---|---:|---:|
| A | −0.0172 | −0.0172 |
| C | −0.0952 | −0.0952 |
| D | +0.0586 | +0.0586 |
| E | +0.1084 | **−0.2195** |
| F | **−0.4549** | −0.1270 |

Each response is half the difference in Z expectation between the two
messages. The sign tells a receiver whether to invert the reading.
The largest magnitude gives the best single-read success probability,
(1 + |response|)/2. **F wins at 72.7% in one state and E at 61.0% in
the other.** Removing C's extra coupling makes the two signal histories
identical. The [full density-matrix check](orientation_check.py) reproduces
both histories independently of the reduced predictor and sector solver.

### What changed?

Consider the unit vectors X_A X_C |ψ⟩ and Z_B Z_F |ψ⟩. Their inner
product is real because the two operators commute. The new angle is
defined by the cosine

    Q = ⟨X_A X_C Z_B Z_F⟩ = 1/5 ± √2/5.

It is about 61.1° versus 94.8°. This angle is accessible by multiplying
four local outcomes per preparation and averaging. A single shot does
not supply the expectation. No detector positions were used. The
previous geometry had one vector per mode. This construction also
gives a vector to a pair observable. It generalizes the idea of
handedness without declaring a new direction in physical space.

The two states are coherent superpositions. For preparation only, group
AB, CD and EF. Let s be three two-mode singlets. Let v be the normalized
alternating sum of the permutations of the triplet states +, 0 and −
across these three pairs. Both states have total spin zero. The triplets
rotate together by a determinant-one matrix, preserving the alternating
tensor. We used

    |ψ±⟩ = √(2/5) |s⟩ + √(3/5) (±1 + i)/√2 |v⟩.

The imaginary part of the relative amplitude is fixed. Its real part
changes sign. A two-mode observable leaves at least one preparation
pair untouched and has zero cross term between s and v. Rotational
invariance makes every three-axis tensor proportional to the
antisymmetric tensor. Its nonzero Pauli products contain one Y, so
their matrices are imaginary in the basis where s and v are real.
They depend on the imaginary cross term only. A four-mode product can
see the real cross term. The grouping prepares a witness. It never
enters the Hamiltonian as a layout.

## How much extra information?

For a **fixed** sender i, receiver j, and two marked modes a,b, the
following counts apply to predicting the entire time curve. They count
additional independent linear expectation values over all pair and
triple data. They are not an information-theoretic bit count. A
single prescribed time can use a time-specific combination.

| Number of modes | Additional quantities when a,b,i,j are distinct |
|---|---|
| 4 | None. Total spin zero fixes the fourth moments. |
| 6 | One, Q = ⟨X_a X_b Z_i Z_j⟩. |
| 8 or more, even | Two suffice and can vary independently. Use Q and R = ⟨Z_a Z_b Z_i Z_j⟩. |

If any labels coincide, at most three sites are involved and the old
information suffices. The six-mode counterexample establishes the first
possible failure among even singlet sizes. The general upper bound is
a consequence of the interaction law. The count of linear quantities
is a further deduction after the frozen test.

### Why four sites always suffice for these couplings

Use S_r = σ_r/2, J = Σ S_r and H = J²/2 + (S_a + S_b/2) · J.
All pairs interact directly. Every singlet is stationary. Write a sign
s at the sender with (I + i s Z_i)/√2 and read Z_j as in [the earlier
experiment](PROPAGATION.md). The response is

    D_ji(t) = −Im ⟨ψ| Z_j exp(−itH) Z_i |ψ⟩.

For any operator O on the sender and marks, J_r O|ψ⟩ = [J_r,O]|ψ⟩
for component r. Terms on other sites commute with O. Therefore H
acting on O|ψ⟩ is equivalent to a local linear operator acting on O,

    L(O) = ½ Σ_r [J_r,[J_r,O]] + Σ_r (S_a,r + S_b,r/2) [J_r,O].

Here J inside each commutator can be restricted to the sender and
marks. Repeating the identity proves it for the full exponential.
Start at Z_i and evolve only this operator. The final multiplication
by Z_j adds at most one site. The [reduced predictor](orientation_local.py)
uses static moments on this set and a matrix of size at most 64 by 64,
independent of the number of other modes. This gives a general upper
bound of m + 2 sites for m marked terms of this form. It provides no
general lower bound for other interactions.

### Why the extra terms reduce to two

Rotational invariance leaves three contractions at four distinct sites,
one for each pairing. Write Q₁ = ⟨XXZZ⟩, Q₂ = ⟨XZXZ⟩ and Q₃ = ⟨XZZX⟩
in the order a,b,i,j. The tensor is the sum of these three coefficients
times the three products of Kronecker deltas. Thus Q = Q₁ and
R = Q₁ + Q₂ + Q₃.

The Hamiltonian is real symmetric in the Z basis. Transposing the
transition amplitude shows that conjugating the input swaps sender
and receiver. Fourth moments are unchanged under conjugation, and
the two unmarked sites have interchangeable roles in H. Therefore
the fourth-order part is symmetric in i and j. It weights Q₂ and Q₃
equally. Only Q₁ and Q₂ + Q₃ enter. The independent examples below
also ensure this symmetry holds coefficient by coefficient.

At four modes the spin constraint replaces the last Pauli operator
on a singlet by minus the sum of the other three on that axis. The
[predictor](orientation_local.py) reconstructs all invariant moments
from a triple this way. At six modes every balanced string has product
of all six Zs equal to −1. R is minus the correlation of the unused pair.
At eight modes and above neither reduction is generally available.

### Exact rank and the first difference in time

The [symbolic check](orientation_rank.py) applies integer-scaled
commutators to the sender operator. The coefficients of Q₁, Q₂, Q₃
in successive derivatives of the response at t = 0 are

| Derivative | Q₁ | Q₂ | Q₃ |
|---|---:|---:|---:|
| First | 0 | 0 | 0 |
| Third | −27/16 | 21/16 | 21/16 |
| Fifth | 2713/256 | −3809/256 | −3809/256 |

Even derivatives of this real fourth-moment contribution vanish by
complex conjugation. The two-column minor is 22935/2048. For the primary
six-mode example R is fixed, so the third derivative of the difference
is −3 ΔQ. The separation begins at cubic order in time. It is not a
rounding artifact at the chosen measurement time.

For the independent-direction check, use two four-mode blocks with
orthogonal singlets u and v in each. The two global states
(uu ± vv)/√2 agree on every set of up to three modes. At least one
block is touched at most once, where the transition matrix element
vanishes by orthogonality and spin symmetry. The code chooses u as two
singlets and v as two triplets coupled to spin zero. On two sites from
different pairs in one block, the transition is proportional to the
axis delta, with magnitude 1/√3. Assigning the four observed sites to
the blocks in the three possible pairings isolates differences of
(2/3,0,0), (0,2/3,0) and (0,0,2/3) in the quartet moments. The two
nonproportional derivative rows therefore require two independent
linear measurements for a universal linear reconstruction. Mixtures of
these pairs at fixed block-assignment weights give continuous independent
variations at unchanged lower moments. Extra spectator singlets extend
the construction to larger even sizes by the same support bound.

## What the tests covered

[Plan](ORIENTATION_PLAN.md) committed as `bf495fd5f` before calculation.
The [independent simulator](orientation_model.py) uses exchange
permutations and both message signs. The [audit](orientation.py)
compares it with the local predictor at 0, π/6, π/2, π, 3π/2 and 2π,
under each law, with absolute tolerance 10⁻⁹. It checks conservation,
zero initial response and cyclic relabeling. Every matched marginal
agreed within 10⁻¹⁰. Every predictor check passed. The ledger saves
all orderings and winners, tie counts, signal gaps, and one deterministic
example per family. Sites in each record use its order array to recover
original labels. A winner of −1 denotes a tie.

| Paired inputs | Switches at π/2, strict comparisons | Switches across five positive times, strict comparisons | Ties across five times |
|---|---:|---:|---:|
| Primary six-mode pair | 48 / 180 | 312 / 882 | 18 |
| All eight six-mode pairs, including primary | 624 / 1,428 | 2,280 / 6,768 | 432 |
| Eight-mode transfer | 0 / 320 | 288 / 1,792 | 448 |

The eight-mode transfer used two copies of a tetrahedral singlet and
two copies of its conjugate with relative sign ±. At π/2, 128 of its
448 choices tied and no strict winner changed, even though 864 signed
receiver responses changed. Switches occurred at π and 3π/2. A changed
signal does not guarantee a changed winner. These correlated choices
are a counterexample census, not an estimate of prevalence in nature.

The fresh check used 32 projected complex singlets per size, 4, 6, 8
and 10. The reduced rule reproduced all 36,096 off-site responses for
the two-mark law across the six times and all the one-mark controls.
For comparison, simply deleting all fourth moments changed 20, 27, 50
and 62 fresh winners respectively at π/2. Even in four modes deletion
failed although the omitted values were recoverable. This is why the
necessity result rests on matched input states.

**Limit.** We have identified a hierarchy of quantum correlations
that determines the response under this collective law. This is a
state-vector calculation without measured photons or a spatial travel
front. A remaining question is whether the new pair angles can be
obtained from the same preparations as the lower moments at reasonable
precision, particularly near a tie.
