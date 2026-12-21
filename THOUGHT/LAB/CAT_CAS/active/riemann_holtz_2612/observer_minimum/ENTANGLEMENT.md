# One geometry survives. Can three coexist?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B singlet.py --verify && python3 -B singlet_shape.py && python3 -B singlet_bell.py --verify && python3 -B singlet_view.py
Research-Gate: diagnostic quantum-state reconstruction and separability proof

[Move the slider](singlet.html) · [Standing goal and protocol](ENTANGLEMENT_GOAL.md) · [Exact records](singlet.json) · [Bell checks](singlet_bell.json)

**An observer looking in one polarization basis can lose all entanglement
without losing a single distance.** Even the entire joint outcome
distribution in that basis survives. What requires entanglement in this
model is the ability to balance the whole system exactly in two or more
incompatible bases.

For example, take four distinguishable optical modes with one polarization
qubit each. Each alone always looks like a fair coin, whatever polarization
you measure. Before the intervention, the four outcomes sum to zero on
every trial when all four are measured along the same axis. Try this on
fresh copies along X, Y or Z and it works for all three choices.
After dephasing in Z, it still works in Z. In X and Y all sixteen patterns
now have the same probability. Only six of those patterns balance.

In a geometric construction below, four vectors specify four planes
enclosing a tetrahedron. In Z those planes still enclose exactly the
same tetrahedron. The X and Y constructions each gain an escape direction.
The geometry belongs to a space of correlations. Physical spacetime,
light propagation, gravity and the existence of matter remain open.

## What went in

We supplied distinguishable sites, a two-dimensional Hilbert space per
site, a common polarization frame, a state preparation rule and a choice
of distance. We supplied no spatial coordinates, pair couplings with
different strengths, graph, embedding dimension or target shape. The
generator projects onto zero total spin, treating every permutation
alike. This **imposes** collective balance. It does not explain why a
universe would choose that sector. Different amplitudes break the
symmetry of particular states. Labels alone cannot create a preferred
neighbor in a permutation-invariant state.

The [frozen protocol](ENTANGLEMENT_GOAL.md) committed at `8bda9c594`
covers the singlets, distance maps, pair graphs and controls. The
half-space interpretation, exact rank audit and rotated Bell test are
subsequent deductions and diagnostics on the same data. No optimization.
OFF-FRAME for a complexity crossing. These are calculated quantum
predictions, with no physical photons, QEMU timing or quantum hardware run.

For N = 2m use all bit strings of weight m. For strings x and y differing
in 2k positions the singlet projector entry is

    P(x,y) = (−1)^k / ((m+1) binom(m,k)).

The [generator](singlet.py) verifies the scaled projector identity with
integers. The [independent check](singlet_check.py) constructs the
collective raising operator on this sector and compares its kernel
projector by spectral decomposition. For the balanced sector the
raising kernel has spin zero since J−J+ = J² − Jz² − Jz. Each draw uses
a different complex integer vector before projection. These draws are
exchangeable across sites, not a uniform sample of all pure quantum
states. The conditional projection success probability is outside
this mathematical test.

## Exactly what the intervention preserves

All one-site states equal I/2 by rotational invariance. Complete local
dephasing discards off-diagonal entries of the global density matrix
in the product Z basis. This is a lottery over product strings, hence
fully separable. Every single-site measurement has its original
distribution, including arbitrary local POVMs. This does not promise
unchanged joint outcomes for arbitrary settings on different sites.
Every Z string keeps its probability. A second control replaces the
state by the product of its one-site marginals, erasing all correlations.

In fact the first control is the **only** fully separable state with
that full Z distribution. In any product component, variances of the
Z outcomes add. A mixture can have zero total variance only if every
component has zero total variance, including no variation of its mean.
Every qubit in every component must therefore be a Z eigenstate. The
joint probabilities then fix the entire mixture.

| State | Each site | Variances of total X, Y, Z | Original Z map | Entangled pairs |
|---|---|---|---|---|
| Singlet | I/2 | 0, 0, 0 | Yes | Varies |
| Dephased | I/2 | N, N, 0 | Yes | None |
| Independent | I/2 | N, N, N | Only if already independent | None |

For the viewer, mix fraction t of the original state with 1 − t of its
dephased state. X and Y variances are each N(1 − t). The variance
witness detects entanglement for every t > 0, even when there are no
entangled pairs. This interpolation describes a mixture of two states,
not an assumed law of physical time evolution.

## The geometry and its limit

Let Cᵃ be the matrix of correlations of ±1 outcomes on a common axis a,
with diagonal one. For every real w, wᵀCᵃw is the expectation of the
square of the weighted outcome sum. Thus Cᵃ is a Gram matrix of unit
vectors uᵢ, determined up to isometry in their span. Choose chord distances

    dᵃ(i,j)² = 2 − 2 Cᵃᵢⱼ.

Opposite outcomes are far apart in this convention. Entanglement need
not imply proximity. The squared length of the vector sum equals the
variance of the total here because all local means vanish. Equivalently,

    ||Σ uᵢ||² = N² − Σ over i<j of dᵃ(i,j)².

So closure is testable from the calibrated distances alone. A singlet
has Cˣ = Cʸ = Cᶻ = C and C 1 = 0. Dephasing leaves Cᶻ fixed and replaces
the other two matrices by I. A single map can always be reproduced by
classical sampling from its outcome distribution.

**Why a separable replacement fails across axes.** For a product of
qubits with Bloch vectors rᵢ, variances of the same-axis totals add.
The sum of all three variances is Σᵢ(3 − |rᵢ|²) ≥ 2N. For two perpendicular
axes it is at least N. Mixing adds nonnegative variance of the component
means. These bounds cover every fully separable qubit state including
arbitrary shared randomness. They use Pauli units ±1. They are instances
of [collective spin separability tests](https://arxiv.org/abs/0806.1048).
No assumption about purity of the replacement is needed.

### From vectors to a polytope

A point cloud always has a bounded convex hull. To ask a stronger question,
use the vectors as unit face normals and keep the intersection of
uᵢ · x ≤ 1 in their minimal span. This construction is a choice. The
distinction between bounded and unbounded now has a precise meaning.

For all 512 draws and eight controls the [rational rank check](singlet_shape.py)
verifies rank N − 1 and sum zero. Write U for the matrix of normals as
rows. The image of U is exactly the zero-sum hyperplane. The slack
coordinates s = 1 − Ux range over sᵢ ≥ 0 with Σsᵢ = N. That is a simplex
with N vertices in N − 1 dimensions. For four modes it is a tetrahedron.
This dimension grows with system size. It gives no preference to three
physical dimensions.

For any t < 1 the transverse Gram matrix tC + (1 − t)I is strictly
positive definite. U maps onto all of N-dimensional space. The slack
region is the entire nonnegative orthant and is unbounded. The Z
simplex stays unchanged. This abrupt rank change requires exact data,
while the variance gap is continuous and can serve as a noise margin.

Even allowing unequal face weights cannot rescue two bounded views.
A bounded intersection in the minimal span requires the origin inside
the convex hull of the normals relative to that span. Otherwise there
is a nonzero direction one can follow forever. An interior point admits
a convex representation with every weight positive, by mixing small
contributions from all vertices. Thus some strictly positive weighted
sum of the outcomes has zero variance. Separability would force every
site in every product component to be an eigenstate on that axis. The
same requirement on a perpendicular axis is impossible.

## Which connections survive?

A second observer draws an edge only for entangled two-site reduced
states. Singlet symmetry gives the pair density matrix
(I ⊗ I + c Σₐ σₐ ⊗ σₐ)/4, with c = Cᵢⱼ. Partial transpose has a negative
eigenvalue exactly when c < −1/3. The criterion is exact for two qubits
by [Peres](https://arxiv.org/abs/quant-ph/9604005) and the
[Horodeckis](https://arxiv.org/abs/quant-ph/9605038). The code compares
the integer inequality with explicit partial traces and transposes.
At mixing weight t the negativity is max(0, 2t|c| − 1 − c)/4.

| Modes | Draws | Connected pair graph | No entangled pair | At least one rotated Bell violation |
|---:|---:|---:|---:|---:|
| 4 | 128 | 75 | 0 | 81 |
| 6 | 128 | 52 | 0 | 43 |
| 8 | 128 | 2 | 0 | 1 |
| 10 | 128 | 0 | 74 | 0 |

Every draw had more than one off-diagonal distance. Every site
relabeling tested carried the maps and graphs along with it. Projecting
a single balanced string yields a complete bipartite graph in these
sizes. Its two groups come from the input string. Averaging uniformly
over the singlet subspace instead gives c = −1/(N−1) for every pair,
a regular simplex with no entangled pair. Global entanglement guarantees
neither a connected entanglement graph nor distinguished neighbors.
These counts describe the specified sample only.

**A stronger counterexample.** The six-qubit coherent superposition of
all zeros and all ones and its dephased mixture agree on all 15 complete
two-site density matrices. The X parity of the whole system is +1 in
expectation for the superposition and zero for the mixture. No geometry
computed solely from pairs can detect that difference.

## Can a classical device imitate the data?

Yes, if only the original common-axis maps are tested. Give the devices
three independent balanced outcome strings drawn from the corresponding
joint distributions. Each device reports its assigned bit for the chosen
axis. This reproduces all three common-axis distributions and even the
cross-axis two-site correlations, which vanish. Such tables are not
single-qubit states. The variance proof assumes trusted qubit measurements.

The [additional Bell check](singlet_bell.py) uses settings Z and X on
one side and (Z ± X)/√2 on the other. The absolute CHSH value is
2√2 |c| in the singlet and √2 |c| after dephasing. For local predetermined
±1 answers, one of the two sums B + D and B − D vanishes and the other
has magnitude two. Mixtures cannot exceed two under the usual Bell
assumptions. See the [CHSH derivation](https://quantum.cloud.ibm.com/docs/en/tutorials/chsh-inequality).
In 125 draws at least one pair exceeds two in the model. Failure of
this test is inconclusive about other settings or multipartite tests.

These Bell links cannot form a chain here. For any triple, minimum
total spin 1/2 gives cᵢⱼ + cᵢₖ + cⱼₖ ≥ −1. Also cⱼₖ ≤ 1/3 by pair
positivity. Two violations sharing i would imply cᵢⱼ + cᵢₖ < −√2,
contradicting the lower bound −4/3. The script checks every triple.
This is a restriction on this observable definition of an edge.

## Interpretation and replay

Run the four commands at the top with Python and NumPy. Integer records
contain the Gram numerators, denominator, graph and seed for every case.
Independent density-matrix and spectral checks use tolerance 2 × 10⁻¹¹.
These are exact model calculations with numerical cross-checks, not
finite-shot measurements. No claim of a new physical law follows.

The next test must predict a relation the observer did not use. Hold
the state fixed and vary the generator of motion. If two admissible
generators give different propagation from the same initial maps,
those maps cannot by themselves specify physical locality. The first
test leaves that question open.
