# Four records can look three-dimensional without entanglement

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B foundations.py --verify && python3 -B foundations_check.py && python3 -B foundations_view.py
Research-Gate: diagnostic synthesis, three rounds spent, stop

[Persistent contract](FOUNDATIONS.md) · [Interactive replay](foundations.html) · [Ledger](foundations.json) · [Independent checks](foundations_check.py) · [Lab history](GOAL.md)

**Verdict.** Consistency of finite measurement records and conservation
alone did not select a physical space in this model. They did not even
select which degrees of freedom belonged to which observer. When we
conditionally chose a split and generated equally agreeing records,
the apparent dimension was the number of observers minus one. Removing
entanglement preserved it exactly. Distance alone failed to predict
the response to an independent intervention.

All three authorized rounds are complete. The graph reconstruction
branch 010–014 is closed. No further round is scheduled. This result
concerns foundational quantum information, with no claim about the
catalytic kernel, the computational Walls or the dimension of the
universe.

## The boundary of the question

The input is a single unlabeled self-adjoint operator H, represented
in a randomly rotated basis. The allowed steps are reversible and
conserve H. There are no sites, links or local operator algebras
in the input. The observer model is deliberately minimal. A record
is a finite projective outcome. Separate candidate observers, when
available, must be mutually commuting full matrix factors generating
the whole operator algebra.

The initial state is proportional to I + H − min(H) I. It commutes
with H and contains no independently marked directions. For a record
projector P, assign probability tr(ρP). For commuting P and Q their
joint projector is PQ. Positivity, additivity and P²=P give valid
joint probabilities, compatible marginals and repeatability in a
freshly recorded outcome. This works for **every** H here. The
numerical checks used two crossing coarse-grainings of a random
four-outcome refinement per case. These are measurement contexts,
not chosen observer subsystems. They do not enter the factor search.

An observer with a physically persistent memory, a preparation history
or privileged interventions carries extra structure. We did not
derive such an agent. The negative result applies to the explicit
consistency conditions above. It leaves stronger versions of the
question open.

## Round 1 · can the system identify its observers?

Two independent rotations of nine global spaces and three spectral
families gave 54 presentations. The learner received only H and the
real or complex field. The generator deliberately used prime-power
dimensions so equal elementary factors were possible. The rotations
change the presentation. They are not 54 independent physical systems.

| Spectral family | Presentations | Result |
|---|---:|---|
| Equally spaced, nondegenerate | 18 | Commuting additive candidate in all 18 |
| Irregular, nondegenerate | 18 | No nontrivial additive split |
| Rank-one projector | 18 | No sum of strictly smaller-support terms in any nontrivial tensor split |

The last two conclusions differ in strength. Additive means a sum of
terms each acting on a single factor, without interactions. Strictly
smaller support means every term omits at least one factor. Neither
test denies that an abstract vector space of composite dimension can
be written as a tensor product.

### Construction and two obstructions

**Construction.** Diagonalize H. For a uniform ladder of D levels,
take the smallest prime divisor q and test if D = q^n. Assign each
ordered level its n base-q digits. This is an explicit modeling
convention. The energy is a weighted sum of those digits. On each
digit, the projector onto zero and a cyclic shift generate all matrix
units by left and right shifts. The units on different digits commute
and their products span the global matrix algebra. Conjugate back by
the recovered eigenvectors. All 456 cross-factor generator commutators
passed the 1e−8 tolerance. In the real case the shifts are orthogonal
operations, not a claim that every real matrix is an observable.

**Gap obstruction.** For a split into factors of dimensions a,b ≥ 2,
additive energies have form Aᵢ+Bⱼ. With simple spectrum, a gap of the
first component repeats at least b times and a gap of the second at
least a times. The largest gap multiplicity must therefore be at least
√D. Grouping factors gives the same necessary test for more factors.
All irregular controls failed it. The auditor checked the generator's
integer energies before scaling, independently of eigenvalue rounding.
This says nothing about an interacting few-body description of those
particular irregular spectra.

**Projector obstruction.** Suppose H = |v⟩⟨v|. In any proposed tensor
split choose independent generic local orthonormal bases. Two product
basis vectors x,y differing on every site both have nonzero overlap
with v for some such choice. Indeed each overlap is nonzero almost
surely, since its zero set is a proper polynomial constraint on
product vectors and either column has a uniform marginal. Thus
⟨x|H|y⟩ is nonzero. Every term acting as identity on any one factor
has zero such matrix element by orthogonality. No sum of those terms
can give H. This proof works over both fields, for every split and
every nonzero v. Adding a multiple of identity does not change it.
Yet the finite record consistency conditions still hold.

### Why the positive construction does not identify a physical split

A change of representation must carry any identified family of
observable algebras along with it. A symmetry that leaves the input
unchanged would therefore have to preserve that family, possibly
permuting observers. Reflect just one eigenvector by R = I − 2P,
where P is its rank-one projector. R preserves H and the initial
state. It changed the candidate factors in all 18 ladder runs.
We checked this by conjugating a shift from one factor and finding
a nonzero commutator with another factor's shift.

There is a stronger exact statement for these equal factors, n ≥ 3.

* R cannot permute two factors. A one-symbol projector in one factor
  and a corresponding rank-one local projector in another differ
  by rank 2(q−1)D/q², greater than two here. Conjugation by a single
  reflection changes any projector by rank at most two, by expanding
  RPR†−P as two terms each containing R−I.
* If it fixes every full factor algebra, it acts by a product of local
  orthogonal or unitary changes up to a scalar. To see this, the images
  of local matrix units again form matrix units. Choose their local
  basis and remove those basis changes. The remaining operator commutes
  with the entire global matrix algebra and is scalar.
* A product cannot have one negative eigenvalue and all others +1.
  In a product eigenbasis the four eigenvalues on any two-index
  rectangle obey equality of the two diagonal products. A rectangle
  containing the unique minus sign violates it. Complexifying a real
  orthogonal product gives the same argument.

Hence no unique **concrete** equal-factor family can be selected
covariantly from these inputs. Symmetry-related descriptions may be
treated as equivalent. This argument alone does not rule out a unique
abstract description after quotienting by symmetries.

Even after allowing that equivalence, the ladder admits a second
interpretation if interactions are allowed. Relabel each level by
replacing the least significant digit a with (a+b) mod q, where b
is the next digit. This is a permutation of precisely the same levels.
The mixed energy difference on a = 0,1 and b = 0,q−1 becomes −q in
unit spacing. Every additive operator has zero such difference in
any product basis. The second interpretation needs a two-factor
term. A preference for the simplest additive description would be
extra input. These examples do not establish generic nonuniqueness
within a fixed minimal locality class.

## Round 2 · can record distance predict a signal?

Round 1 did not isolate physical observers. We therefore use the
ladder's digit factors **conditionally** for a falsification test.
The following states and interventions are new controlled preparations.
They did not help the learner choose the factors.

For n candidate observers with q symbols each, let G be the normalized
sum of the q strings with every symbol identical. Compare

    ρ = |G⟩⟨G| / 2 + I/(2D)
    σ = dephase(ρ) in the candidate symbol basis.

The second is explicitly a mixture of product states. Every distinct
pair of constant strings differs in every slot. Tracing out even one
slot kills their cross term. All 300 comparisons of nonempty proper
reductions across the 18 presentations agreed. This includes every
single-observer measurement, even in another basis.

The entangled arm has fidelity 1/2 + 1/(2D) with G. Across the first
factor versus the rest, G has q equal Schmidt coefficients 1/√q.
A product state's squared overlap is at most 1/q by Cauchy–Schwarz,
and mixtures preserve this bound. The first arm strictly exceeds it.
The separable arm has fidelity 1/(2q) + 1/(2D). Thus the knockout
genuinely changes entanglement, even over the reals.

**Distance.** Define squared distance as the probability of different
symbols in a common readout. This metric choice and the common symbol
convention are supplied for the conditional test. Every off-diagonal
entry in both arms equals (q−1)/(2q). The common component agrees
exactly and the white-noise half disagrees with probability 1−1/q.

**Independent response.** On fresh trials prepare a chosen sender in
symbol 0 or 1, prepare a different receiver in the equal superposition
of 0 and 1 and preserve the remaining marginal. Use identity or flip
the sign of a single ordered energy eigenvector. Each step is a real
orthogonal or complex unitary transformation commuting with H. This is
a specified discrete operation, not free propagation under H, a
light cone or a claim that H selects the operation. Preparations can
cost energy and discard information. Only the intervening step is
closed and conserving.

Score trace distance between the two receiver outputs. For a flipped
string t it is zero if either selected symbol of t exceeds 1.
Otherwise it equals the probability of t's remaining substring,

    1/(2 q^(n−2)) + 1[all remaining symbols equal]/(2q).

Indeed, the sign flip interchanges the receiver's plus and minus
states only for one sender setting and the matching environment.
The identity control gives zero. The independent audit evaluated
these probabilities by integer string counts.

For example, on four qubits, flip the level 0001. A pair containing
the final digit gives contrast 3/8. A pair leaving that digit and
one zero in the environment gives 1/8. Both pair distances are 1/2.
Over the two basis presentations, **800 of 926 nonidentity pulse
settings** gave different responses at identical distances. The
distance alone cannot predict the response. The pulse can distinguish
levels and deliberately breaks the symmetry of the distance data.

The two arms agreed for all 15,736 ordered pair and pulse settings
per arm. This is expected. Replacing sender and receiver already
discards the global coherence, leaving the same input to the pulse.
These data cannot establish that entanglement is irrelevant to
communication. The stronger knockout finding concerns the distance
itself, measured before the replacement.

## Round 3 · where did three come from?

| System | Single-system state parameters | 3 observers | 4 observers | 5 observers |
|---|---:|---:|---:|---:|
| Rebit | 2 | 2 | 3 | 4 |
| Qubit | 3 | 2 | 3 | 4 |
| Qutrit | 8 | 2 | 3 | 4 |

The final three columns give the dimension of the record distances.
Every entry holds in both the entangled and separable arms and both
basis presentations. A real symmetric trace-one matrix has q(q+1)/2−1
parameters, a complex Hermitian one q²−1. We compare full reduced
states directly. We never assume local measurements tomographically
determine the global real state.

Write s = (q−1)/(2q), J for the all-ones matrix and C = I−J/n.
The squared-distance matrix is s(J−I). Its centered Gram matrix
is −C s(J−I) C / 2 = s C / 2, with rank n−1. The auditor also used
the last point as origin and found n−1 independent difference vectors.
Four equally separated records give a regular tetrahedron. Three
tracks the number of records in this construction. It does not even
track the qubit's three single-system parameters. Neither count
establishes a spatial dimension.

## Scope, costs and prior work

The factor search trusts a global matrix description. This is much
stronger access than finite laboratory samples. The largest matrix
is 243 by 243. A dense complex double matrix of that size occupies
944,784 bytes. The inference uses an eigendecomposition, up to 29,403
positive gaps and exact algebraic checks backed by floating-point
comparisons at 1e−8. This is a bounded search and obstruction proof,
not a complete test for arbitrary interacting Hamiltonians. Exact
integer and rational controls check the irregular gaps, the change
of algebra, the state witnesses and the response formula. The
[ledger](foundations.json) includes the response of every ordered
pair in lexicographic order, followed across energy levels in sorted
order with identity last. The two arms agree within tolerance, so
one copy of the response table is stored per presentation.

There were 15,736 settings per arm, two sender preparations and two
arms, or 62,944 preparation and evolution combinations before any
repetitions. These are computed probabilities. They are not measured
shots or an experimental cost estimate. No finite tomography budget,
physical implementation cost for the global sign flips or energy
cost of resets was measured. Host replay took 0.92 s and 61,420 KiB
peak resident memory. The independent audit took 0.12 s and 47,160 KiB.

The relevant spectral reference is Cotler, Penington and Ranard,
[Locality from the Spectrum](https://arxiv.org/abs/1702.06142).
Their generic identification question within a locality class differs
from selecting concrete algebras invariant under all input symmetries.
For the role of a chosen split see Zanardi,
[Virtual Quantum Subsystems](https://arxiv.org/abs/quant-ph/0103030).
Cao, Carroll and Michalakis explicitly start with a factorization in
[Space from Hilbert Space](https://arxiv.org/abs/1606.08444). On real
quantum theory and local tomography see Hardy and Wootters,
[Limited Holism and Real-Vector-Space Quantum Theory](https://arxiv.org/abs/1005.4870).
The calculations and counterexamples above are derived here. No
external result about typical Hamiltonians is needed for the verdict.

## Stop decision

The question separates into identifying who can make a record,
identifying which distances the records support and testing whether
those distances constrain dynamics. None followed from the preceding
step under the tested assumptions. The most consequential limitation
is already present at the first step. Agreement restricts joint
probabilities without picking which parts of a global operator are
separate observers. We have not excluded other operational definitions
of observers or other physical principles.

**Three rounds spent. Stop and retain the negative result.** No active
successor experiment and no return to supplied networks.
