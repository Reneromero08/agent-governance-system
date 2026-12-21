# When the dynamics tell us what can fail independently

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B disturbance.py --verify && python3 -B disturbance_check.py && python3 -B disturbance_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, stopped

[Persistent goal](GOAL.md) · [Frozen contract](DISTURBANCE.md) · [Interactive comparison](disturbance.html) · [Ledger](disturbance.json) · [Calculation](disturbance.py) · [Independent check](disturbance_check.py)

**Conditional yes for parts.** A law on one 30-level clock selected
three independently disturbed parts of sizes 2, 3 and 5. It supplied
no list of parts. Its rule favored short periods. The arithmetic of
those periods did the work. There is no distance, adjacency or choice
of observer in this answer.

**The triangle has two different meanings.** In the original [repair
triangle](SURVIVAL_RESULT.md) any corner already tells you the digit.
In a holographic code a single corner reveals nothing, but any two can
recover the entire quantum state. We recovered that second pattern in
a separate three-qutrit control. The unequal parts found in the clock
cannot even carry this particular qutrit with the same guarantee. A
bound below shows why. The two positive results do not compose.

## What counts as independent

Discovery receives a matrix G giving the infinitesimal evolution of
density matrices in a globally scrambled frame. There is no state,
instrument, alphabet, jump label, network or factorization to inspect.
We grant the analyst the whole law, including its time resolution.
A finite-dimensional Markovian open system is an assumption. The
allowed fluctuations come from that law. No internal agent choosing
operations or microscopic origin of the environment has been derived.

We use a stringent definition. All traceless matrix directions on each
part must be available at first order. Different parts must commute,
exhaust the system together and admit a sum of independent local noise
generators. Each part can experience general noise. A failure leaves
open weaker notions such as independent noise along a single axis.
The [observable-induced subsystem framework](https://arxiv.org/abs/quant-ph/0308043)
provides context. Our diagnostic starts with the noise of the evolution.

Write G as a sum of terms LρL† minus their trace-preserving corrections,
plus a Hamiltonian commutator. Reshape G by grouping the output and input
row indices together and the two column indices together. In this matrix
J, each LρL† contributes the outer product of the flattened L with itself.
Left or right multiplication contributes a flattened identity on at least
one side. Consequently

    P = I − |I⟩⟨I| / D
    C = P J P = Σ |P L⟩⟨P L|.

This positive covariance is fixed by G even under unitary mixing of the
jump list. A global change of basis conjugates all recovered operators
together. The range of C tells us which first-order directions occur.
Its matrix elements tell us whether groups of directions fluctuate
independently in the stated generator sense. There is no claim about
unique individual events in the world.

We check closure under adjoints and commutators, then separate the
centerless span into commuting ideals. On that span each map ad(x)
takes y to [x,y]. A weighted sum of adjoint squares preserves every
simple ideal. Starting from its eigenvectors and closing under brackets
produces candidate blocks. We check the final blocks directly, including
their full products, mutual commutation and dimensions. Random numerical
choices are only aids to finding a decomposition.

For clarity, a centerless block of dimension n²−1 that closes with the
identity under products and adjoints is a full matrix factor if its
unital center consists only of scalars. Here any extra central traceless
element would commute with the whole span, which the center test excludes.
The multiplication map from the tensor product of the commuting full
matrix algebras is a unital homomorphism. Its kernel is zero because a
full matrix algebra is simple. When the sizes multiply to D this map is
onto by dimension. This certifies a complete split. Each traceless block
is then a simple Lie ideal, so any other complete decomposition of this
kind must use the same minimal ideals up to permutation. Local bases
remain arbitrary. We also check that C has no cross terms and that the
reconstructed independent dissipators sum to G in the positive cases.

## 1 · An autonomous repair step does not suffice

The closed Hamiltonian controls gave zero projected noise. At unit
Poisson rate the prior repair law Φ gives G = Φ − identity. Its D
independent jumps take basis vectors in one basin to the healthy vector
of the next. Every jump is traceless. The reverse of a jump from a
damaged vector would have to output that damaged vector. All available
outputs are healthy. Hence the span fails adjoint closure. This rules
out full independent local noise in **every** change of basis.

Both orientations agreed for real binary D = 8, complex binary D = 8 and
16, and complex ternary D = 27. Ranks were respectively 8, 8, 16 and 27.
Adding the clock commutator left the projected covariance unchanged.
For real data we use the complex extension of the real matrices. The
real control checks basis dependence, without a distinct theory of real
composite systems. A closed control with no noise simply leaves this
diagnostic silent.

## 2 · One unsplit clock

Pick a D-level cyclic shift X and phase Z on one register. Allow every
nonidentity displacement X^a Z^b whose repeated action returns up to a
global phase in at most T steps. Each has equal weight, using operators
normalized to unit Hilbert–Schmidt norm. There are no site indices.
The choice of clock and cutoff is physical structure put into the model.

| D | T | First-order rank | Traceless center | What the law selects | Directions through two jumps |
|---:|---:|---:|---:|---|---:|
| 6 | 2 | 3 | 0 | One noisy 2-level factor, multiplicity 3 | 3 |
| 6 | 3 | 11 | 0 | 2 × 3 independent | 35 |
| 6 | 6 | 35 | 0 | One global block | 35 |
| 8 | 5 | 15 | 3 | Nontrivial center | 15 |
| 27 | 5 | 8 | 8 | All commute | 8 |
| 30 | 5 | 35 | 0 | 2 × 3 × 5 independent | 323 |

**Why it works.** The period is D/gcd(D,a,b). On the 30-level clock
the only admitted nontrivial periods are 2, 3 and 5. For each p these
directions have both exponents divisible by D/p. With the identity
there are p² such directions. They multiply within the group up to
phase. A generating shift and phase have commutation phase of order p,
so only scalars commute with the entire group inside its span.
Directions for different primes commute because the products of their
step sizes are divisible by D. The operator dimensions multiply to
4 × 9 × 25 = 900. Equal rates make the covariance block diagonal.
The same argument applies to any square-free clock whose cutoff includes
all its prime divisors and no product of two distinct ones. Those are
restrictive conditions. For D = 8 the orders 2 and 4 coexist and the
order-two operators are central. In D = 27 all admitted exponents are
multiples of 9, so their commutation phases vanish.

**Two ways to lose the inference.** At D = 6 and T = 3 we coupled one
normalized Hermitian phase direction from each block with covariance
1/2. We compared this to increasing one independent rate by 1/2 and
reducing the other by 1/2. The span and covariance eigenvalues agree
exactly. Only the coupled case has nonzero cross-block Frobenius norm,
1/√2. No change of local axes can remove it. Knowing which directions
occur and even the spectrum of their rates is insufficient.

Moreover, two jumps already reach all 35 nonidentity directions in
that example. We verified the rank on a sum of zero-, one- and two-jump
channels. Observing only reachability after a finite interval hides
first-order structure. This does not exclude recovering a generator
from a fully timed channel. At the other extreme an extra positive
rate on every missing direction would fill the span immediately.
This is a test of exact laws, with no statistical robustness claim.

## 3 · Which triangle is holographic?

We deliberately planted the sum of three equal one-site noise laws,
scrambled the global basis and mixed all jump operators. From G alone
we recovered three full factors in the real binary, complex binary
and complex ternary controls, in both orientations. We built local
matrix units in an arbitrary gauge and reproduced the entire generator.
The recovered ranks were 9, 9 and 24. This checks discovery on a known
answer. The clock did not produce these equal parts.

All local unitary rotations preserve this equal-rate disturbance law.
A uniquely selected code projector would have to commute with every
one of them. Together they generate the whole matrix algebra, whose
commutant contains only scalars. Thus the law cannot pick a unique
proper code subspace. An encoding is a new choice, even when the parts
are fixed. The following search is performed in local coordinates
after the factor check. It asks what is possible.

We took every ordered pair of Latin squares f,g of order q and encoded
record i by the equal-amplitude sum of (j,f(i,j),g(i,j)) over j.
The coherence test requires all six pairs of columns of (i,A,B,C) to
contain each ordered pair of digits exactly once. The only pair left
to check after the Latin constraints is (B,C). If it repeats, two
different records yield the same B,C word for different A values.
Tracing out A leaves diagonal pair states with overlapping support.

| Local levels | Latin squares | Ordered pairs | Passed |
|---:|---:|---:|---:|
| 2 | 2 | 4 | 0 |
| 3 | 12 | 144 | 72 |

These are labeled counts, with no claim of 72 inequivalent codes or
an exhaustive search of arbitrary quantum encodings. The first passing
example reproduces the [Cleve–Gottesman–Lo code](https://arxiv.org/abs/quant-ph/9901025)
used in [Harlow's finite holographic model, section 2](https://arxiv.org/pdf/1607.03901).
Each row carries a common normalization 1/√3.

    0  →  000 + 111 + 222
    1  →  012 + 120 + 201
    2  →  021 + 102 + 210

For any known missing corner, the remaining pair can be reversibly
reindexed as (i, missing digit). The missing digit is uniformly shared
with the erased system, independently of i. This leaves the quantum
record intact. We checked all nine logical matrix units for all three
losses in each of 72 tables, including off-diagonal coherences. Each
single share is maximally mixed. Erasing phase throughout leaves a
separable mixture with exactly the same digit probabilities.

| Access | Coherent repetition | Shared qutrit | Shared after dephasing |
|---|---|---|---|
| None | Nothing | Nothing | Nothing |
| Any single | Digit | Nothing | Nothing |
| Any pair | Digit | Full quantum record | Digit |
| All three | Full quantum record | Full quantum record | Digit |

Here coherent repetition means the isometry i → iii before any repair.
The old open repair step also erases phase. For an entangled reference,
the table entries have mutual information 0, 1 or 2 in base-q units.
All eight subsets were checked. A full quantum record requires the
explicit decoder, beyond the score. [Try changing the accessible corners](disturbance.html).

**Concrete failure with unknown damage.** Add one modulo three to B
of encoded 0 or to C of encoded 1. Both yield the very same normalized
sum 010 + 121 + 202. No recovery acting on that state alone can tell
which record was sent. Every successful table has a corresponding pair
of single-corner permutation faults. The old triangle's protection
against an unknown replacement is a different guarantee.

**Why the two positive findings do not join up.** Let a logical system
of size k be maximally entangled with a reference R, and encode it
isometrically into A,B,C. Exact recovery from every pair leaves R
uncorrelated with each lost share. For example, after decoding AB,
R and the restored logical system form a pure pair independent of C.
By purity and subadditivity, writing S for entropy,

    log k + S(B) = S(AC) ≤ S(A) + S(C)
    log k + S(C) = S(AB) ≤ S(A) + S(B).

Adding gives log k ≤ S(A) ≤ log dim A. Cycling the labels gives the
same bound for every corner. Thus the discovered 2 × 3 × 5 split
can carry at most a two-level quantum record under this guarantee.
This is an upper bound, not an existence result for a qubit. A qutrit
is impossible there. At three equal q-level shares carrying a q-level
record the inequalities saturate. Every single share must be maximally
mixed and every pair maximally mixed on the reference test. In this
sense the survival requirement can force an information pattern even
when the dynamics leave the encoding undetermined.

## Lab connections and verification

The knowledge graph led to [Compass carrying the cut](../../birth_of_a_compass/self_expanding_compass/carrying_the_cut/REPORT.md)
and the [shift warning](../../../../_refactor/handoffs/GRAPH-20261214080452.md).
[Q57](../../../../FORMULA/active/v2_3/q57_mera_holography/VERDICT.md)
starts with wiring. The [vertex 55 counterexample](../../../../_refactor/handoffs/GRAPH-20261214074727.md)
shows why a cut score alone can lose a later distinction. Here the
checks retain the full covariance and every logical matrix unit.
[Experiment 42.28](../../../6_frontier_phases/42_computational_event_horizon/04_cosmos/28_holographic_entropy_screen/REPORT_EXP_42_28_INTRINSIC.md)
tracks a latency cloud and an invariant under load. That does not test
coherent recovery. We follow the [Lab's distinction between computational
and gravitational holography](../../../2_substrate_expansion/07_quantum_simulator/REPORT_HOLOGRAPHY_CLAIM_RECONCILIATION.md).
No result here establishes an AdS/CFT dual, a spacetime dimension or
an assignment of semiotic functions to corners.

Protocol commit `158e83f72`. Seeds 74131 and 74132, tolerance 1e-8.
The main computation used about 6 seconds and 203 MiB peak resident
memory on this host. Dense covariance storage scales as D⁴ and dense
diagonalization as D⁶. No claim of efficient experimental tomography.
The second script uses exact clock labels, commutation arithmetic and
enumeration of functions on digit pairs without importing the first.
Ledger SHA-256 `d1a3d8166440467fda9f44b33f0b78c64789d4256633b96de6ebab9f4d0394a3`.

**Stopped at 3/3.** The missing link is a dynamical reason for a
particular protected encoding to persist on the very factors selected
by its own disturbances. The planted code is an existence control.
OFF-FRAME for a complexity crossing.
