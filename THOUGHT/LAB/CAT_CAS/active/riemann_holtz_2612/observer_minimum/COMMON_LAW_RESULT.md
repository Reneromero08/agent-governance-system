# One law protects a qutrit. Returning to its protected space can still lose the message.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B common_law.py --verify && python3 -B common_law_check.py && python3 -B common_law_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, stopped

[Persistent goal](GOAL.md) · [Frozen contract](COMMON_LAW.md) · [Interactive comparison](common_law.html) · [Ledger](common_law.json) · [Generator and discovery](common_law.py) · [Exact check](common_law_check.py)

**Strict result.** Complete, independent, continuously active noise on
all parts rules out a stationary pure quantum record. The previous
definition of locality and the protection requirement cannot both hold.

**Conditional result.** A single 27-level open evolution does identify
three parts and a protected qutrit when all disturbances share a common
state-dependent rate. Given only that evolution, we recovered the space
of records and the three matrix factors describing the possible moves
after accounting for the common rate. Any two parts can recover the
entire quantum record. No one part carries any of it.

**The cost of that result.** The rate is global. Its symmetry is
equivalent to imposing two collective constraints that define a known
quantum code. No codewords, split or decoder are passed into discovery.
The structure implicit in the law is substantial. We did not derive why
a physical system would choose this law. No space, distance or observer
is inferred.

**The most important failure.** Replace a lost part by a maximally mixed
one. Left alone, the system returns to the protected space with probability
one. Its entanglement fidelity is only 5/21. In fact it loses all
entanglement with an external reference. The remaining pair could have
recovered perfectly immediately, given the location. [Compare the two
outcomes](common_law.html).

## 1 · What full independence forbids

For a normalized pure state ψ under a Lindblad generator, the initial
purity derivative is

    −2 Σ_j ||(L_j − ⟨L_j⟩) ψ||².

This follows by inserting ρ = |ψ⟩⟨ψ| into 2 tr(ρ G(ρ)). The Hamiltonian
drops out. Every jump must preserve the ray if purity is to stay one.
If their traceless span contains the full traceless matrix algebra on
each factor, even one such factor has no common invariant ray. A ray
invariant under all matrices would in particular be invariant under
both directions of every off-diagonal matrix unit, which is impossible.
This argument also excludes a moving pure subspace under that noise.
It does not cover mixed subsystem memories or active external recovery.
See [decoherence-free subspaces](https://arxiv.org/abs/quant-ph/9807004)
and [dissipative state preparation](https://arxiv.org/abs/0803.1463).

We used one register labeled by x in the field of 27 elements, represented
as polynomials in t modulo t³−t−1. Write T(x) = x+x³+x⁹ for the field
trace and ω = exp(2πi/3). X(a) adds a to x and Z(b) multiplies the
amplitude by ω raised to T(bx). Choose every distinct nonidentity move

    W = X(au) Z(bu),   T(u²) = 1,   a,b in {0,1,2}.

These are global permutations and phases of one register. There are
no site-indexed gates. This choice gives the system extra mathematical
structure, including a quadratic form. The three polynomial coefficients
used for storage are not the three discovered parts.

**Why three parts appear.** The trace form T(xy) on 1,t,t² has matrix

    0  0  2
    0  2  0
    2  0  2      (mod 3).

Exactly three lines have unit norm, represented by 011, 012 and 102
in coefficient order (constant, linear, quadratic). They are mutually
orthogonal. The map taking the three trace pairings is bijective.
In those coordinates each line supplies all eight nonidentity qutrit
displacements on a single factor. This is a special property of this
finite geometry. Discovery had no access to the field labels.

For constant jumps W/√24 the previous [covariance test](DISTURBANCE_RESULT.md)
found three commuting full factors and zero cross covariance. The only
stationary state is I/27. In the displacement basis the noise average
strictly contracts every nonscalar eigenoperator in continuous time.
There is no protected qutrit.

## 2 · What can be read from the same evolution?

Keep all 24 moves. Each now has the same right-hand amplitude

    F = I − (X(r) + X(r)† + Z(r) + Z(r)†)/4
    L_W = W F / √24
    G(ρ) = Σ_W L_W ρ L_W† − (F²ρ + ρF²)/2.

Use the line fixed pointwise by cubing, represented by r = 1. F is
positive. The total jump rate in state ρ is tr(F²ρ). This is a linear
master equation, with no measurement, feedback flag or postselection.
We conjugate by a global unitary and mix all the jumps independently
before forming G. Only G reaches discovery. In particular we do not pass
F, a code dimension, an orbit, a state or an initial factorization.

### Recovering missing information without assuming a code

1. Reshape G and project off the identity direction on both sides as
   [before](DISTURBANCE_RESULT.md). Factor its positive covariance into
   canonical traceless jumps J. Verify the full generator including
   drift. The raw jump span fails adjoint closure. **It does not meet
   round 1's independence criterion.**
2. Compute F from the positive square root of Σ J†J. Its kernel P
   has dimension three. Write Q for its orthogonal complement. We
   verified that every operator supported on P is stationary and the
   entire stationary operator space has dimension nine. Thus G selects
   the subspace, with no preferred logical basis.
3. Apply the inverse of F on Q only. The resulting partial jumps
   determine the active columns of putative full moves. A hidden
   ambiguity would defeat the claim. We solve explicitly for the
   missing columns in the class of full matrix factors.

In block order Q,P write a normalized move as [a b; c x], where a,c
are known. The 24 a blocks are independent. Expanding each a† in this
basis fixes its adjoint partner. Applying the same coefficients to c
and taking the adjoint fixes b. The upper-left block of every
commutator is now known, fixing the bracket coefficients h_ij^k.
The upper-right blocks require

    b_i x_j − b_j x_i = Σ_k h_ij^k b_k − a_i b_j + a_j b_i.

This system had full column rank 72 for each of the three right-hand
sides. Its unique solution was x = 0. We **derived** the vanishing
local traceless action inside P. We never supplied it as an erasure
condition. An exact reason for uniqueness is that the b blocks in a
displacement basis are injective maps into eight mutually orthogonal
error spaces, three moves per space. For each j choose i reaching a
different space. The homogeneous equation forces x_j to vanish.
The a blocks are also independent. Each move has zero compression
to P. In the Hilbert–Schmidt inner product of two different a blocks,
the full trace vanishes. Both subtracted traces involving P also
vanish, since the difference of two distinct one-part moves cannot
be a nonidentity collective stabilizer on all three parts. Each
remaining block has positive squared norm 27 − 3 − 3 = 21 before
rate normalization.

The completed moves close under adjoints and commutators. Their
traceless span splits into three simple ideals of dimension eight.
The three unital algebras commute and generate all 729 operator
dimensions. Cross covariance vanishes **after** the normalization.
Restoring F reproduces G. At D = 27 a complete factor description
with two factors of sizes 3 and 9 would need 88 directions. This is impossible
even when allowing for directions invisible on Q. Restrict just the
9-level subalgebra to Q.
A matrix B on that factor with (I ⊗ B)Q = 0 must vanish on the span
of all 9-level components of Q. That span has dimension at least
24/3 = 8. The kernel of restriction has dimension at most 9. The
80-dimensional traceless algebra alone would retain at least 71
directions, exceeding 24.

Uniqueness is relative to the canonical traceless jumps, a common
positive right factor normalized so the completed jumps satisfy
Σ A†A = I, and the complete local algebra test. Unitary mixing of the
jumps changes no recovered span. We do not infer unique microscopic
histories or a unique representation among arbitrary open-system models.

### What the symmetry put in

For r = 1, T(r²) = 0. X(r) and Z(r) commute. F vanishes precisely on
their common +1 eigenspace. In the recovered coordinates every component
of r is nonzero. By reversing local digit conventions, r becomes
(1,1,1). Then Z requires the digit sum to vanish modulo three and X
requires equal amplitudes along simultaneous cyclic shifts. Nine allowed
words divide into three orbits. Equal sums over these orbits reproduce
the [three-qutrit code](https://arxiv.org/abs/quant-ph/9901025) used in
[finite holographic reconstruction](https://arxiv.org/pdf/1607.03901).
The code is a consequence of the chosen rate symmetry. Expressed in
these coordinates the rate already rewards exactly those two collective
constraints. This is the limit on claiming independent emergence.

The other eight joint eigenvalue sectors have F eigenvalues 3/4 or
3/2. Every active sector has exactly three of its 24 moves into P.
The generator satisfies G*(P) = F²/8, verified as a full matrix identity.
Consequently the population outside P falls at least exponentially
with rate 9/128 in the model's time units. This proves attraction,
including initial states with coherences. It does not say what message
the final state carries.

## 3 · Which information survives?

We tested every nonzero direction up to sign, keeping the move set fixed.

| Rate rule | Cases | Stationary operator dimension | Outcome |
|---|---:|---:|---|
| Constant | 1 | 1 | Full local noise, no record |
| T(r²) = 0 | 4 | 9 | Three factors after normalization and exact pair recovery |
| T(r²) = 1 | 3 | 1 | No record |
| T(r²) = 2 | 6 | 1 | No record |
| Mean of the 13 amplitudes | 1 | 1 | No record |

Passing lines were 100, 101, 112 and 122. These are symmetry-related
tests, not independent discoveries. If T(r²) is nonzero the two
operators commute only up to a nontrivial phase and have no common
+1 ray. F is invertible, as is the positive average over all directions.
For invertible F, write Y = FρF and M for the average of conjugations
by W. Substituting in the original generator, stationarity requires

    M(Y) = (F Y F⁻¹ + F⁻¹ Y F)/2.

M contracts the Hilbert–Schmidt norm. The right side multiplies each
entry in the F eigenbasis by (f_i/f_j + f_j/f_i)/2 ≥ 1. Equality forces
Y to commute with F and hence M(Y)=Y. Only scalar Y survive. The
stationary density is proportional to F⁻².

### Known loss

For any gauge of the recovered factors and any orthonormal basis of
the dark space, arrange code amplitudes by record i, erased digit e
and surviving pair ab. For each lost part, the nine vectors on ab
indexed by (i,e), multiplied by √3, are orthonormal. Their adjoints
form a unitary decoder. It maps each surviving logical matrix unit
to that same matrix unit tensored with I/3. Each erased part alone
sees I/3, independently of the record. This was tested on all nine
matrix units and all three choices of loss for each passing presentation.

As a knockout we dephased the surviving pair in its recovered digit
basis. This preserves every digit probability but makes the channel
to that pair a measurement followed by classical preparation. The
decoded reference state has positive partial transpose, also checked
numerically. Such a channel cannot transmit entanglement. The decoder
is an analyst's recovery test, not a component of G.

### Unknown replacement and autonomous return

Replace any one part by I/3 and leave G running with no location flag.
The final logical channel for each of the three locations is exactly

    ρ → (1/7) ρ + (6/7) I/3.

For a maximally entangled reference the overlap with the original
joint state is **5/21 ≈ 23.81%**. This is entanglement fidelity, not
the probability that an arbitrary classical digit is correct. The
output has no entanglement with any reference. To see this, measure a
uniformly random orthonormal basis and prepare the measured vector.
The unitary average of two copies of its projector is (I+swap)/12
in dimension three, by symmetry and normalization on the symmetric
subspace. Thus the measure-and-prepare channel has contrast 1/4.
Mix it with complete replacement in weights 4/7 and 3/7 to get the
observed channel. See [entanglement-breaking channels](https://arxiv.org/abs/quant-ph/0302031).

**Two independent calculations.** If B embeds the nine logical operator
coordinates, the asymptotic output map is B†(G+BB†)⁻¹. It annihilates
G and acts as identity on B. All other eigenvalues have negative real
part. We applied this map to every matrix unit after replacement.

The [exact checker](common_law_check.py) instead enumerates the 729
triples of local displacement labels, each label a pair of digits.
Their sum determines the current joint sector. A zero sum means
absorption. Within that sector equal labels act trivially on the
record and other labels act as nontrivial logical displacements.
Each active move changes one label to one of the other eight choices.
The rate affects waiting times only. Counting all choices gives

| Active triple | Trivial return | Changed return | Two equal next | All distinct next |
|---|---:|---:|---:|---:|
| Two equal | 1 | 2 | 9 | 12 |
| All distinct | 0 | 3 | 6 | 15 |

The probabilities h,k of eventually returning trivially solve
24h = 1 + 9h + 12k and 24k = 6h + 15k. Thus h = 1/7 and k = 2/21.
A maximally mixed replacement averages nine displacements including
identity. The trivial probability is (1+8h)/9 = 5/21. All eight
nontrivial logical outcomes have equal weight by invertible linear
relabeling of the two digits, which preserves the walk and acts
transitively on the nonzero logical differences. This gives contrast
1/7. The [viewer](common_law.html) uses these counts for an event
slider. Only its limit is compared with the continuous-time result.

## Provenance and stop

The graph search for quantum error correction returned no current
match. We followed the earlier graph-linked [Q57 ambiguity](../../../../_refactor/handoffs/GRAPH-20261214074727.md)
and checked the [parent board result](../../../../_refactor/handoffs/KBQA-20261221235723.md)
directly. A successful summary can hide a later failure. Here the
decisive comparison is between return to a sector and recovery of
the full reference correlations.

Contract frozen at `4920c0783`. Two global basis rotations per law
and separate jump mixtures. All 30 presentations checked. Tolerance
1e-8. Dense 729 × 729 generator, approximately 20 seconds and 162 MiB
peak resident memory for the recorded run. The outside environment,
rate rule, exact generator access and known-pair decoder are resources.
Ledger SHA-256 `83495110800a1fa7ad6982e9f190d6669d179fa126d61b10bc555b7992044037`.

**Stopped at 3/3.** This finite model identifies an encoding subspace
and conditional local actions together. It preserves an undamaged
record indefinitely. It does not autonomously preserve that record
through unannounced replacement. OFF-FRAME for a complexity crossing.
