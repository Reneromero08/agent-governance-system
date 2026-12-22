# The fault can leave a private record. Cooling can erase that record and preserve the qubit.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B damage.py --verify && python3 -B damage_check.py && python3 -B damage_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, stopped

[Persistent goal](GOAL.md) · [Contract](DAMAGE.md) · [Interactive comparison](damage.html) · [Ledger](damage.json) · [Dynamics](damage.py) · [Exact check](damage_check.py)

**Yes for a specified kind of noise.** Four of eight finite laws kept
an internal record of a single fault while revealing nothing about the
quantum message. One fixed cooling rule restored a qubit entangled with
a reference. It received no address, measurement, instruction to correct
a particular error or lookup table. The fault itself put the state into
a distinguishable sector. Energy loss transferred the sector information
to the environment.

**The limits matter.** We changed the system from the [27-level
triangle](COMMON_LAW_RESULT.md) to a 32-level register. We chose its
couplings, energy rule and bath spectrum. The successful laws realize
the known five-qubit error correction mechanism. Cooling implements
recovery implicitly. The reduced cooling law alone cannot identify
five unique physical parts. The microscopic couplings supply the extra
structure. This is an existence result for an engineered family. There
is no derivation of a conscious observer, space or a preferred basis.

| Condition | Clean population at long times | Logical entanglement fidelity |
|---|---:|---:|
| One unknown maximally mixed replacement, cooling only | 100% | 100% |
| Same replacement, moves between damaged states allowed | 100% | 8/17 ≈ 47.06% |
| Repeated internal excitation and cooling only | 50% | 100% |
| Repeated excitation, cooling and moves between damaged states | 50% | 1/4 |
| Two distinct parts hit by nonidentity Pauli faults before cooling | 100% | 0 |

The final row concerns that specific two-fault class. Zero overlap with
the starting entangled state can mean a wrong logical rotation. It does
not imply a completely random qubit. The ongoing tests start clean.
Fidelity tracks the message in all sectors, including while displaced.
The physical state is fully restored only after return with the correct
message. A maximally mixed replacement is a random Pauli operation,
including the identity with probability 1/4 for a two-level part.

## 1 · Where a private record can exist

Let V embed a message in a candidate protected space. For fault operators
E_i, the overlap operators V† E_i† E_j V must be scalar multiples of the
identity for exact correction of the entire error family. Otherwise the
fault process can distinguish logical alternatives. This is the
[Knill–Laflamme criterion](https://arxiv.org/abs/quant-ph/9604034).
In the special orthogonal case the overlaps are δ_ij I. Then the map

    |i⟩ ⊗ |ψ⟩  →  E_i V|ψ⟩

is an isometry. The first coordinate records damage. Even its coherent
superpositions can be separated from the message. This statement can
be tested after the dynamics are given. We did not use it to tell the
system which action to take.

### The old triangle has a ceiling

For the three-qutrit code an unknown replacement averages nine local
displacements on a uniformly chosen one of three parts. With probability
1/9 it acts as identity. For each of the eight other displacements,
all three locations enter the same two-check sector. The three resulting
logical alternatives differ by three orthogonal qutrit displacements.
This follows by quotienting displacement triples by common shifts on all
three parts. Differences of two locations have zero total shift but are
not common shifts. The [earlier explicit collision](DISTURBANCE_RESULT.md)
is one example. Later evolution with only that state cannot distinguish
the histories.

Even an optimal external recovery has conditional entanglement fidelity
at most 1/3 in such a sector. For recovery operators B_j and the three
orthogonal logical unitaries U_i, the average is
Σ_ij |tr(B_j U_i)|² / (3 × 3²). Completing the U_i to an orthogonal
operator basis bounds the numerator by 3 Σ_j tr(B_j†B_j) = 9.
Undoing any one of the three achieves equality. The total ceiling is
**1/9 + (8/9)/3 = 11/27**, compared with 5/21 from the preceding
autonomous law. This assumes no retained side information about the
event and the stated uniform distribution. The new model spends more
state space per logical level.

### A different microscopic law

Use a single register over the field of 32 elements with t⁵=t²+1.
The field trace T(x) sums x and its next four squarings. There are
exactly five nonzero elements u whose squaring orbits are orthonormal
under T(xy). They are the same orbit, represented by 3, 5, 12, 17 and
26 in polynomial bit order. For these elements take the translations
X(u), signs Z(u)|x⟩ = (−1)^T(ux)|x⟩ and i X(u) Z(u).
The fifteen couplings are given equal strengths.

The [previous algebra test](DISTURBANCE_RESULT.md) received only the
covariance of the bare couplings after a global basis rotation and
independent channel mixing. It recovered five commuting full two-level
matrix factors. The simulation used the recovered algebras to generate
test faults in arbitrary local bases. The cooling rule never received
those bases. The exact check derived the factors independently. Pairing
x with the five elements gives five coordinates, and each translation
changes only its own coordinate by orthonormality. Thus the choice of
bare couplings already favors a product structure. No initial tensor
labels were needed. Hiding a physical split and deriving it without
physical assumptions are different claims.

There are 1 + 5 × 3 = 16 error alternatives including no change.
Mutually orthogonal records for a qubit require 16 × 2 = 32 dimensions.
The successful models saturate this count. It is not a general lower
bound for degenerate codes. The record occupies four binary degrees of
freedom in the encoded description. It is not a free extra register.

## 2 · The unchanged recovery law

With R(x)=x² take L = aI + b(R+R⁻¹) + c(R²+R⁻²) in the binary field.
For each nonzero v satisfying T(v)=0, use the signed displacement

    S(v) = i^(a weight(v)) (−1)^[b T(v Rv) + c T(v R²v)] X(v) Z(Lv).

Weight counts nonzero pairings with the five unit directions. The
Hamiltonian H is minus their sum divided by 16. The exact checker
verified S(v)S(w)=S(v+w) for every pair, including the identity.
Consequently the group average is a projector P with trace two and
H = I/16 − P. All the damaged levels outside P have the same energy.
This degeneracy makes energy alone insufficient to label the error.

For each microscopic coupling W, the bath retains only matrix elements
going down in energy. The code implements this by spectral comparison,
without matching a fault or building a syndrome table. For this spectrum
the jump is J = P W (I−P). The generator adds the Hamiltonian commutator
and the dissipators JρJ† − {J†J,ρ}/2. Only the bath spectrum distinguishes
upward, downward and zero-frequency moves.

| Binary choices abc | Occupied dimensions after zero or one fault | Dimensions immune to cooling | Record private | Unknown replacement fidelity |
|---|---:|---:|---|---:|
| 001, 010, 101, 110 | 32 | 2 | Yes | 1 |
| 000, 011, 100, 111 | 12 | 22 | No | 1/2 |

These symmetry-related laws are a census, not eight independent trials.
In squaring order the two off-diagonal terms couple cyclic displacements
of one or two positions. Exactly one must be present here. If both are
present their sum acts as the identity on the even-parity subspace.
The losing cases then reduce to repetition up to local axes. Some faults
act on the logical state already inside the ground space. Cooling has
no energy signal to distinguish them.

For the winners, the 16 maps V, E_1 V, …, E_15 V form orthogonal
two-column frames spanning the whole register. The exact binary check
finds a distinct four-check pattern for every nontrivial displacement.
This is a realization of [perfect five-qubit correction](https://arxiv.org/abs/quant-ph/9602019).
The spectral design imposes a stabilizer structure even though it does
not pass codewords to the experiment.

### Where the record goes

In the microscopic Pauli basis each lowering jump acts as
|clean⟩⟨i| ⊗ I on record and message. This is a **derived** action.
Applying any unitary mixture of those jumps gives the same open law.
For every pair i,j of alternatives and each logical matrix unit X,
the long-time channel maps

    E_i V X V† E_j†  →  δ_ij V X V†.

We verified all 16² × 4 = 1,024 identities per successful law per
orientation. These include off-diagonal errors and off-diagonal messages.
They cover arbitrary one-part quantum channels and coherent errors in
that linear span. The final physical message needs no external decoding.
At a finite time t the residual excited population is its starting
value times exp(−t). Exact complete return is asymptotic. Complete
rounds can repeat by composition.

For an additional check, restricting each return Kraus operator to each
fault frame gave a scalar times the same logical identity. The scalar
matrix was unitary. A dilation therefore exports the record to the bath
independently of the logical state. One ideal complete reset requires
16 distinguishable outgoing states including the no-jump alternative.
Ongoing operation needs a continuing sink. The model does not pay
an explicit thermodynamic energy bill or derive the bath.

### Does it know which part?

A definite nonidentity Pauli fault has an orthogonal record, including
its part, relative to the bare couplings. For a coherent error the
record can itself be quantum. For the identity branch of replacement
there is no physical evidence of a changed part. No universal classical
address of an attempted operation can be inferred from an unchanged
state.

The reduced cooling law has a further ambiguity. Any unitary rotation
of the 15 excited record labels preserving the message leaves the
Hamiltonian and the sum of dissipators invariant. We verified a rotation
that changed the bare coupling covariance while preserving the reduced
heating and cooling law. Thus one can infer a message and a record
space from that law without a unique grouping into five named parts.
Correcting an error does not require naming its location.

## 3 · Damage generated internally

We also included excitation jumps J†/√15 alongside the cooling jumps.
From clean, the total excitation rate is one. From active, the total
cooling rate is one. With no moves within the active level, another
excitation cannot occur until return. The fault event and its record
are generated by the same time-independent evolution. No notification,
branch selection or reset pulse enters this calculation.

In the inferred coordinates the generator acts only on the record.
For a clean start the clean probability is (1+exp(−2t))/2. Every
excited record approaches probability 1/30. The stationary states
are that record distribution tensored with an arbitrary logical state.
The jumps connect every excited label to the clean one and damp every
off-diagonal record block, leaving exactly four logical operator
directions. Logical coherence is preserved at all times. The clean
physical state is occupied only half the time at equilibrium.

### Knockout: allow motion at constant energy

Add all zero-frequency components of the same couplings at unit rate.
For any incoming Pauli fault there are 14 lateral moves. Two preserve
the logical state and four apply each of the three nontrivial logical
Paulis. A traceless logical component therefore changes at rate
2+4−4−4−14 = −16 within the damaged sector. The exact checker counted
these alternatives for every fault. The matrix calculation verified
the equations on all four logical matrix units without trajectory
sampling.

Let A and B be the clean and excited contributions to a traceless logical
component, in units of its original value. Let h be zero for isolated
damage and one for ongoing excitation. Let z be zero or one for lateral
motion off or on. Then

    A' = B − h A
    B' = h A − (1 + 16 z) B.

For an isolated nonidentity hit with z=1 the surviving contrast is
1/17, giving entanglement fidelity (1+3/17)/4 = 5/17. Including the
identity quarter of maximally mixed replacement gives 8/17. In both
cases every path eventually returns to the ground space. For continuous
excitation with z=1 both eigenvalues are negative and all logical
contrast dies. The populations follow the same equations with z=0
regardless of the lateral rate. An energy-only observation misses
this failure.

We also exhausted the 10 × 9 = 90 two-part Pauli products before
cooling in each winning law. Every one was mistaken for a single
fault and returned with a nontrivial logical operation. An arbitrary
second fault is outside the protection guarantee. Universal suppression
of zero-frequency transitions and the single active excitation rule
are strong physical assumptions.

## Evidence and stop

The AGS graph led to [Compass Study 274](../../birth_of_a_compass/automorphic_instruments/one_digit/PLAN274.md)
and [the fault-location warning](../../../../_refactor/handoffs/PRIMONSWARM-20261221233320.md).
The warning separates detecting a component from identifying the faulty
address. That distinction applies here. The [parent board result](../../../../_refactor/handoffs/KBQA-20261222001210.md)
separates returning to the protected space from recovering the message.
For context see [autonomous quantum error correction](https://arxiv.org/abs/1702.08673).

Protocol frozen at `ead557777`. Two independent global rotations and
bath mixtures for each parameter choice. Tolerance 1e-8. The independent
script uses exact binary phases and coset counts, with no imports from
the simulator. Recorded run about 2.8 seconds, 224 MiB peak resident
memory. The interactive display solves the verified two-component
equations. Ledger SHA-256
`832fea295b5b23e4ae37ef7ef416af6b7b5a1f7a592fb564d04feebb4b1d546f`.

**Stopped at 3/3.** The damage record is transient, physically available
and sufficient for recovery under these assumptions. No additional
observer is needed. We have not derived the couplings or spectral
selection from survival alone. OFF-FRAME for a complexity crossing.
