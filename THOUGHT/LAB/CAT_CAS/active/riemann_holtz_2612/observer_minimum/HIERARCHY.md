# How far do relationships between relationships go?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B hierarchy.py --verify && python3 -B hierarchy_check.py && python3 -B hierarchy_view.py
Research-Gate: diagnostic hierarchy theorem and matched state falsification

[Interactive replay](hierarchy.html) · [Frozen plan](HIERARCHY_PLAN.md) · [Ledger](hierarchy.json) · [Previous test](ORIENTATION.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**There is a recursive rule with no universal last level.** With m extra
positive couplings and enough modes, the signed signal can require a
joint measurement of order m + 2. Even a single sender and receiver
can carry at least m + 1 independently variable real quantities in their
response curve. Both results hold for arbitrarily large m in this model.

**Each finite system closes.** At fixed even N, measurements through
order ⌊3N/4⌋ suffice for every singlet expectation. For this particular
signal take the smaller of that bound and m + 2. These are sufficient
ceilings. Equality with m + 2 is proved here for N ≥ 2(m + 2).
The minimum in the intermediate regime remains open.

## What recursion means here

Give a group of modes a vector by acting on the state with a product of
local Pauli operators. For two disjoint groups the cosine between their
unit vectors A|ψ⟩ and B|ψ⟩ is ⟨AB⟩. Their product can itself be grouped
with other products. In the 16-mode example the decisive comparison
can be made between two groups of four,

    (X₁ X₂ X₃ X₄)   and   (X₅ X₆ Z_sender Z_receiver).

Every expectation on up to seven modes agrees between two preparations.
The cosine above differs by 2√(4/63) ≈ 0.504. **Keep the joint outcomes
until after multiplying them.** Multiplying separate averages destroys
this information. Knowing all the smaller angles, even exactly, cannot
supply the missing angle by any function of those numbers. The binary
tree is one way of grouping the measurements. Its depth is optional.

At time 2π the same receiver has signed response 0.159410 versus
0.007052. With equally likely messages and the optimal sign for the
Z reading, that means **57.97% versus 50.35%** correct. Turning off the
sixth perturbation makes the entire signal identical for these two states.
This example needs an eight-mode correlation even though each term of
the Hamiltonian involves at most two spins.

## Frozen test

Use N = 2(m+2), with the first m modes marked by λ_a = 1/a, then an
unmarked sender i and receiver j. Each of those m + 2 sites has one
spectator partner for preparation. Evolve all N modes. The Hamiltonian
has no knowledge of the pairing. Sample nine times kπ/4 through 2π.

| Extra couplings | N | First necessary order | Largest sampled signed gap | Largest sampled gap in magnitudes |
|---:|---:|---:|---:|---:|
| 0 | 4 | 2 | 1.15470 | 0.66667 |
| 1 | 6 | 3 | 1.08866 | 0.22222 |
| 2 | 8 | 4 | 0.88446 | 0.40110 |
| 3 | 10 | 5 | 0.63752 | 0.16811 |
| 4 | 12 | 6 | 0.43791 | 0.24765 |
| 5 | 14 | 7 | 0.29541 | 0.09219 |
| 6 | 16 | 8 | 0.15236 | 0.15236 |

Each column maximizes separately over the grid. Signed signals range
from −1 to 1. The largest signed gap can therefore exceed one. The
success probability gap is half the gap in magnitudes. No routing
contest was scored. These preparations demonstrate possibility, with
no estimate of prevalence.

[Direct simulation](hierarchy.py) used sparse spin exchanges in the
balanced basis, evolving each message independently. The reduced
predictor saw only the active marginal. All 189 signed samples across
the two witnesses and one fresh complex singlet per size agreed within
1e-9. All 54 last-coupling removal comparisons passed. We checked 502
individual reduced matrices through order r − 1 over the four smaller
systems. For every size we checked the pair exchange symmetries that
guarantee the same identity for all such matrices. Derivatives through
the first separation passed at absolute tolerance 1e-7. No fit or
selection of seeds. The [replay](hierarchy.html) uses recorded samples.

## Why the hierarchy continues

### A rule for generating the signal

Take spin operators S = σ/2, J = Σ S and a normalized spin-zero input s.
As in [002](PROPAGATION.md), write b = ±1 with (I + i b Z_i)/√2, evolve
and read Z_j. The signed half difference of the two expectations is

    H = J²/2 + Σ_a λ_a S_a · J
    D(t) = −Im ⟨s| Z_j exp(−itH) Z_i |s⟩.

H is rotation invariant and kills s. The three vectors
F_α(p) = H^p σ_i^α |s⟩ transform together as spin one. Acting with
J_β gives i Σ_γ ε_{βαγ} F_γ(p) by commuting J through H to the sender.
Acting twice and summing gives J² F = 2F. Therefore

    F(p+1) = B F(p)
    B = I + Σ_a g_a Σ_β A_β ⊗ σ_a^β
    g_a = λ_a/2,     (A_β)_{αγ} = i ε_{βαγ}.

B has size 3·2^m regardless of spectator count. It multiplies only the
marked sites and a three-component index. The endpoints add at most
two sites. This proves sufficiency for the entire curve. By isotropy
we may average the read and write axis over X,Y,Z. Define

    O_p = (1/3) Σ_{α,γ} σ_j^α (B^p)_{αγ} σ_i^γ
    R_p = (i^p O_p† − (−i)^p O_p)/(2i).

R_p is a rotational scalar and ⟨R_p⟩ = D⁽ᵖ⁾(0).

### A term that cannot cancel

Choose distinct endpoints outside the marked set. Put X on each mark,
Z on j and either Z (even m) or Y (odd m) on i. Call the resulting
Pauli product P. No term can touch all marks below power m. At power m
all such terms carry i^m times a real coefficient, so the imaginary
part after multiplication by (−i)^m vanishes. At power m + 1 the
coefficient of P in R is

    c_m = (−1)^ceil(m/2) (m! / 3) (∏ g_a) (m + 1 + Σ g_a).

To see this, first insert a single identity among the m X factors.
There are (m + 1)m! orders, all with matrix A_x^m. Otherwise a mark
occurs twice. To end with X it must carry Y and Z in either order.
Between transverse endpoints only adjacent repeats survive. The
rightmost Y or Z maps the transverse plane to the x axis or zero,
and any intervening A_x kills that axis. Adjacent orders sum to
i[A_y,A_z] = A_x. There are m! arrangements of the resulting block
and other marks, weighted by one extra g_a. Finally the ZZ entry of
A_x^m is 1 for even m, and its ZY entry is −i for odd m. This gives
the sign above. Positive strengths suffice, even when equal to one
another, provided the other modes remain unmarked.

### Why no combination of smaller measurements can substitute

A nonzero coefficient on unrestricted qubits alone would be inadequate.
The states must be singlets. Set r = m + 2. Pair every active site to
its own spectator and let S be the product of r two-spin singlets.
Write Π₀ for total-spin-zero projection and define

    η = ‖Π₀ P |S⟩‖,     |V⟩ = Π₀ P |S⟩ / η,
    |±⟩ = (|S⟩ ± |V⟩)/√2.

P turns each pair into a triplet. Projection preserves those exchange
symmetries, so V is orthogonal to S. Every operator on fewer than r
sites misses a whole pair. Its cross term between S and V vanishes
there. This proves equality of *all* lower marginals, including ones
that use spectators. On the other hand R is invariant, S is a singlet
and its active marginal is maximally mixed. Thus for p = m + 1,

    ⟨S|R_p Π₀ P|S⟩ = ⟨S|R_p P|S⟩ = tr_active(R_p P)/2^r = c_m ≠ 0.

This proves η > 0 and gives a derivative gap 2c_m/η. The analytic
curves differ for sufficiently small positive times. The difference
in ⟨P⟩ is 2η. Extra unmarked singlet pairs preserve the construction.
Removing any one marked term leaves at most r − 1 active sites, so
the gap vanishes identically.

For reproducibility, η² equals (1/(m+1) + 1/(m+3))/4 for even m
and 1/(2(m+2)) for odd m. Average a common rotation over all orientations
to project onto invariants. The singlet pair contractions give the
average of u^m times R_zz² or R_yy R_zz for a rotation R with u = R_xx
uniform on [−1,1]. Conditional on u the transverse 2×2 block has squared
norm 1+u² and determinant u. Independent rotations of its rows and
columns give equal mean squares for its four entries and opposite mean
products on its diagonals. Hence the conditional factors are (1+u²)/4
and u/2. Integrating gives the stated values.

### Independent directions within one curve

This further check uses the same Hamiltonian throughout. For k from
zero through m construct V_k as above on the endpoints and only the
first k marks. Leave every other pair in its singlet. Different k give
orthogonal vectors by pair symmetry. Vary a pure state by normalizing

    S + Σ_k x_k V_k,     with real x_k.

At x = 0 the derivative with respect to x_k of the p-th time derivative
of D vanishes for p ≤ k and equals 2c_k/η_k at p = k + 1. Any extra
mark appearing just once has zero trace on its untouched pair, so it
cannot alter this diagonal entry. The Jacobian of the first m + 1
derivatives is triangular with nonzero diagonal. Locally all m + 1
quantities can vary independently. This gives an unbounded dimension
even for a single route as the system grows. It does not require
changing the coupling strengths between observations. The post-panel
[check](hierarchy_check.py) verified the seven-direction Jacobian at N = 16.

## Why finite systems close

**Order.** Among the N letters of any Pauli word, at least ⌈N/4⌉
are the same I, X, Y or Z. If that letter is a Pauli axis, multiply
on the right by its global product over every site. This acts on a
singlet as the known sign (−1)^(N/2) by a common π rotation. All
copies of that letter become identities. Track any Pauli phases.
If I was most frequent nothing needs doing. This leaves support on
at most ⌊3N/4⌋ sites. Pauli words span all observables. Thus even
recursively regrouping arbitrary products cannot outrun this ceiling.

**Linear inputs for a whole signal.** At fixed N let d be the singlet
dimension. The trace is known, so at most d² − 1 independent real
linear expectations are needed. There is a second ceiling. Resolve
the spin-one, zero-magnetization propagator into energy projectors.
For each absolute frequency, combine the signed sine terms and the
even cosine terms. Their real symmetric and imaginary skew-symmetric
observables give at most two inputs per frequency. The cosine terms
sum to zero at t = 0. With f absolute frequencies the bound is
min(d² − 1, 2f − 1), possibly loose. A zero frequency has no sine.

| Fixed N | Sufficient order ceiling from symmetry | Linear ranks for m = 0, 1, …, N − 2 |
|---:|---:|---|
| 4 | 3 | 1, 2, 2 |
| 6 | 4 | 1, 2, 5, 9, 11 |
| 8 | 6 | 1, 2, 5, 11, 22, 34, 42 |
| 10 | 7 | 1, 2, 5, 11, 24, 44, 81, 119, 146 |

The last two sites are always the endpoints. These are total linear
ranks for a known route, including lower orders. They count neither
independent parameters of a pure state nor extra spatial axes. Only
N = 4 plateaued in the available range. At N = 10 the eighth mark
still raises the linear rank despite the seven-site order ceiling.

Both numerical cutoffs agreed in all 24 cases. As an independent
check, [integer derivatives](hierarchy_check.py) build the Hamiltonian
from Pauli flips on a different basis, clear denominators and project
onto products of singlets. The even skew and odd symmetric parts are
ranked modulo 1,000,003 after removing normalization. Nonzero minors
certify matching lower bounds over the rationals. The spectral ranks
remain numerical estimates of the upper side.

## Where to look next

This is a theorem about exact information in a collective exchange
model. OFF-FRAME for a complexity crossing. There is no supplied
spatial layout, no travel front, and no conclusion about additional
physical dimensions or the necessity of light for existence.

The rule closes algebraically on a vector index and marked spins.
The required correlation order has no uniform ceiling as both grow.
Practical observation could still close much sooner. For λ_a = 1/a,
the first gap enters with coefficient 2c_m/[η (m+1)!] in the Taylor
series. That shrinks rapidly. The sampled gaps also declined, but
one family of witnesses gives no worst-case upper bound. The next
falsifier is a uniform error bound over **all** input singlets at
fixed observation time, precision and number of preparations. Can an
observer predict every such signal while ignoring high orders?
