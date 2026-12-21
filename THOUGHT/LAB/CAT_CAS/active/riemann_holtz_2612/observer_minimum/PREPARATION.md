# How many spins must cooperate to hide the next order?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B preparation.py --verify && python3 -B preparation_check.py && python3 -B preparation_view.py
Research-Gate: diagnostic preparation bounds, constructive circuits and finite control checks

[Change size or read time](preparation.html) · [Frozen plan](PREPARATION_PLAN.md) · [Ledger](preparation.json) · [Previous counterexample](RESOLUTION.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**Yes, under local preparation with the costs counted below.** Even with
arbitrarily many spins available, a finite limit on coordination caps the
correlation order needed to predict the receiver. With the harmonic
couplings of 005, hiding each successive order at fixed nonzero contrast
and fixed time eventually requires exponentially more coordinated spins.
This puts a price on the mechanism that defeated a finite observer in 005.

At time at most 1.7, suppose two pure singlets agree on **every** group
of up to 64 spins, but their signed signals differ by more than 0.2.
Then more than 2^50 marks are required. In at least one preparation a
single starting spin must be able to influence **at least 649,307,904,754
output spins** through the circuit. That takes at least 40 layers of
disjoint two-spin gates. The bound counts possible influence through
gates. It does not require every output pair to be entangled.

## Which resources?

Start in a product of individual spins. Count initialization, all
helper spins and flags, gates and their depth, control resolution, bit
write, evolution, read, repetitions and reuse through resetting. Gates
may join any two sites. This grants arbitrary routing without assuming
spatial distance. Independent copies are charged separately. We report
a vector of resources in a specified model. Converting to joules, wiring
length or wall time would require a device, clock, noise and layout model.
OFF-FRAME for a complexity crossing.

As in [004](HIERARCHY.md), the initial state s has total spin zero.
H = J²/2 + Σ S_a · J / a, with unmarked endpoints i,j. The signed
response D is half the difference of receiver Z means for the two phase
writes. We ask how many sites k one must measure jointly in the initial
state to predict that scalar to absolute error ε throughout [0,T].
The predictor sees all marginals through k. The observer never gets the
preparation label. A gap above 2ε on equal data defeats every predictor
using those data. This is a question about correlation order. A single
readout still has two outcomes. No spatial dimension follows.

## Constructing and reading the smaller states

Each four-spin block has two orthogonal singlets. Write S for the
two-spin singlet and +, 0, − for the triplets. Use

    U = S ⊗ S
    V = (|+ −⟩ + |− +⟩ − |0 0⟩)/√3
    s± = (U^⊗g ± V^⊗g)/√2.

Create one superposition, then fan its branch out to g blocks by a
binary CNOT tree. Inside each block one two-spin reflection fixes 00
and maps 10 to (−01 + 10 + 11)/√3. Copy those two labels to the second
pair in parallel. Two final pair gates change basis to singlet and
triplet labels, reversing + and − on the second pair. Total preparation
is 6g gates in 4 + ⌈log₂ g⌉ layers with no auxiliary spins.
[Executable circuit](preparation.py) verifies amplitudes and traces the
input dependencies gate by gate.

Any one-site transition between U and V vanishes. Below order 2g some
block has at most one site touched, so the two states agree exactly.
Multiplying Z on the first and third spin of every block gives an
expectation gap of 2·3^(−g/2). Those sites are the marks in block order,
except in the final block where they send and receive.

| Spins | Equal through | Prep gates / layers | Gap at 1.7 | Gap at 2π |
|---:|---:|---:|---:|---:|
| 4 | 1 | 6 / 4 | 1.145076 | 0 |
| 8 | 3 | 12 / 5 | 0.347405 | 0.545491 |
| 12 | 5 | 18 / 6 | 0.019527 | 0.267052 |
| 16 | 7 | 24 / 6 | 0.000388 | 0.054417 |

The 12-spin pair crosses the 0.2 threshold when given more time.
The 16-spin pair never crosses it on the six sampled times. A small
gap in one example cannot prove closure. The four-spin return to zero
also shows why a later reading need not be more informative.

All 120 full-sector responses across both signs, both single branches,
and a fresh random pairing with two partial-swap layers per size agreed
with the reduced model to 1e-9. Dephasing erased the sign, giving the
average of the two branches. Removing the last marked coupling erased
the gap at every tested time. All 16 choices of size and retained prefix,
480 state/time checks including the full prefixes, passed the variance
and signal bounds below. Samples are simulated expectations. Copy costs
are guarantees calculated separately.

## What a full response estimate costs

For a known random equiprobable write b, record b times the observed Z
sign. This lies in [−1,1] with expectation D. For independent preparations
the chance of a sampling error above 0.05 is bounded by
2 exp(−r·0.05²/2) (the centered bounded variable has log moment generating
function with second derivative at most one, its tilted variance).
Thus r = 2,952 is sufficient for 95% confidence, leaving 0.05 for
implementation. That is per estimate. For two estimates double all
work and the union bound gives at least 90% joint coverage. These
sufficient counts are deliberately conservative.

**One estimate at t = 1.7.** Analog and digital columns are alternative
implementations of the same evolution. Both charge preparation. Totals
for both signs appear in the [interactive replay](preparation.html).

| Spins | Prep gates across copies | Active links per shot | Analog exchange action per shot | Digital gates across copies | Precision bits |
|---:|---:|---:|---:|---:|---:|
| 4 | 17,712 | 6 | 7.65 | 41,484,456 | 21 |
| 8 | 35,424 | 28 | 49.0875 | 7,966,754,280 | 28 |
| 12 | 53,136 | 66 | 113.36875 | 100,162,992,456 | 32 |
| 16 | 70,848 | 120 | 199.85625 | 565,969,676,040 | 34 |

Add rN spin initializations or resets, r random bits, r writes, r reads
and r updates to a 12-bit success counter per estimate. Digital gate
totals already include writes. A reusable machine can serialize the shots
with r·t = 5,018.4 units of analog evolution plus setup and measurement,
or pay for parallel copies. The per-shot schedules in the ledger exclude
the classical counter and reset/read latency. The confidence guarantee
assumes ideal initialization and detection. Any errors there must also
share the implementation allowance.

* **Simultaneous exchange.** In units with ℏ = 1 drop the global scalar.
  Each pair has coefficient 1 + λ_a + λ_b, with λ = 0 off the marks.
  Sum the integrated term norms to get A = 3t[binom(N,2)+(N−1)Σλ]/4.
  This action proxy charges every link, even if supplied simultaneously.
  For implementation error ≤ 0.05, the sum of preparation and write
  operator errors plus integrated generator error may be at most 0.025.
  A pair angle error δ costs at most 3|δ|/4 in that sum.
* **Digital alternative.** Cycle through all pairs in N−1 disjoint
  rounds per sweep. With s sweeps, first-order splitting costs at most
  A²/s in response. Integrating the difference for one sweep bounds its
  operator error by half the sum of pairwise commutator norms times the
  squared step, at most A²/(2s²). Telescope and double for a bounded
  expectation. Use s = ⌈A²/0.025⌉, skipping evolution at zero time.
  With Q total gates per shot choose b = ⌈log₂(2Q/0.025)⌉ so per-gate
  operator error ≤ 2^−b costs at most 0.025 more. Here b specifies
  accuracy, not total program storage. An explicit schedule uses two
  ⌈log₂ N⌉-bit addresses per gate, a fixed gate type and a constant
  number of angles to b plus guard bits of precision. Repeated sweeps
  can reuse one stored round list. For example the exchange angles in
  one sweep need at most binom(N,2) entries. Arbitrary calibrated
  two-spin gates are primitives in this model.
* [Digital check](preparation_check.py) enumerated every link exactly
  once per sweep at all sizes. For four and eight spins it also powered
  the rounded sweep matrices with ideal preparation and write. Largest
  absolute discrepancies were 0.000807 and 0.000117 (rounded up).
  The 12- and 16-spin digital costs use the bound. We did not run
  billions of gates or physically perform thousands of shots.

## A ceiling from preparation alone

For a pure output of a depth d unitary circuit on independent spins,
let C be the largest number of output wires reachable from any one
input. With B two-spin gates,

    C ≤ min(N, 2^d, B + 1).

Each layer can double the set and each gate adds at most one wire.
Conjugate the projector onto each input spin's original state by the
preparation circuit. Each projector is supported on at most C outputs.
They commute, and their common +1 eigenspace contains only the prepared
state up to phase. Any other state with those same marginals must
satisfy all these projectors. Therefore **order C suffices exactly**,
even without knowing the circuit, in the sense of uniqueness. This
does not give a fast reconstruction algorithm. It uses exact marginals
and includes all output wires or helpers returned to fixed clean states.
It does not apply unchanged to arbitrary discarded environments.

## A quantitative ceiling even with many weak interactions

Here is a second argument specific to the harmonic response. It avoids
reconstructing the state and works with a bounded number of moments
at finite precision. Keep the first K marks, or all if fewer. For each
axis β let F_β = Σ_{a>K} S_a^β/a on the discarded tail and define
V = Σ_β ⟨F_β²⟩. A singlet has zero one-site means.

**Coordination controls fluctuations.** Pull each centered spin back
through the preparation and apply it to the product input. Expand in
a product basis whose first vector at each site is its initial state.
There is no all-initial term. In any other basis string pick one changed
input. Only output spins reachable from that input can contribute to
that coefficient, at most C of them. Cauchy–Schwarz coefficient by
coefficient and summation give

    V ≤ (3C/4) Σ_{a>K} 1/a² ≤ 3C/(4K).

This includes pure outputs on the observed spins with an independent
environment left over. With independent preformed blocks of size b₀
replace inputs by blocks and C by their largest combined spread,
at most b₀·2^d. Unlimited independent singlet pairs change a constant.

**From fluctuations to signal.** In [004's recurrence](HIERARCHY.md)
use the two normalized vectors with components σ_i^α s/√3 and
σ_j^α s/√3. Isotropy makes the signed response the negative imaginary
part of their propagator matrix element. The omitted generator is
Σ A_β ⊗ F_β. The block row of A matrices has norm √2 because
Σ A_β A_β† = 2I. The fields F commute with the retained evolution
and the sender Pauli matrices. Integrating the unitary difference once
therefore bounds the signal change by T√(2V). This also makes the
measured two-site variance a sufficient certificate when available.

**From the retained marks to low order.** Put W_K = Σ_{a≤K} 1/a
over the retained marks. On spin one the retained Hamiltonian has
spectral radius at most 3W_K/4 around its center, as in 005. Interpolate
its exponential at n Chebyshev roots on this interval. The monic nodal
polynomial is bounded by twice the half-radius to power n. The scalar
remainder is bounded by T^n/n! times its modulus. For complex values
rotate the pointwise error to the real axis before using the real
remainder theorem. Every degree n−1 term uses at most n−1 marks plus
the endpoints. Hence an order n+1 predictor has error at most

    T √(3C/(2K))  +  2 (3 T W_K / 8)^n / n!.

The first term vanishes with no tail. These estimates use ideal initial
marginals. For any extra nonzero error allowance, expand the interpolant
in the centered powers of [005](RESOLUTION.md), sum absolute coefficient
bounds over the time window, and divide that allowance by the sum to
set complex moment accuracy. For fixed K and n this is finite regardless
of total size. The charged protocol above reads D directly, without
performing tomography.

### Numbers at T = 1.7, ε = 0.1

[Rational certificates](preparation_check.py) set K = 2^h and use
W_K ≤ 1 + 0.694h. Budget 0.05 for each term. Some sufficient ceilings
over arbitrarily many available spins are

| Preparation depth at most | Exact-data ceiling | Signal ceiling at error 0.1, taking the better bound |
|---:|---:|---:|
| 2 | 4 | 4 |
| 4 | 16 | 16 |
| 8 | 256 | 27 |
| 16 | 65,536 | 37 |
| 32 | 4,294,967,296 | 56 |
| 64 | 2^64 | 94 |

Conversely, if equal data through k hide a gap above 0.2, set n=k−1
and take the largest h certified by the second term. The tail must
exist and at least one state must have C > ε² K/(6T²). The exact-data
argument also forces C ≥ k+1 for both pure preparations.

| Equal through k | h | Minimum spread, at least one circuit | Minimum depth |
|---:|---:|---:|---:|
| 16 | 9 | 17 | 5 |
| 32 | 23 | 4,838 | 13 |
| 64 | 50 | 649,307,904,754 | 40 |
| 128 | 103 | > 5.84 × 10²⁷ | 93 |

These are lower bounds. No assertion of tightness. Since n! ≥ (n/e)^n,
one may take h proportional to n with a sufficiently small positive
constant at fixed T. The required spread and gate count then grow at
least exponentially in k, while depth grows at least linearly. This
holds for any preparation in the model, independently of the special
states constructed in 005.

### Continuous preparation and a loophole

Even if the gate count is ambiguous, charge the preparation action
Λ = ∫Σ_{i<j} ‖H_ij(t)‖ dt for pair terms, in units with ℏ = 1. Move
all one-site rotations into an interaction picture. A tail field in
that frame is still a sum of rotated single-spin axes. Its initial
standard deviation is at most 1/(2√K). The commutator of a pair
generator with that fixed final field has norm at most twice the
generator norm divided by K+1. Integrate the Heisenberg equation and
use the triangle inequality for centered standard deviations. Since
the final mean vanishes,

    √V ≤ √3 [ 1/(2√K) + 2Λ/(K+1) ].

For K ≥ 24T²/ε² and Λ ≤ εK/(8√6 T) this again makes the signal tail
at most ε/2. For the k = 64 example one preparation must exceed
3.37 × 10¹² units of pair action by this test alone. This holds even
with simultaneous pair couplings. Starting entirely from pure product
spins costs at least N/4 as well, since each final marginal I/2 is
trace-norm distance one from its freely rotated starting pure state.
Each pair contributes at most twice its integrated norm to each of its
two endpoints. This latter argument disappears with free singlet pairs.

**What fails without resource accounting?** An unrestricted N-body
generator i(|s⟩⟨0...0| − |0...0⟩⟨s|) of norm one prepares any balanced
singlet from all zeros in π/2. Its description and joint control already
contain the desired state. Bounding time or that single norm alone
cannot replace charging the support of interactions. A free shared
source or free global broadcast likewise bypasses the preparation
model. Postselected protocols would have to count attempts and
communication. The deterministic circuit bounds do not price them.

## Charging the actual large example from 005

Use exactly its notation. There are G sign groups, prefix P = 100G,
M tail marks, L = 10,000M spins per symmetric set and
N = P + 2L + 4G(k+1) + 2 physical spins. Integral comparison gives

    P(exp(2G) − 1) ≤ M ≤ ceil((P+1)exp(2G)) − P.

The L−M fixed up-padding spins have joint permutation symmetry and
rotation invariance in every branch. Any pair has Z correlation 1/3
because the pair is symmetric, with Pauli dot product one. Their
total Z variance forces C ≥ (L−M+2)/3 by the same coefficient argument.
This lower bound directly prices the large coherent reference used by
that construction.

For an explicit preparation upper bound, use a register with one excited
wire specifying a count between 0 and r. One X and r successive
two-wire rotations can load square roots of any real count distribution
with signs. With t positions remaining and count b, emit a one with
amplitude √(b/t), then decrement the register if a one was emitted.
This generates the uniform superposition at each weight by induction.
Each step uses at most r controlled rotations and r controlled swaps
for a cyclic shift. A controlled swap uses two CNOTs around a Toffoli,
which uses five two-wire gates by the controlled square-root-of-X
construction. Reset the final known zero-count wire by X.

* For G flags load the sign-count law, then emit G bits this way.
  This costs at most G+2+8G² gates.
* For Ω load the alternating uniform weight register of length L+1,
  copy its labels into a second register, emit the two equal weights
  and complement the second set. Allow 3L+4+16L² gates.
* Use M controlled swaps to assign partners, Gk CNOTs to repeat the
  signs and 5G(k+1) gates for the quartet flag encoders above. Prepare
  the prefix and endpoint pairs in P/2+1 gates. Reserve G+1+2(L+1)
  extra wires returned clean. Serial depth is at most the summed gate
  count. The earlier readout, precision and repetition formulas apply
  using this count and N, with helpers idle during exchange.

For k = 64 the old example alone requires over 10^1121 spins and
at least 3,722 preparation layers. The explicit upper construction uses
fewer than 10^1122 wires and 10^2244 preparation gates per copy. These
are analytic scale bounds, **not simulated sizes or universal minima**.
The circuit specifies ideal amplitudes. Finite controls preserve the
readout to the charged tolerance, while exact equality of all lower
marginals refers to ideal preparations.

## What remains open

The hierarchy closes for the stated finite resources, with a much
smaller ceiling possible than the raw spin count. The bounds leave a
wide gap between a necessary budget and a working preparation. Can a
family with local interactions and bounded propagation speed approach
the lower bound without building a macroscopic reference? That would
test spatial locality independently of the present all-pairs model.
