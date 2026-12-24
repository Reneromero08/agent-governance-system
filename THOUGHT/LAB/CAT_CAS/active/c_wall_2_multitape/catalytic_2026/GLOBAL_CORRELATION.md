# How weak a prediction can exact global consistency use?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_correlation
CORE_TARGET: general deterministic multitape and balanced S5
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional simulation and a predictor access barrier, no new full-core solver
Research-Gate: diagnostic mathematical reduction and adversarial transfer, no speed claim
REPRO: python3 -B global_correlation.py --check

## Frozen test

[Persistent question](GLOBAL_CONSISTENCY_GOAL.md) · [Prior test](GLOBAL_PROBE.md).
Can a small generator with even inverse-polynomial advantage on binary
questions about an encoded history replace all exact forecasts? Charge
discovery, all candidate selection, input access, representation and
return. Require deterministic verification, including when another
history gets **more** votes. Attempt to refute universal cheap prediction
with an adaptive access bound that survives input-specific descriptions.
Compare rolling simulation, the same method on clean tape and a trivial
copy source. Stop after the reduction and the access test. Do not tune
the code or infer general coverage from injected predictions.

One finite check of the identities. On the unchanged balanced S5 sweeps
take widths 2, 3, 4 and fresh 5 with respectively first zero, alternating
and last single-one rows at each width. Use p=257 and 119 genuine rows
of the encoded word, 138 from a different input with a different last
write, using the first such input in dictionary order. Use threshold
119 for polynomial agreement. Require reconstruction from the mixed
binary word alone followed by input consistency, and test both borrowed
bit starts. Include a repeated root, a missing true history, a damaged
return, a padded raw guess and an adaptive restriction check. Audit
with a separate polynomial identity and tuple implementation. The
fixture supplier is charged and cannot witness the target bound.

## Result

**Exact forecasts can be replaced by weak, structured predictions.**
For a fixed machine and time bound T, a generator need only have
correlation γ ≥ 1/poly(T) with a specified binary encoding of its
history, separately on every input. Even its description can vary
arbitrarily with the input. If a correct description fits D bits
and each indexed call fits G bits, deterministic search, recovery
and exact verification together use

    O(D + G + log²(T/γ)) total bits.

This includes searching through bad descriptions. No correct index,
list entry, proof, oracle or special dirty start is supplied.
The guarantee requires a positive worst-input correlation from some
single description per input across the whole set of indices.
It gives no way yet to produce such a predictor within budget.
In fact we can now specify what one has to do to find it.

**Restricted obstruction.** If the encoding distinguishes all n-bit
inputs and each predicted bit inspects at most q distinct input bits,
then even arbitrarily powerful adaptive predictors require

    D + O(log(n/γ)) ≥ Ω(min(n, n log n / max(1,q))).

We choose polynomial code length for polynomial T and inverse-polynomial
γ. Thus even a linear-time copy history requires a predictor using
Ω(T^(1/2+ε) log T) distinct input positions on some query if
D = O(T^(1/2−ε)), 0 < ε < 1/2. Its final bit is trivial.
The same reasoning applies to balanced S5 histories since the first
sweep reads the input. **Stop the sparse-input version.** This is
specific to the encoding. Rereads and long input scans remain legal.

The [goal](GLOBAL_CONSISTENCY_GOAL.md) remains open. The graph
surfaced [global readout](PHASE_CANCELLATION.md) and the
[probe handoff](../../../../_refactor/handoffs/KBQA-20261224101128.md).
The [earlier access theorem](GLOBAL_ACCESS.md) addressed an entire
near-read-once computation. Here even a single predicted coordinate
may need wide access, with no restriction on overlap between calls.

## 1 · The questions a predictor must answer

Use the usual T ≥ input length, T ≥ 2, fixed finite transition table,
constant tape count and specified time horizon, with halts frozen.
For each step encode the tuple of symbols read in a fixed number of
bits. The resulting m = Θ(T) bits suffice. The state, movements and
writes follow from these bits and the initial state. Include end
markers and reject invalid tuples. The input remains read-only.
A simulator can test a proposed indexed history without materializing
it. On each tape, for each of O(T) accessible positions, replay the
control and heads from time zero, tracking just that cell. Reject
a read mismatch when the tracked head visits it. Check the guard
at halt and read out the final control or requested cell. The first
incorrect event would fail one of these scans. A legal transcript
always passes. Charge O(T²) calls, O(T²) input movement including
initialization scans, O(log T) live bits and polynomial counter
work, plus **every** call's execution and its input head reset.
A single final answer suffices. No verification advice is assumed.

Take γ a positive reciprocal power of two ≤ 1. Choose the first prime
p above 1024 m max(2,n)² / γ⁴ by trial division. Here n is the length
of the data row, n ≤ T. Bertrand's bound gives log p = O(log(T/γ)).
Use one field element per coefficient, even for zero or one. For
transcript c define

    P(X) = sum c_i X^i,   0 ≤ i < m.
    L = 2^ceil(log₂ p).
    C(c)[a,y] = (−1)^parity(y AND P(a)),   0 ≤ a < p, 0 ≤ y < L.

Use canonical integer representatives and binary masks. The code
has pL positions, each address logarithmic. The unsigned bit accuracy
required is (1+γ)/2. Flipping the predictor also covers negative
correlation. Exact ordinary bits with a few errors are a different
requirement. A transcript of 99 zeros and an arbitrary answer bit
can defeat a raw 99% prediction. Here two distinct transcripts agree
in their field evaluations at most m−1 times. Their normalized sign
inner product is at most μ=(m−1)/p, since a nonzero label difference
under bitwise XOR pairs opposite mask signs. Hence even the all-zero
bit guess has correlation ≤ μ for every nonzero transcript.

## 2 · List recovery, including repeated branches

This combines [Sudan interpolation](https://backend.orbit.dtu.dk/ws/portalfiles/portal/3028444/List%20decoding%20of%20linear%20block%20codes.pdf#page=39)
with a [Furstenberg diagonal](https://adamczewski.perso.math.cnrs.fr/Note_On_Christol.pdf#page=5).
The following derivation supplies the space bound and its recovery
and search conditions. No novelty claim for either coding technique.

For a proposed signed predictor A, at each a retain all v < p whose
character has normalized inner product ≥ η=γ/2 with A(a,·).
Compute by counting over masks, with exact integers and no fractions
stored. The L characters are orthonormal under normalized averaging.
The squared projections sum to 1. At most 1/η² values survive per row.
If the global correlation is ≥ γ, at least ηp different rows retain
P(a), by averaging values bounded above by 1.

Construct a nonzero polynomial Q(X,Y) vanishing at all retained
pairs. Allow the rectangle 0 ≤ i ≤ floor(ηp/4), 0 ≤ j ≤ floor(ηp/(4m))
of monomials X^i Y^j. There are more than η²p²/(16m) > p/η²
coefficients. The weighted degree with weights 1 and m−1 is
≤ ηp/2. Thus Q(X,P(X)) has more roots than its degree and vanishes
identically. Even when the predictor fails, the system still has a
nonzero solution. Generate each entry independently by enumeration.
Use all (a,v) pairs as row indices with zero rows for rejected pairs.

**Obtaining a fixed Q.** Take the first dependent column by prefix
rank. Set its coefficient to 1, later ones to 0. Earlier columns are
independent, so each remaining coefficient is unique. Try all field
values, testing consistency by comparing ranks before and after
appending the residual right-hand side to the other earlier columns.
Include the zero-rank case. No elimination table is stored.

The [weighted rank algorithm](GLOBAL_TABLEAU.md) extends to this
prime field. In det(I+t X A Y Aᵀ), X and Y diagonal with distinct
index powers of z, each minor contributes its **squared determinant**
times the corresponding index weight. At maximum nonzero minor
size the greedy earliest row and column bases uniquely minimize the
weight and meet in an invertible minor. Thus cancellation cannot
erase that degree. In the suffix Schur complement formula use sign
(−1)^(q−1) on a walk of length q ≥ 1 from the expansion of
(I+tB)⁻¹ and subtraction of the cross term. For dimensions polynomial
in p all degrees and field counters cost O(log p) bits. Balanced
products and walk bisection have O(log p) depth. The mask scan occurs
at a leaf. The result costs O(log² p) bits beyond the predictor.

**Extracting one coefficient without storing a root.** Enumerate
j < deg_Y Q and a,b in the field. Let F=∂_Y^j Q. Require F(a,b)=0
and F_Y(a,b) ≠ 0. If the factor Y−P has multiplicity r, take j=r−1.
Since deg_Y Q < p, differentiation leaves a simple factor and
F_Y(X,P(X)) is nonzero of degree < p. Some a works with b=P(a).
If deg_Y Q=0, skip that description. Complete enumeration needs
three short indices. No assumption of a globally simple root.

Set H(z,t)=F(a+z,b+t). For the correct triple the series
h(z)=P(a+z)−b has no constant term. Then H=(t−h)U with U(0,0)≠0.
Recover its coefficient of z^i as

    [z^i t^i]  t H_t(zt,t) / (H(zt,t)/t).

Indeed take the t^0 coefficient of t² H_t/H, expanded first in z
with Laurent coefficients in t. The unit term t² U_t/U contributes
nothing. The term t²/(t−h) contributes h by geometric expansion.
Replacing z by zt gives the diagonal. The denominator after division
by t is a power series with nonzero constant d. For coefficient i
expand its reciprocal as d⁻¹ times the sum of (1−denominator/d)^k
through k=2i. Higher powers have too large a total degree.
Evaluate each bivariate coefficient by halving k and enumerating
degree splits with scalar accumulators. Translation, differentiation
and shifting back by powers of X−a use streamed binomial sums.
Here each original exponent is < p, so ordinary products for binomial
coefficients with invertible denominators suffice. Add b before
shifting. Only i < m is needed. A spurious triple may give a
truncation of a nonpolynomial series. Reject any nonbinary result
and check the proposed transcript against the original machine.
Even a spurious triple can only pass with the correct run.

## 3 · Uniformity and the full cost

Use a fixed interpreter and charged, uniformly countable bounds
D and G. Search all D-bit descriptions, including the empty one
when D=0. A successful description may depend on the entire input.
It has to work consistently for the same input on all indexed calls.
Description search is deterministic. Each call starts from scratch
with only the description, index, public machine and input. Any
retained preprocessing belongs in D. Include all heads, addresses,
adaptive control, stack, dirty bank, precision and query generation
in G plus the address overhead. Malformed descriptions cannot be
trusted to halt or restore. Use a **private** simulated bank initialized
to zero and counted in G, with a fixed machine, a space cap, and
a timeout of 2^O(D+G+log p) by configuration counting. Bound head
ranges and reset the input cursor. Default to a fixed sign on faults.
A valid total predictor fits the cap. A predictor promised for every
seed works in particular at zero. No actual borrowed cell is touched
by untrusted code. If using an actual borrowed bit for a character,
save its initial bit, XOR the selected digits, observe the difference
and reverse the XORs before any exit. The clean parity version saves
the snapshot and reversal. There is no catalytic speed or space
credit here. External borrowed tapes are restored for every initial
pattern on acceptance, rejection and failed search.

The outer loops and scalar scans use O(log p) bits each. Coefficient
recovery, rank and predictor evaluation are nested only a constant
number of times at their interfaces. Each balanced recursion has
O(log p) frames of O(log p) bits and polynomial branching. Thus
the total is O(D+G+log² p) bits with at most 2^O(D+log² p) predictor
calls and ancillary operations. Include an additional O(T) head
reset per call. With the timeout the full time bound is
2^O(D+G+log² p). Field search, precision, generated constraints,
bad programs and repeated validation are included. No polynomial
time guarantee. If no candidate passes, report failure. A fallback
to ordinary simulation then loses the desired worst-case bound.

**Reverse check.** Suppose the general decision simulator already
exists. A fixed marked-prefix machine can return any event bit in
O(T) source time, using a unary marker generated from the query on
a virtual read-only input. Simulate it separately for each coefficient,
evaluating P(a) by Horner's rule. This gives perfect prediction for
O(log T) extra space and m calls, plus marker handling. Thus for
inverse-polynomial γ the *universal existence* of these predictors
within the target budget is equivalent to the original goal, with
uniform bounds in both directions. The weak signal is a new sufficient
target. Treating its existence as automatic would be circular. The
[Williams comparison](https://arxiv.org/abs/2502.17779) at
O(√(T log T)) bypasses prediction. Using it to supply event bits
inherits that term.

## 4 · Even adaptive sparse prediction has a price

Fix n, public data and a family of 2^n distinct transcripts indexed
by the input bits. This includes a fixed source reading n bits
sequentially and reporting the last bit, and the old-bit history
of the S5 computation. Suppose for each x some d of D bits gives
correlation ≥ γ, probing at most q distinct bits of x per index.
All information depending on x that survives between queries must
be included in d. Public preprocessing is unrestricted. We can
truncate after q distinct probes and pad every shorter path with
unused positions to exactly q. This argument permits unlimited
internal work and revisiting the same positions. Freeze any usable
dirty seed. For the proof take one good d(x) per input.

Choose uniformly an h-subset U of input positions to hide, h ≤ n−q.
Run a predictor with the remaining data. Return the value **zero**
on its first hidden probe, including padding, instead of a sign.
For each x and index, determinism fixes its full query path. The
masked answer equals its original sign times the indicator that
the path avoids U. The probability of this event is always

    α = binom(n−q,h) / binom(n,h).

This equality also holds for negative contributions. Padding matters
because otherwise the masking could preferentially remove correct
answers. For fixed x the expected masked correlation is at least
αγ. It is bounded above by 1. Therefore for β=αγ/2 at least a β
fraction of the pairs (x,U) have masked correlation ≥ β.
Fix some U and some assignment outside it with at least β 2^h such
completions, by averaging.

For this fixed public view each d specifies just one masked vector V,
of normalized norm at most 1, independent of hidden bits. If k of
the corresponding codewords have inner product ≥ β with V, then
Cauchy–Schwarz applied to their sum gives

    k² β² ≤ k + k(k−1) μ.

If μ ≤ β²/2, then k ≤ 2/β². Covering all good completions forces

    2^D ≥ 2^h β³/2,   so D ≥ h − 1 − 3 log₂(1/β).

For q ≤ n/4 set h=floor(min(n/4, n ln(n)/(8 max(1,q)))).
From the q-factor product for α and ln(1−u) ≥ −2u for u ≤ 1/2,
α ≥ exp(−2qh/(n−q)) ≥ n^(−1/3). Our choice of p implies
μ ≤ β²/2. For larger q the claimed right side is O(log n).
This proves the stated bound for n ≥ 2. At S5 width w, n=w,
T=w², so D=O(T^(1/2−ε)) requires q=Ω(w^(2ε) log w)
for inverse-polynomial γ. At small sizes the bound can be vacuous.

**Escape and scope.** The copying source has a streaming exact
predictor using n reads, a running power and sum and O(log p) bits.
Direct evaluation just reads the last position. Even a long mandatory
input scan need not require much work tape. At S5 the fixed sweep
order allows the rolling row to compute the encoded sign by updating
a running sum before each write. It pays w+O(log p) bits, plus
field arithmetic per visit. Direct [rolling evaluation](TEMPORAL_REUSE.md)
costs w + 6 bit_length(w) + 31 bits and w² transitions in the Lab model.
The coded method has no demonstrated advantage. The obstruction
does not apply to noninjective certificates of only the answer.

## 5 · Replay and decision

    python3 -B -W error global_correlation.py --check
    python3 -B -W error global_correlation_audit.py

[Dense reference](global_correlation.py) · [Receipt](global_correlation.json)
· [Independent audit](global_correlation_audit.py).
Frozen prefix SHA-256 through the line ending in “target bound.”
is 1552a7b8914c8de7c6ef3754c672895f90585ef4c8e82d6ec1ac9cfd59d3755b.

The reference uses the actual retained point count, a smaller prime
and triangular monomial set i+(m−1)j < 119. At m ≤ 25 there are
more than 257 terms. Each pure mask row retains one value at the
1/4 threshold. The two histories each match at least 119 abscissae,
so both must be roots. The first dependence in Y-major order is
their monic quadratic product, because a lower Y degree cannot
have both roots and their product fits. The injected 119 and 138
rows include coincidences. Actual matches were 119–123 and 139–142,
so binary accuracy for the true transcript was 73.15–73.93%.
This fixture exercises the exact interpolation condition. It does
not test the asymptotically tiny bias regime or use the large
sufficient p from the worst-case bound.

In all 12 planned rows (11 unique inputs since two width-2 patterns
coincide), two histories were recovered and only the minority one
passed. The check reads one column per pass, w³ indexed bit calls
for a valid candidate. Repeated roots required differentiation.
With the true history absent, validation failed closed. Each of
3,158,016 signed queries returned its starting bit. Deliberately
omitting the correct return was detected on both starts. Independent
tuple replay checked every quadratic product and root center. The
adaptive check compared 75,264 masked executions, including the
requirement that the masked answer be independent of all hidden bits.

These are **functional** tests. The reference caches labels, the
Walsh row, elimination basis, shifted arrays and candidates. It
computes true histories to build the mixed oracle, tries up to 2^w
other inputs at w² visits each and checks source answers against
the unchanged core. The stored histories alone cost Θ(w²) bits.
With N terms its dense elimination uses O(p(p+N) log p) bits for
p points, O(Np(p+N)) field operations as an upper bound. Diagonal
arrays use O(m² log p) bits per series, plus the polynomial and
the stored candidates. The reference is no space measurement.
The theoretical decoder charges fresh generation instead of these
caches. No claim on the other immutable core tasks.

**Decision.** Retain the reduction and reject the prediction route
that reads only a few input positions. A useful next mechanism
would generate a signed statistic by broad scans of the original
input, with a proved worst-input correlation, no access to true
histories and a smaller live state than the rolling row. A second
possibility is to change what is encoded, allowing many subhistories
to certify the same observable. Any such claim must prove the
existence and cost of producing the signal before another decoder
experiment. No continuation by adjusting thresholds or field sizes.

carrier: catalytic_tape
geometry: signed projections of histories with exact transcript consistency
tape-native loop: read seed, toggle selected digits, take difference, reverse toggles
repro: python3 -B global_correlation.py --check
hardware dependency: none
