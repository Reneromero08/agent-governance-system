# How cheaply can we check a history while it is being generated?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_stream
CORE_TARGET: general deterministic multitape and all three immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical transfer test and exact controls, no metered space submission
Research-Gate: diagnostic one-pass verification of adaptive read and write records
REPRO: python3 -B -W error global_stream.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Votes](GLOBAL_VOTES.md) ·
[Heavy proposals](GLOBAL_MASS.md). Let the predictor consult the actual
program and input during execution. If a proposed run is correct with
probability at least 2^(-b), can we check it once, without replaying
the random choices or retaining the row? Allow a private randomized
filter to accept even a correct log with probability only 2^(-a).
Charge the loss of probability, every writable bit, all control and
addresses, rereads, execution time and exact return on every loan.
Compare checking one given log with solving the original problem.

Predict a product lower bound on space times (a+1) for a general
one-way filter with small false acceptance relative to 2^(-a).
Use independent segments with an unknown turnaround distance after
a string of writes. Condition on acceptance and compare to replacing
one queried bit. Try to break the bound using history-dependent states,
shared randomness, a restored bank or predicting the turnaround.
Try matching it up to logarithms by predicting only head ranges in
time blocks. Test the effect of revealing the schedule, requiring
a signed advantage instead of rare acceptance, and allowing rereads.
Reject the universal filter as a route past the square root if the
product is linear. No such inference for unrestricted algorithms.

One theory test. Start with a live width-two coupled check. Exhaust
all binary segments at lengths 1 through 5 and all two-segment cases
at lengths 1 through 3. Check small stochastic examples against the
conditional counting step, all decisions, incorrect queries and all
two-bit initial loans. Test a missing route check and a deliberately
colliding fingerprint. Check all registered immutable inputs and
fresh sizes 15, 25, 41 (seed 260228). Require a corrupted log to be
detected with independent evidence. Stop after these checks. No
tuning of blocks, statistical thresholds or restricted fixtures.

### Signed control specified before the full checks

After the width-two preflight, add a stronger control to the same test.
Require the expected signed weight of every bad stream to be negligible
relative to the weight of every good stream, even in an arbitrary
mixture with only 2^(-b) good mass. Test a Chebyshev polynomial in the
number of good time blocks. Store internal writes for one block. Try
one shared polynomial fingerprint over all sampled blocks, guessing
only their visited intervals and checking the guesses. Predict a
cube-root cost up to logarithms for constant b. Include the scale of
the signed weights, field precision, random choices and deterministic
recovery. Exhaust small ordered samples and use exact integer bounds
for larger samples. Check both signs, multiple valid witnesses and
cancellation under a missing block index. This is a verifier test.
A general construction must still produce the witnesses.

## Result

**A signed vote can check a proposed computation in one forward pass
with a smaller space exponent than a nonnegative acceptance test.**
This counts the precision needed to use the vote. Let T be the number
of steps. Suppose valid proposals have total probability at least
2^(−b) and every valid proposal gives the same bit. No distributional
assumption on the input. The extra cost of the signed check is

    O( ((b+1) T)^(1/3) log(T+2) + b ) bits,     0 ≤ b ≤ T.

For a fixed b this is a cube root up to a logarithm. It is a bound on
**checking supplied records**, including false ones. The simulator must
also generate them. A simple adaptive generator failed badly on actual
coupled S5 inputs. It spent 4,479 bits of probability loss on a 4,096-step
case. The [QCAT_HOLO transfer](GLOBAL_HARMONICS.md) shows how to apply
the signed check to a tree of possible histories directly.

A nonnegative one-pass filter for arbitrary logs needs s(a+1) = Ω(T)
if its acceptance is at least 2^(−a) on good logs and at most a quarter
of that on bad logs. This obstruction already applies at b=0 to the
specified filter interface, even though a promised correct generator
needs no filter. It is a worst-case requirement across good and bad
logs. It places no lower bound on general simulation with rereads.
The [overall goal](GLOBAL_CONSISTENCY_GOAL.md) remains active.

## 1. What is being checked?

Use a fixed number of unit-step heads, one per writable tape, and
constant alphabets. Stays and arbitrary data-dependent reversals are
allowed. One proposed record contains the positions, read symbols,
writes, control, movements and any permitted witness choices at a tick.
Pad halts. Include a public bound T and a fixed encoding. A machine
may also supply a read-only input of length at most T, which the
verifier can rescan. Initial writable symbols are known or computable
from this input within the charged budget. Index all reachable cells
in a range of O(T). A control and its positions have O(log T) bits.

Check transitions, clock, initial state, head continuity, read-only
answers, output and padding locally. A discrepancy kills the score.
For a decision require a final control bit. A requested output cell
can be latched at the last write using a marked track. Repeat for a
write-only stream. No output memory is used as scratch. Equivalent
encodings with many valid stories are allowed only with a proof that
every globally valid story gives the source answer. For ordinary
deterministic literal histories there is only one.

The challenge is read-after-write consistency. It matters that the
log can be drawn privately and then streamed, one record at a time.
It cannot adapt to the checker's secrets. An online proposer can use
the actual input, the program and its own earlier guesses. The verifier
never tells it which tests were selected. A trace is the unit of the
pointwise statements below.

## 2. Why losing a little success probability per turn can be fatal

Background on augmented index and one-way versus reverse passes is in
[Jain and Nayak](https://arxiv.org/abs/1004.3165) and
[Magniez, Mathieu and Nayak](https://arxiv.org/abs/0911.3291).
The following argument concerns rare acceptance and partially revisited
writable cells. The usual constant-error Dyck bound alone would not give
this tradeoff.

A fixed log reader can execute a proposed write, compare the claimed
read to its own tape, and accumulate the conjunction. It is a linear-time
multitape source with a single decision bit. Consider q consecutive
segments of length 3n+1, starting on fresh blank cells. The construction
uses no index written into an external array.

* Write n fair independent bits in reverse order while moving right.
  Stop at a fresh blank cell. Call the string in return order X.
* Choose J uniformly from 1 through n, independently of the past.
  Move left to read and clear X₁ through Xⱼ. Reverse immediately after
  the Jth read, revisit the cleared zeros, pad on the blank and advance
  to a fresh segment. All endpoints, lengths and the count of turns
  can be known beforehand. The return depth is revealed only after
  the n writes.
* A bad segment reports the opposite Jth bit, still clearing that cell.
  The rest is unchanged. A single false claim suffices to make the
  whole log invalid.

This needs a constant record alphabet. The checker can reconstruct
positions and a clock or receive them explicitly. It can use arbitrary
computation between records. Its access to this variable log is one-way.
The entire s-bit state at a cut includes dirty storage, addresses,
control, clock information and buffers. A fresh independent coin
stream is allowed. Condition on independent public coins if present.
A fixed initial bank suffices for a bound on every-start guarantees.

Let P be the joint law of valid logs and verifier randomness. Let A be
acceptance and Q = P conditioned on A. Use base-two relative entropy.
Suppose P(A) ≥ δ = 2^(−a) and every invalid log is accepted with
probability ≤ δ/4. Then D(Q||P) = log₂(1/P(A)) ≤ a.

Fix segment i. Let H contain everything through the previous segment.
Let M be the state after its n writes and before J. Given H, M, J and
X before J, let p be the posterior probability under P of the actual
bit Xⱼ. It is a random variable evaluated at the true bit. Two facts
put very different requirements on this posterior.

1. Under P, conditional on any H, the sum of the n mutual informations
   I(Xⱼ : M | X before j, H) is at most s by the chain rule. The expected
   binary entropy deficit at random J is at most s/n. Thus the event
   E = {p > 2/3} has probability ≤ s/(cn), with
   c = 1 − H₂(2/3) > 1/16. On E the conditional binary distribution
   has a heavy side above 2/3.
2. Flip the Jth claim only in segment i. At the verifier's interface
   after the writes, the likelihood ratio on the honest support of
   (H, M, J, prefix, displayed bit) is (1−p)/p. Future records and
   fresh coins have the same conditional law. The unseen tail of X
   is never revisited. Extra support under the flip can only increase
   false acceptance. Hence

       P_flipped(A) ≥ P(A) E_Q[(1−p)/p].

   The ratio has mean at most 1/4 under Q. It is at least 1/2 off E,
   so Q(E) ≥ 1/2. No assumption of independent successes under Q
   has entered the proof.

By data processing, the relative entropy paid in this segment,
averaged over H under Q, is at least

    Q(E) log₂(cn/s) − 1 ≥ (1/2) log₂(cn/s) − 1     when cn ≥ s.

Indeed the conditional binary relative entropy is at least the cross
entropy contribution of E minus one bit. This argument uses all new
coins and the segment's inputs in the relative entropy chain. It never
counts the same state as fresh information in a later segment.
Take n = 256 max(1,s) and q = floor(T/(3n+1)). Each segment costs
more than one bit. Thus a ≥ q whenever q is positive. Padding any
unused steps gives **max(1,s)(a+1) = Ω(T)**, also when q=0.
Randomized state, previous trials and returns on both answers are
covered. The proof charges the dirty state in s. It does not claim a
lower bound in clean state alone.

**Escapes.** A hint giving J in advance lets this family compare
the selected bit directly. A general verifier for this family must
also compare all earlier return claims if those too can be faulty.
Guess J and fingerprint the requested prefix to handle those claims.
A full reread of an arbitrary fixed log per cell checks all accesses
exactly in logarithmic space and O(T²) record visits. A one-pass
random single-cell test can give a tiny decision advantage on a
single log after centering. It gives a large positive score to many
bad logs, which can drown out a rare good log in a mixture.

## 3. How to reduce every log to a count of good blocks

Partition time into N = ceil(T/B) blocks. In a single forward pass
check every repeated read **within** its block against the latest
local write. Keep at most B symbols per tape plus flags and endpoints.
Contiguous offsets suffice. Reject locally malformed steps. For a cell
x on a tape, let r and w denote its claimed read and write in a tick.
For block i, on the cells visited in it define the residual

    E(i,x) = initial(x) + sum over all prior blocks at x of (w−r)
             − first claimed read of x in block i.

Set it to zero for cells outside that block's visited interval. Use
integer symbol codes. An equally valid variant uses XOR on individual
bits throughout. The updates telescope through every correct prefix.
The first incorrect external read has nonzero residual, even if later
errors happen to cancel. Consequently z, the number of blocks whose
entire residual is zero, equals N exactly on globally correct logs
that pass the local checks.

One can check a specified set of blocks without keeping their
contents. Guess their intervals on each tape before reading the log.
Recompute and **require equality** with the actual ranges. Every
intermediate cell is visited because the heads move at unit speed.
These guessed intervals let the checker process earlier updates for
precisely the future cells needed. A wrong range has zero weight.
Duplicate block requests must have the same true endpoints. Use
one copy per distinct request to form the residual test.

For the integer version assign distinct exponents below D = O(T²)
to all (block, tape, cell) triples. Accumulate the polynomial with
those residual coefficients at a private field element. Process the
initial contribution, the updates for all selected later intervals,
and the first reads with the indicated signs. One accumulator suffices.
This is linear in the underlying record contributions even if errors
in several blocks have the same address. With a prime above all
absolute coefficient bounds, a bad tuple gives a nonzero polynomial.
Drawing the evaluation point uniformly from 2^r distinct elements
gives false equality probability at most D/2^r. Choose a prime larger
than both 2^r and the coefficient bound, at most twice that maximum
plus a constant. Trial division is sufficient. Enumeration, long
multiplication, modular exponentiation and search take O(r+log T)
bits and at most 2^O(r+log T) time.

**Nonnegative comparator.** Guess all N interval labels using a
fixed A = O(log T) bits per block, including its index in prescribed
order. With a private point large enough for error ≤ 1/4, this
accepts good logs with probability 2^(−AN) and bad ones with at most
a quarter of that. All incorrect guesses fail. Space O(B+AN+log T).
At B around √(T log T) this matches the preceding tradeoff in the
combined cost s+a up to logarithms. Knowing the schedule by some
other means must include its generation cost.


## 4. Replace a positive test with a signed one

Seek an integer polynomial P with degree d, P(N)>0 and

    |P(z)| ≤ 2^(−b−4) P(N)     for each integer 0 ≤ z < N.       (1)

The scale must also be affordable. Low degree for Boolean OR has
a substantial literature, including [de Wolf on small-error
symmetric functions](https://arxiv.org/abs/0802.1816). Here is an
explicit construction so that uniform generation and coefficient
size are accounted for. Let C_j be the Chebyshev polynomial specified
by C₀ = 1, C₁ = x and C_{j+1} = 2x C_j − C_{j−1}. Substituting
cosine or hyperbolic cosine in the recurrence proves the corresponding
multiple-angle identities.

**Fixed b.** Use (N−1)^d C_d(2z/(N−1)−1), with
d = ceil((b+5)√N/2). At the good endpoint the argument is
(N+1)/(N−1), with inverse hyperbolic cosine at least 2/√N.
The ratio is at most 2 exp(−2d/√N) ≤ 2^(−b−4). For N=1 or
d≥N use the exact polynomial z(z−1)…(z−N+1). These are the two
branches of the primary finite check.

**Dependence on b.** To avoid a linear degree penalty in b, take
h=b+1. If h≥N use the exact polynomial. Otherwise multiply

    R(z) = product over 1 ≤ i < h of (z−N+i)

by one factor for each t = h, 2h, 4h, ... strictly below N,

    (N−t)^k C_k(2z/(N−t)−1),      k = ceil(4h √(N/t)).

At distance m=N−z with 1≤m<h the first product vanishes.
For m≥h put j=floor(log₂(m/h)). The magnitude ratio from R
is binom(m−1,h−1) ≤ 2^((j+4)h), using
binom(n,k) ≤ (en/k)^k for h>1. Each factor with t≤m has magnitude
ratio at most 2 exp(−2k√(t/N)) ≤ 2^(−10h). The other factors have
ratio at most one by monotonicity above 1. There are j+1 suppressing
factors except when m=N=2^j h, when there are j≥1. Even then
10j−(j+4)≥5. This proves (1). The geometric series gives
d=O(√(N(b+1))). The audit also evaluated this extension separately
at five sizes, through 1,024 blocks. At small sizes it can have
worse constants than exact testing.

After clearing the denominators every coefficient and the sum of
absolute coefficients have O(d log(T+2)) bits. To generate a single
coefficient, enumerate expansion paths of the recurrence, taking
one linear term, constant term or two-step return at a time. A k-step
factor uses O(k) choices with deterministic padding after termination.
For example the cleared recurrence uses 2(2z−(N−t)) times the previous
polynomial minus (N−t)² times the one before it. Multiply one path's
constants, count powers and add only the requested terms. Do this over
all factors with a shared O(d)-bit choice string, an integer product
and a sum. This takes 2^O(d) poly(T) time and O(d log(T+2)) space.
The finite audit stores the small coefficient lists explicitly.

### A ballot with a known normalization

Write P(z)=sum c_j z^j. Use A bits for the index and all guessed
endpoints of one block. Let l = ceil(log₂(d+1)), choose K so that
|c_j| 2^(Aj) < 2^K for every j, and set L=K+l. All are computable
within the same bound. The following procedure returns −1, 0 or +1.

1. Draw j in l bits. Out-of-range or zero-coefficient choices give zero.
   Continue with probability |c_j| 2^(Aj−K), using K coin bits.
2. Draw j ordered labels independently with replacement. Check the
   intervals, all local constraints and the joint fingerprint of the
   selected blocks. A failed check gives zero. The empty tuple still
   requires local validity.
3. On success return sign(c_j) times the proposed answer sign.

Ignoring hash collisions, a locally valid stream has z^j surviving
ordered label strings, since each good block has exactly one correct
interval description. Thus the expected multiplier is P(z)/2^L.
Use r = L+b+5+ceil(log₂(D+1)) for the private field test. The change
in expectation from collisions is at most 2^(−L−b−5) by conditioning
on the entire draw before hashing. This prices the cancellation
rather than assuming that a constant collision rate is sufficient.
One must keep block identity in the hash and enforce the endpoints.

For a valid mass at least 2^(−b), the oriented mean is at least

    (1 − 1/16 − 1/32) 2^(−b−L) P(N) > 2^(−b−L−1).

Turn zero into a fair vote. Estimating the resulting acceptance
probability to within 2^(−b−L−4) suffices to give the exact bit.
The probability advantage above one half is half the signed mean.
The [QCH analysis](GLOBAL_HARMONICS.md) gives a different way to
sum the signs that needs no acceptance-probability theorem.

### Deterministic cost and the missing ingredient

Given a uniform randomized proposer using g bits and at most 2^O(g)
time on every run, the combined procedure has space

    S = O(g+B+√(N(b+1)) log(T+2)+b)

and time at most 2^O(S). This includes the draw, endpoints, field
construction, bit arithmetic, scan of selected requests, source
simulation within the proposer, stack and input positions. There
are no repeated reads of the random proposal. A sequential input
lookup can take O(T) moves. There are O(T) read-only transition
checks and O(Td) initial-symbol lookups even if sampled ranges are
scanned separately. Add any proposer rereads, preprocessing and
address generation to g and its time. Physical work-tape scans,
including searches through B cells, add polynomial factors.
The algorithm can always charge an ordinary deterministic tape
and leave all external dirty cells unchanged. Count any supplied
dirt used as state, even if later restored. No benefit is claimed
for an idle loan.

For a deterministic simulation use the quantitative
[acceptance-probability theorem, Theorem 1.2](https://github.com/openai/math/blob/main/preprints/Exact-Derandomization-of-Logarithmic-Space-L-equals-RL-equals-BPL-September-23-2026/paper.pdf)
under the [previously documented assumptions](GLOBAL_VOTES.md#external-input-and-scope).
Pad virtually to length 2^O(S), so the fixed randomized computation
has logarithmic space and polynomial time in that length. Supply
O(S) unary precision virtually. All addresses, the virtual head and
scratch are counted. The theorem gives deterministic O(S) space and
2^O(S) time. This part relies on the cited preprint. None of our
finite checks is a formal verification of that theorem.

Take B=ceil(((b+1)T)^(1/3)), capped at T. The overhead is below
√T by a fixed power whenever b is itself below √T by a fixed power.
For example if g,b ≤ T^(1/2−ε) with 0<ε≤1/2, one gets
O(T^(1/2−ε/3) log(T+2)) bits. The direct general comparator is
[Williams's O(√(T log T)) simulation](https://arxiv.org/abs/2502.17779).
The premise about g and b has **not** been obtained. On the literal
unique deterministic log, a heavy word already enables
[hash isolation](GLOBAL_MASS.md) if its bucket counts are cheap.
The additional case here is total weight on many valid logs, none
of which has to be heavy, with an arbitrary distribution of bad
answers. Counting cosmetic copies of a guess cannot change its mass.

## 5. What the finite controls saw

[Script](global_stream.py) · [Receipt](global_stream.json).
Run the REPRO command from this directory. This is an algebra audit.
The materialized logs, coefficients, full reference tapes and loop
counts in Python are outside the claimed implementation bound.

* All 3,092 one- and two-segment inputs gave the correct validity
  flag. There were 57,184 ticks and 96,272 returned loan trials.
  The two-bit bank offsets the guess list and is inverted. This
  bookkeeping has a clean implementation of equal or lower cost.
  For the noisy checker, flipping either segment gave an acceptance
  ratio of 3/29 at n=2 and 3, exactly matching the posterior calculation.
* The signed computation agreed with direct integer evaluation on
  5,808 ordered samples from 30 small streams. Two valid stories
  among eight recovered both verdicts despite a wrong raw majority.
  The 33 degree checks through N=257 satisfied (1).
  A forged interval passed without the range check. Two opposite
  residuals in different blocks collided identically without the
  block index. With the index, exactly two of 257 evaluation points
  collided. In the physical spot check, individual probes were
  targeted. A single random probe is not guaranteed to detect a fault.
* An adaptive proposer reads a true initial symbol on first entry,
  retains the last local write while stationary, and guesses an
  independent fair bit on each other return. Its total mass on the
  literal history is exactly 2^(−b), where b counts those returns on
  the true path. At width two, all 4,096 coin words over all 16 inputs
  gave 1,792 valid paths. Four raw verdicts tied or failed. The
  signed calculation identified all 16. The actual oracle determined
  the targets only for comparison.
* Full outputs agreed on all 28 registered and nine fresh cases
  across three families. A targeted first-read fault was detected on
  each. This covered 60,167 ticks and 77,617 head records. The eight
  wrapped tree values used eight fixed positions updated together
  per level. The two tape families used their actual head motions.
  The finite tests used small exact or modular controls and analytic
  collision bounds, without simulating the full large-field search.

| Source | T | Actual b for this proposal | Direct comparison |
| --- | ---: | ---: | --- |
| Balanced S5, w=128 | 16,384 | 16,129 | Store 128 bits and control, or use the [one-head reduction](GLOBAL_CONES.md). |
| Coupled S5, w=64 | 4,096 | 4,479 and 4,464 | Store two 64-bit rows and control. |
| Wrapped tree, height 128 | 128 | 0 | Eight live three-bit symbols already suffice with a constant number of row buffers. |

For example, even assuming b=2 on the width-64 coupled geometry,
the particular rounded label implementation in the receipt would
already spend 1,454 bits on the ballot scale relative to P(N).
The actual loss there is much larger. A direct clean machine wins
these comparisons. Stop this predictor and the positive filter.
The live question is how to generate a distribution with certified
valid mass and a small total description or contraction cost.
