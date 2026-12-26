# Can an unreliable calculation tell a recursive simulator which answer is right?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_votes
CORE_TARGET: general deterministic multitape workspace and all three immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical transfer and exact finite controls, no metered candidate
Research-Gate: diagnostic noisy computation and the cost of blind forecasting
REPRO: python3 -B -W error global_votes.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Return from destructive programs](GLOBAL_RETURN.md)
· [Weak history code](GLOBAL_CORRELATION.md). Drop the requirement that
every report be true. Can a randomized algorithm, with a large temporary
calculation between requests, use a fresh stream of coins and also a
long reusable random word? Require deterministic exact answers and full
bank return including failures. Seek cost additive in the temporary
workspace and the long word, plus the sum of private request sizes,
logarithms of request counts and precision along the active stack.
Verify all candidates on the actual incoming row. Check the precision
theorem at its source and compare direct simulation, clean storage and
keeping a private random word per level.

Try to generate the votes from the actual transition code by running
on virtual rows and using parity to cancel wrong guesses. Predict a
sharp trade between probes before the row is known, bits of early
information and the precision needed for a general sign. Allow
adaptive probes and unlimited late observation of the row. Try to
realize the hard alternatives in the unmodified S5 sweep using a
balanced commutator and fixed length encodings. Show what happens
when the algorithm can inspect the program directly.

One mathematical test. Check the width-two coupled source first.
Exhaust all Boolean functions on at most three bits and all inputs.
Test the terminal estimator on small stochastic programs with dependent
requests, rare votes, rounding and a false zero from insufficient
precision. Include a search for a common set of shifts across all
coordinates, a failed single shift, missing reverse and wrong proposals.
Use every pair of two-bit tapes, four steps and every starting bank
for nested validation. Test all 28 registered trials and fresh sizes
13, 23 and 39, seed 260226, labeling any rolling rows. Try every key
and query at 1, 2 and 4 variables in the physical word and fresh
8 and 16 variable cases with seed 260227. Remove noncommutation.
Test the matched cost expression for all budgets through eight bits.
Stop after this check. A cost imposed by a restricted forecast alone
does not bound ordinary simulation.

## Result

**Wrong answers can cancel. There need not be a single starting
pattern that predicts a correct history.** A sufficient condition for
general simulation is a small, statistically reliable calculation
for each interval. A calculator can make exponentially many random
choices, discard most of its state at each request, and reuse one
large random word throughout. A deterministic verifier finds one
family of shifts for the entire computation. Inside a nested call the
parent's shift merely permutes the child's sum.

This uses [OpenAI's Theorem 1.2 on acceptance probability, with proof on
pp. 96–97](https://github.com/openai/math/blob/main/preprints/Exact-Derandomization-of-Logarithmic-Space-L-equals-RL-equals-BPL-September-23-2026/paper.pdf)
as an external result. The two levels of probability computation,
shared shifts, local certification and limitations below are arguments
for this Lab problem. None is a consequence of a finite replay alone.

**What the test ruled out.** One way to get such votes from every
program is to try virtual inputs, then compensate for wrong guesses
with a parity check. For a general table this can lose one precision
bit per unknown data bit. The problem persists for a particular class
of questions about the Lab's own S5 rule. Inspecting the rule and
reading the actual row escape this cost. The missing theorem is
how to generate a sufficiently strong signal across arbitrary
independently moving heads within the full space budget.

## 1. What this changes for C-Wall 2

There is a useful consequence even without any decomposition into
intervals. Let s ≥ log₂(T+2) be a constructible space bound. To put
every deterministic T-step multitape decision in deterministic
O(s) space, it suffices to give, for each source, a uniform algorithm
with the following guarantees on every input.

* O(s) workspace on every run, including positions, control and any
  random bits retained. It may use fresh independent fair bits.
* Expected time at most 2^O(s) on each input.
* Its probability of a correct binary answer exceeds 1/2 by at least
  2^(−O(s)). It may have errors on both outcomes.

Indeed cap the time at the expected upper bound times four divided
by the promised excess. Markov's inequality loses at most a quarter
of that excess, even if every timeout is a wrong answer. A counter
has O(s) bits. Give a fixed machine the original data on a virtual
input padded to length 2^O(s). The work is logarithmic in padded
length, and the time polynomial in it. Estimate with O(s) bits of
precision as below. Comparison with 1/2 gives the original answer.
Virtual input addresses replace the padding. All random and work
space has been eliminated or counted. An independent borrowed bank
can be left intact. Conversely a deterministic O(s) solution halts
in time 2^O(s) by configuration counting and has success probability
one. This is an equivalence at the level of the **whole target**.

In particular s need only be a fixed power below the square root.
The [Williams baseline](https://arxiv.org/abs/2502.17779) is
O(√(T log T)) for the general problem. No randomized algorithm at
the necessary smaller s has been supplied here. This implication
also explains why a gap that costs order √T bits can be fatal.

### External input and scope

I checked the September 23 preprint, Theorem 1.2, its padding step
and machine assumptions. PDF SHA-256
`15030fab23d31a4d91bd944100a547c3e9eff6da8330a4fb94ea999f071fadfc`.
Its theorem gives a deterministic additive 2^(−q) estimate on a grid
of step 2^(−q−2) for a fixed logarithmic-space machine of worst-case
polynomial time on all coin tapes. On length n it costs
O(log(n+2)+q) bits and poly(n+2)·2^O(q) time. See also the
[Lean scope](https://github.com/openai/math/blob/main/lean/docs/103.md)
and [fixed-precision estimator](https://github.com/openai/math/blob/main/lean/OAI/Computability/Logspace/Equality.lean).
The selected equality of language classes alone would not justify
approximating a probability on an instance with no promise. I use the
quantitative paper result. I did not independently formalize or rebuild it.

Throughout, logarithms are binary. A simulation on a virtual padded
word first checks the promised machine and resource format within fixed
resource caps. Malformed programs, overlong runs and illegal requests
give specified defaults. One universal interpreter is fixed, so the
constant in the external theorem cannot depend on a trial program.
Bounds may be rounded up by fixed constant factors. Lengths and
positions in a virtual string of length 2^k take O(k+1) bits. A
sequential access or reset can cost exponential time and is charged.

## 2. A stronger local target with large disposable workspace

Consider N = ceil(T/G) intervals. Use the redundant, polynomial-size
indexed history of [the preceding study](GLOBAL_RETURN.md#1-the-precise-sufficient-condition).
Include every control state, head, reachable cell, initial and final
row and a latched output. If an interval has an arbitrary starting
row, any of its bits is available through a request to the preceding
interval. Neither row is materialized. The ordinary input is read-only.

Allow one h-bit description per interval, chosen after seeing this
input. It must serve **all** coordinates there. Let z be a uniformly
random d-bit word. A forecast may reread z throughout and use any
number of independent fresh random bits subject to its clock.

* Break a forecast into at most 2^b segments, including the final
  segment. Each nonfinal segment ends in a request for one bit of
  the preceding certified row. Its state at this point fits in c bits
  in addition to the read-only tag z, the fixed description, position
  of the requested history bit and public parameters. Charge request
  address, saved registers, data-dependent control and all other
  varying state. Charge the segment index separately in b.
* A segment may use S additional disposable bits and up to
  2^O(S+d+h+c+b+log T) time. It starts at entry or on receipt of the
  previous reply. It may reread the public input. A new observation
  of the incoming row always starts a new segment. No hidden clock,
  coin position or shared random state can survive a request. Use a
  finite universal description and count any preprocessing.
* With the true earlier answers, for each requested history bit the
  probability that the forecast is correct, **averaged over z and
  the fresh coins**, must be at least (1+γ)/2, γ=2^(−a), a≥0.
  There is no requirement that any particular z or coin tape work.
  The same z can give confidently wrong answers on some coordinates.

A deterministic simulation can find the answer and restore every
incoming d-bit tape in

    M = O(S + d + N(h + c + b + a + log(T+2))) bits.             (1)

Allow polynomially bounded resource parameters in T. On failure of
the promise the search may return unknown, never an unchecked answer.
The bound includes the search through false proposals. Expected
segment count ≤ 2^b instead of a cap also works up to constants.
Truncate at 2^(b+a+4), which by Markov decreases signed advantage by
at most γ/8. Round the guaranteed gap down by a factor of two.

For S+d = O~(G^ρ) and h+c+b+a+1 = O~(G^σ), 0 ≤ σ ≤ ρ,
take G near T^(1/(1+ρ−σ)). Equation (1) gives exponent ρ/(1+ρ−σ).
The required strict inequality is ρ+σ < 1. This permits an interval
to use more than square-root transient space if its suspended cost
is sufficiently small. Repeating a private d-bit copy at every level
would instead add Nd. A deterministic controller with a fixed clock
is a special case. A long read-only tag here has a different interface
from a destructively updated bank. Section 5 covers the latter separately.

## 3. Derandomize the gaps between requests first

The danger is to run a single large probability estimator and then
suspend it while it obtains an earlier tape bit. Its whole S or d
could then survive at every level. Use two different virtual inputs.

**Inner computation.** For a fixed z, coordinate, time, entry or
request record and hypothetical reply, a segment has an output
distribution on at most D = 2^(c+2) labels. Include both verdicts
and a default. For each label separately simulate on fresh coins
and accept if that label is the result. The cap and padding above
give a deterministic probability estimate in
O(S+d+h+c+b+u+log T) bits, with additive error 2^(−u).
This calculation cannot call an earlier interval. The hypothetical
reply is supplied as one bit. It sees neither the row nor any
unverified data from it.

For each probability subtract 2^(−u) from its estimate and clip at
zero. This underestimates by at most 2^(1−u). Assign leftover mass
to rejection. Use the grid denominator 2^(u+2), with

    u = c + b + a + 9.

No negative mass or row sum above one is possible. Each rounding
changes the distribution in total variation by at most D·2^(1−u).
Across 2^b adaptively chosen segments the probability error is at
most 2^b D·2^(1−u) ≤ γ/64. Couple the next labels until the first
disagreement. On agreement the next request has the same true reply.
This is why per-segment precision has to include b.

**Outer computation.** Its virtual read-only input contains the bits
of the rounded transition rows for *both* possible replies, and,
in a separate region, the incoming tape bits. Rows are indexed
by segment number and small request state. The outer randomized
machine samples the next label from a row by one uniform dyadic
integer and a scan of cumulative integer counts. It queries an
incoming bit only after the row lookup is finished. Terminal states
are absorbing. It can flag malformed rows on arbitrary virtual inputs.
Its simulated time is polynomial in a padded length 2^O(c+b+a+log T)
and it uses logarithmic space in that length. There is no d-bit
coordinate or program table inside this outer machine. Those are
fixed by the provider of its virtual input.

Apply the probability theorem again with q=a+6. This gives a
deterministic dyadic estimate of the true acceptance probability
for this tag with total error at most γ/32. When this estimator
asks for a bit of its virtual input there are two disjoint cases.
A table bit invokes the inner calculation, which returns and
releases all its scratch. An incoming symbol invokes an earlier
certified program while only O(c+b+a+log T) bits of the outer
estimator are live. This holds on hypothetical requests made by
the estimator as well as on requests along a true run. Restricting
the bound to the most probable path would not suffice.

## 4. One reversible shift family for the entire recursion

Let L be the total number of queried history coordinates, at most
poly(T). Fix one hypothetical tuple of good programs. For coordinate
i define fᵢ(z) as twice the true acceptance probability at z minus
one. It lies in [−1,1]. Its mean has the correct sign and magnitude
at least γ. None of these functions is given to the search.

Choose r = 2a + ceil(log₂ L) + 5. Take a binary d by r matrix P
constant on anti-diagonals, specified by d+r−1 independent bits, and
an independent uniform d-bit origin s. When d=0 just use the empty
tag. For distinct r-bit indices j,k the points s XOR Pj and s XOR Pk
are pairwise independent and uniform. Indeed P(j XOR k) is uniform
by the first-nonzero-column pivot in each row, exposing diagonals in
reverse order. Conditional on P the independent origin makes the
first point uniform. The two points need not be distinct on each draw.

For a fixed i the average of fᵢ over these 2^r points has variance
at most 2^(−r). The probability of deviation at least γ/2 is at
most 4·2^(−r)/γ². Sum over all L coordinates. The total is at most
1/8. Hence one choice works simultaneously. For r≥d simply enumerate
the cube with the identity matrix and r=d. Repeated points otherwise
retain their multiplicity. The use of estimated probabilities adds
at most γ/16 error to the signed average, leaving the right sign.

**The crucial property during actual recursion** is exact reindexing.
For a current bank t, XOR Pj into it before evaluating the j-th term.
Keep j and the dyadic sum, then XOR Pj again. A request made by the
parent while its tag is live enters the child at t XOR Pj. The child
uses the same matrix, so its tags are

    t XOR Pj XOR Pk = t XOR P(j XOR k).

As k runs through the whole index set this is exactly a permutation
of the summands at t. Even rank-deficient matrices work for this
identity. Each probability estimate is a deterministic function of
its own tag, description, coordinate and earlier answers, with
freshly reset scratch. Sum at the common integer denominator first
and break ties deterministically. Keeping only rounded running
averages could break the identity. The counter and total use
O(r+a+1) bits. Generate one column bit at a time from P.
Neither a copy of t nor a prefix of all earlier tags survives.

**Certification.** Starting from the actual arbitrary tape τ,
enumerate P and all d-bit offsets e, translating once by e at the
root so that s=τ XOR e ranges over every origin. Enumerate the
programs, one description per interval. Check the predicted indexed
history in time order against the actual incoming row. Check every
head, symbol, unchanged cell, time transition and decision. Reread
a prediction instead of keeping a row. A fixed number of addresses
and local symbols suffice for each check. The previous paragraph
proves by induction that a certified earlier program gives the same
reply for every starting tag in the selected coset. Even an incorrect
next trial thus sees a well-defined earlier row. The machine is
deterministic, so a fully passing local history is unique. It can
now be called as a child while any ancestor shift is active. Undo
the root translation on both failure and success.

One certified coset suffices for a run. Starting from another external
tape simply changes the available offset names. There is no promise
about tags outside the coset inside a run, and no fresh randomness
in the actual simulator. A child allowed to overwrite its bank
arbitrarily before a call could leave the coset. The proof just
given would fail for that policy.

**Cost.** P and e cost O(d+a+log T) bits once. The current bank,
descriptions, interpreter, input movement, precision, table generation,
verification, partial sums and stack give (1). Naive enumeration
costs up to 2^O(d+r+Nh) trial tuples. Each level uses 2^r tag
evaluations per coordinate. The outer estimator can take
2^O(c+b+a+log T) work per tag, excluding the charges for its input.
A local virtual input calculation costs up to
2^O(S+d+h+c+b+a+log T), and an earlier request can run the entire
child calculation again. All loops are capped or over finite sets.
A deterministic machine with these M live bits, counting its heads
and all accessible data, cannot revisit a full configuration before
halting. Thus a conservative full time bound is 2^O(M). Brute force
can be very slow. The same bound holds with clean storage for the
current tag. There is no catalytic speed or space separation here.

## 5. A second consequence for programs that destroy their tape

The [last study](GLOBAL_RETURN.md#2-recover-exactly-one-starting-tape-per-reachable-terminal)
required every reporting run to be correct. For a deterministic,
possibly nonhalting program with full d-bit destructive access at
requests, replace that condition by

    # distinct reached correct terminals
      − # distinct reached wrong terminals  ≥  2^(d−a).            (2)

Keep the same configuration and terminal-label accounting. No
randomized transition is assumed in this version.

The reversible walk to the next marker gives one vote for each
reachable terminal and a zero for every miss, then reverses, exactly
as in the previous proof. Its signed mean therefore satisfies the
gap hypothesis. Counting *runs* could give the opposite conclusion.
For eight starts let three reach three distinct correct terminals
and let five merge into one wrong terminal. The raw vote is −2.
The vote by reached terminals is +2. Interchanging which side
merges defeats a rule based on the number of starts alone.

The tags used by this walk at earlier calls need not be in the
parent's coset. Apply the pairwise-independent argument with a
uniform random origin. Fix one P for which at most 1/8 of origins
have any bad coordinate. The [covering construction in §3](GLOBAL_RETURN.md#3-one-short-family-of-translations-covers-all-the-missing-starts)
gives O(log(d+1)) additional columns described in O(d+1) bits whose
span takes every incoming bank to a good origin. For clarity, if the
uncovered density is ≤2^(−m), adding a shift with every nonconstant
character bias ≤2^(−m) reduces the expected density to at most
2^(1−2m) by Parseval. Some shift attains this. Iterate m←2m−1
from m=2 to m>d. The field powering seeds in that construction
have total length O(d+1). Enumerate their descriptions once.

At **each** call search the additional shifts. Check a proposed
interval history at that shift by summing over the entire P-list
per bit, then verifying against the certified prefix. Undo the shift
on a miss or after extracting the requested bit. Before declaring
an interval callable, the outer verifier tests it on *every* initial
bank. This outer pass alone needs a d-bit counter and one backup.
Earlier calls already return the same verified answer at every
bank, so even a bad trial cannot change the graph being traversed.
The good tuple guarantees discovery. Accounting is (1) with b=0
since the deterministic contour needs no retained clock. This
consequence does not use the external probability estimator. It
does not permit arbitrary stochastic changes of the shared bank.

## 6. A generator that needs no supplied predictions

For one output bit let F(V) be the sign of the source computation on
a virtual m-bit input V, with zero represented by +1. Draw V uniformly.
Obtain F(V) from the actual transition rule. After this calculation
discard its workspace. Read the real X and flip the sign according to
the parity of A AND (V XOR X), with A an independent uniform mask.
The mask can be drawn one bit at a time. Given V, averaging the sign
over A gives zero unless X=V. Therefore

    E vote = 2^(−m) F(X).

No advice, prior history or correct label is used to generate this
vote. The signal is real and the precision cost can be ruinous.
For the m bits used directly, V is m bits too. Averaging this version
alone would give no reason to improve upon simply keeping X.

To force actual errors even in the **conditional mean** of one tag,
choose mask bits independently with probability (1−λ)/2 of one,
0<λ<1. Averaging now gives F(V) λ^distance(V,X). A fixed tag then
has the same sign on every X. Averaging *over tags* gives the correct
sign for every Boolean function if (1+λ)^m<2. The exact worst signed
margin is

    2^(−m) (2−(1+λ)^m).

The matching worst case has every other label opposite to F(X).
The small transition tests use this variant. It distinguishes
cancellation from seeking one perfect set of guesses.

### How much does any blind method lose?

Let a trial generator access an unknown sign table F only through
Q scalar evaluations at virtual rows. They may be adaptive. During
that phase it receives at most l bits about X, even jointly chosen
functions of X, including any early advice about X. Each hint can
depend on the previous transcript, but there is no independent view
of F. After the final trial it may see *all* of X, keep all answers,
reread and compute without limit. It must produce a bounded score
in [−1,1] with expected signed margin at least γ on every F,X. This
is a limit on generating a score before certification. It does not
apply to unrestricted program inspection or a description that
already knows the answer.

Compare the everywhere-positive table with the one negative only
at X. Couple all coins. Until X is queried, all observations under
the two tables agree, including any adaptive requests for hints.
Even with perfect late processing the two scores can differ by at
most twice the probability of such a hit in expectation. Correct
margins require a difference of at least 2γ. On the positive table,
fix the coins. At most 2^l possible binary hint transcripts suffice
(pad shorter ones). Each visits at most Q points, so averaging over
uniform X and then over coins shows

    γ ≤ min(1, Q·2^(l−m)).                                     (3)

The same proof works for one positive amid negatives. For Q=2^j
and j+l≤m this is sharp. Learn the first l bits, guess the next
m−l−j uniformly, and try every j-bit suffix. Once X arrives use the
one matching value if present, otherwise report zero or flip a fair
coin. This last construction may retain a large table. It matches
the information bound without promising a small working set.

The restriction includes arbitrary adaptive trials and arbitrary
memory after they finish. It excludes a request for another F value
after learning X. It also excludes training a different program with
knowledge of the hidden table. A *useful* method should exploit
either the actual program or continuing access as the data arrive.
Equation (3) cannot rule out such a method.

## 7. The hard alternatives occur in the physical S5 rule

The [Lab's unchanged group and forward sweep](../moonshot_core/core_wall2_harness.py#L147)
can implement those two tables with just one selected head bit. This
is the balanced commutator construction behind
[Barrington's theorem](https://homes.cs.washington.edu/~anuprao/pubs/CSE531sp22/chapter2.pdf),
verified here on the actual generators and binary encodings.

Let m be a power of two. Fix an m-bit key k and an enable flag.
The m variables X arrive in fixed physical slots. Other slots are
constants encoding k and the flag. Set τ to the left zero generator
(index 33, of order five). The program multiplies the head by τ
exactly when enabled and X=k, and by the identity otherwise.
The low bit of the final head distinguishes the cases.

1. Enumerate products of exactly 13 left generators. All 120 group
   elements occur, including the identity. For each of the 24
   five-cycles g the table yields two five-cycles A,B with
   A B A⁻¹ B⁻¹ = g. Every five-cycle is conjugate to τ.
2. For a single bit build C τ^X C⁻¹ D using four 13-symbol words.
   For key bit one, C sends τ to g and D is identity. For key bit
   zero, C sends τ to g⁻¹ and D is g. This gives g precisely on a
   match. Only the second word depends on X. The positions and
   encoding of X are independent of the key and flag.
3. For a conjunction target g, recursively request A and B on the
   two halves, then A⁻¹ and B⁻¹ on those halves. A mismatch in
   either half leaves identity. Both matches give g. This needs
   52m² binary symbols. A final commutator with the constant
   enable word gives τ on a full match when enabled. Use the
   identity for the disabled constant. Total width W = 104m²+26.
   Using A instead of B for the enable word makes both factors
   commute and kills the positive signal.

The ordinary left step writes a new symbol but never rereads that
position in this sweep. All writes still occur. The virtual-row
interface reveals **only the final bit**, never the other output
cells, command words or hidden key. This is a single sweep of the
actual kernel, not the entire W-sweep registered task. The short
source horizon is G=W. If a=log₂(1/γ), (3) forces

    l + log₂ Q + a ≥ m = Θ(√G).

In particular a blind strategy with o(√G) bits of early information,
o(√G) precision cost and at most 2^o(√G) virtual evaluations cannot
guarantee that margin. This conclusion concerns a *per-run* bound
on trials. The number of trials is time, not simultaneous space.

The direct escape is exact. Read the actual binary word once and
keep the seven-bit head, or generate each symbol by traversing the
balanced construction with O(log m) control. The general simulator
can inspect the whole public source, so the blind assumption is a
substantive restriction. Requiring the entire emitted tape would
change the output budget. No new general lower bound follows.

## 8. Evidence and stopping decision

In this directory run `python3 -B -W error global_votes.py --check`.
The [program](global_votes.py) compares all results and the frozen,
source and oracle digests with the [receipt](global_votes.json).
These are exact finite tests, not an implementation of OpenAI's
derandomizer or a metered submission.

| Check | Result |
|---|---|
| Width-two physical head, four steps, all 16 inputs | Uniform virtual rows and masks gave the correct sign with margin 1/16 in every case. |
| Every Boolean function on 1, 2 and 3 bits | 2,120 input/function pairs, 132,128 mask evaluations. The minimum margins for λ=1/(4m) were 3/8, 47/256 and 1259/13824. |
| Eight random segments with data-dependent addresses | Forward and backward exact rational probabilities agreed on all 16 rows. The worst loss under one-sided rounding was below 3/16,384. A separate 1/4,096 excess vanished on an eight-bit grid and survived on a sixteen-bit grid. |
| Nested coupled S5, both two-bit rows, four steps | 128/128 runs matched final head, both rows and reversal count. All eight starting banks were returned per input. Depth reached four. |
| Removing the vote or its inverse | 15/16 inputs had no single tag consistent throughout. Omitting the final nonzero undo damaged every one of 128 banks in the isolated control. |
| Larger local substitutions | All 28 registered and nine fresh outputs agreed. 63,534 local votes, 436,482 virtual evaluations. |
| Sharp block-list policy | 164 budgets and 18,942 input/budget cases through eight bits matched (3). |
| Physical binary words | 1,116 oracle sweeps. All key/data pairs at 1, 2 and 4 bits plus 48 pairs each at 8 and 16. Enabling gave 70 positives. Both controls gave none. |

The nested implementation bundles the predicted reads, writes, next
controller and counter for one event. It predicts from virtual read
pairs using λ=1/4. Fresh parity coins are integrated exactly by the
distance formula and independently checked by enumerating their
masks. At time i the guess is the two low tag bits XOR a replicated
high bit XOR (i mod 4). One bank has three bits. Try the two-column
matrices with columns (p, p shifted right by one) for p=0,1,4.
These enumerate respectively a single tag with repetition, two tags,
and a set mapping to all four possible pairs. The same matrix is
used at all four steps. A parent shifts its bank *before* recursively
recovering the actual reads to weight the vote. It recomputes earlier
writes from certified controllers and last-writer locations. Verify
every proposed event, retry on failure, and demand the original
bank after every top-level request and test. The accepted counts were 2, 10 and 116.
The audit made 229,788 input reads and 129,520 trial evaluations.
The direct four-step machine uses eight working-tape reads per run.
This implementation retains prior controllers and small ballot lists.
It claims no speedup. The larger replay retains rolling rows and
applies the vote just at each local operation.

The board's [interrupted return study](../../../../_refactor/handoffs/COMPASS-20261226033933.md)
and [precision follow-up](../../../../_refactor/handoffs/PRIMONSWARM-20261226034950.md)
are motivations to keep the same estimator in both directions and
check rounding independently. Neither supplies evidence for (1).
The graph snapshot was one revision behind at intake and returned
no direct match for catalytic simulation. The previous proof and
oracle were checked directly, including a fresh receipt replay.
For background on errors in returning the physical tape see
[Understanding Robust Catalytic Computing](https://arxiv.org/abs/2605.09648).
The errors allowed here are errors of the **prediction**. The
external tape must always return exactly.

**Keep the general goal open.** Retire blind virtual-row prediction
as a universal strategy. The useful target is now an adaptive
procedure that uses the transition rule while it learns the true
row. It can err on individual runs. What matters is whether it
keeps a sufficient signed margin with a small request record,
a small logarithm of request count and fully charged transient
space. A better estimator of the same exponentially weak blind
signal would not remove the bound.
