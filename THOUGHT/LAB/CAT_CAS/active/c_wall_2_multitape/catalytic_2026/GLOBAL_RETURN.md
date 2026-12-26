# Can the simulator recover an overwritten tape by using the program itself?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_return
CORE_TARGET: general deterministic multitape workspace and all immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: theoretical compiler and adversarial tests, no metered submission
Research-Gate: diagnostic no speed claim
REPRO: python3 -B -W error global_return.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Joint actions](GLOBAL_ACTION.md) ·
[Prior crossing model](GLOBAL_CROSSINGS.md). Can we synthesize local
forecasts that need work only on the actual incoming row and that may
even overwrite the tape shared with earlier calls? Predict that merging
at most K starting tapes per terminal configuration costs only log K
extra bits of continuation per active level. Seek a uniform construction.
Count descriptions, addresses, trial selection, proof checks, clocks,
arbitrary input rereads, inversion, time and the bank. Compare direct
simulation, identical clean storage and a saved copy per active level.
Any failure on a valid prediction or any damaged return kills the rule.

One proof audit and one finite diagnostic. Check the smallest coupled
core collision first. Exhaust maps from four starts to four terminals
and four-state partial runs with cycles. Compare graph travel against
forward execution. Include a missing reverse, an undersized bound,
a long single-seed run, a constant wrong answer, seed-dependent error,
nontermination and a bad return. Test actual trial selection with nested
access to the same bank on all width-two coupled inputs, four starting
seeds and four steps. Check the entire physical output. Use all three
registered core families on their original fixtures and fresh 11, 19
and 37 with seed 260222. Label any local substitutions separately.

Try to falsify universal small forecasts using ordinary history bits
from a fast multitape source. Allow a different program per input and
overlapping measurements that each can mix every input row. Predict
a product constraint on description and total measurement complexity.
Test all triples of missing-row Boolean maps on three one-bit rows.
Exhaust binary convolution seeds at lengths 4, 8 and 12, compare
direct and packed results on every product word through length 8
and hold out lengths 17, 31, 64 and 127 with seed 260223. Remove
the interaction, collapse the seed and allow sequential rereading.
Stop after the proof and controls. A bound on total measurements is
insufficient for a space obstruction.

## Extension fixed before the main replay

The collision check led to a stronger question. Can one shared family
of reversible shifts cover every starting bank, even if working starts
are scarce and unrelated between levels? Predict an extra a bits of
suspension up to logarithms for density 2^(−a), plus one shared list
description. Seek a version based on the number of reachable terminals
alone for error-free partial routines. Compare a fixed short list, a
list selected on this input, and omitting the shift on return. Exhaust
all nonempty sets through three bank bits. Test adversarial subspaces
and independent sets with seed 260224 at 6, 9 and 12 bits. This adds
one proof check. No model tuning or change to the preceding controls.

## Result

**A caller can borrow a tape, run a destructive program that may loop,
and still get back every original bit.** There is a condition on what
the program leaves distinguishable. For each requested answer, enough
*different terminal configurations* must be reachable with correct
answers. The favorable starting tapes may be unrelated across requests.
A globally checked list of shifts, generated from O(d + log T) bits,
suffices for a d-bit bank. No bank copy must follow each recursive call.

This gives a different sufficient condition for [C-Wall 2](GLOBAL_CONSISTENCY_GOAL.md).
It also separates three questions.

* Returning to the original tape is possible even if only a small
  fraction of starts work. Knowing which shifts will work in advance
  is unnecessary.
* A program for the **actual** incoming row can be discovered by
  exhaustive search. There is no requirement to predict all possible
  incoming rows with one program.
* **Existence is the gap.** No bound below the square root is proved
  for general programs. A fast example below forces many measurements
  even when a measurement can depend on every input row. Serial
  computation can pay for them with very little memory.

The finite checks are in the [receipt](global_return.json). They test
the component arguments and nested recovery. They do not benchmark
a new general solver.

## 1. The precise sufficient condition

Fix a deterministic multitape decider, time T at least input length,
and absorbing halt. Divide the run into N = ceil(T/G) intervals of
at most G steps. Use a binary history containing every time, state,
head address and reachable tape cell, including the initial and final
configurations. This intentionally redundant tableau has poly(T)
indexed coordinates. It need never reside on the work tape. An index,
a source address and a loop over coordinates cost O(log T) bits each.
Use T ≥ 2 and integer parameters bounded by a fixed polynomial in T.

For each interval on **this input** allow one h-bit program for all
its coordinates. A program can reread the source input and make
arbitrarily many one-bit requests to the already established incoming
row. Let it use

* d arbitrary shared bits, possibly changed on each request,
* c private bits at a request, counting all saved state. Include the
  request, its control, addresses and return position here when
  counting the number of request configurations,
* S additional temporary bits while computing between requests.
  Discard them before calling an earlier interval.

Include all uniform decoding and local computation in these budgets.
The input, description, interval and requested coordinate are fixed
within a call. Anything that can vary at a suspension counts. A pure
segment runs from entry or one reply to the next request, a terminal
with a bit, or a nonreporting cycle. Use a fixed universal interpreter
and fixed terminal labels. An uncharged terminal namespace recording
the overwritten history would invalidate the model. The final pure
segment can instead stop at the distinct last reply records and compute
the output there. Those records already fit in d+c+O(1) bits.

**Hypothesis.** For each coordinate, every reporting run of that
program gives the correct bit, and at least 2^(d−a) distinct terminal
records are reached from the 2^d possible starts, 0 ≤ a ≤ d.
Other starts may loop. No return condition on the program. The
hypothesis concerns the true incoming row only. Bad descriptions
in the search have no such promises.

**Conclusion.** Deterministically find a certificate, generate the
final answer and return every borrowed bit. Otherwise report unknown
if the search fails. A reported bit is always correct. Total space is

    M = O(S + d + N(h + c + a + log T)).                       (1)

Time is bounded by 2^O(M) with a fixed machine. This is a space result.
In particular, an interval program that always answers and merges at
most K starts per terminal qualifies with a = ceil(log₂ K). The bound
also allows enormous individual collisions. A program can merge half
the bank into one terminal and keep the other half distinct. Then
a = 1 suffices even if the largest collision requires d−1 bits to index.

If S+d = O~(G^ρ), h+c+a+1 = O~(G^σ), 0 ≤ σ ≤ ρ and ρ+σ < 1,
take G near T^(1/(1+ρ−σ)). The resulting exponent ρ/(1+ρ−σ) is
strictly below 1/2. For example ρ=2/3 and σ=1/6 would give 4/9.
These are sufficient exponents, **not observed costs**.

## 2. Recover exactly one starting tape per reachable terminal

The contour traversal comes from [Lange, McKenzie and Tapp](https://mathweb.ucsd.edu/~sbuss/CourseWeb/Math268_2013W/LMT_ReversibleSpace.pdf).
Counting the starts that have merged during a reversal is already
used in [Fully Characterizing Lossy Catalytic Space, Theorem 10](https://iuuk.mff.cuni.cz/~iwmertz/papers/fmst25.fully_characterizing_lossy_catalytic_space.pdf#page=12).
Here we **stop at the next marker**, accepting fewer starts, then
cover the missed starts simultaneously over the whole computation.
This lets a small number of very large collisions coexist with a
small continuation. The program may also fail to halt on some seeds.

Fix the program, coordinate, input and true earlier answers. Make a
finite directed functional graph. Give each bank start its own source
vertex. A nonterminal has exactly one successor. Count configurations
of a pure segment and turn a timeout into a nonreporting loop. A fixed
bound 2^O(S+d+c+h+log T) suffices. The timer belongs to local scratch.
Bad codes, out-of-range requests and illegal moves have total,
deterministic failure semantics. No timer crosses a recursive call.

Ignore directions while retaining *both* incidences of each edge,
including loops and parallel edges. Add a marked leaf to every start
and every terminal. Put the incidences at each vertex in a fixed cyclic
order. From a leaf arrive at its vertex, take the next incidence,
cross that edge and repeat until the next marked leaf. This is a
permutation on oriented edges, so return to some leaf is guaranteed,
even in a cyclic component. Reverse the trip by using the previous
incidence in place of the next. No path stack is used.

A component containing a reachable terminal is a tree with exactly
one terminal. Following successors from adjacent vertices leads to
the same sink and there is one fewer ordinary edge than vertices.
Its contour visits the marked leaves in one cycle, as can be proved
by removing and reinserting a leaf. Exactly **one** starting marker
precedes the terminal marker. All other starts encounter a start first.
A component containing a directed cycle has no terminal. Thus the
number of successful starts equals the number of reached terminals.
On success retain the answer bit. On either outcome take the inverse
trip. A skipped reverse can change the bank even on a failed attempt.

For the bounded K version one can also continue past up to K−1
other starting markers, saving the number of trips and then undoing
that many. This is the direct counting variant. It works from every
start if all runs halt and no terminal has more than K starts.
A guessed K that is too small can produce a detectable miss.

### Where the bank is when an earlier call starts

Normalize the graph to pure transitions from a start or reply to
a request or terminal. A request has a single edge to a copy of the
same record with the reply bit attached. The bank on that edge is
unchanged. A reply has at most one possible incoming request, whose
presence can be checked by one earlier call. Keep only one request
edge per record and bit answer. A timeout can have its own loop.

Incoming **pure** neighbors can be generated by enumerating possible
records and evaluating the bounded pure function. This can temporarily
require another d bits, which (1) includes once. Order the request
edge last. Finish searching the local incidences and discard both the
enumeration index and the old neighbor before evaluating an oracle
edge. At a reply, the possible request is determined by that reply.
At a request, the outgoing edge needs only the current request.
A constant direction flag suffices to resume. A child sees exactly
the current bank and restores it. Enumerating a d-bit predecessor
*while* a child is live would lose the bound.

Every observation made by a caller must be encoded in its state.
The earlier oracle is a total function with the same answer on
every starting tape. Timing, stray head positions and scratch are
inaccessible to the trial. No random coins, real-valued arithmetic,
or accessible output tape are assumed.

## 3. One short family of translations covers all the missing starts

For the moment fix working programs for all intervals. Write Aᵢ for
the successful starts of the first-marker procedure for coordinate i.
There are L = poly(T) sets, each of density at least 2^(−a) in the
binary d-cube. They may overlap arbitrarily. Seek one list of shifts
such that, for every i and every s, some shift v has s XOR v in Aᵢ.

**First reduce the total number of holes.** For d=0 take only zero.
Otherwise use r = a + ceil(log₂ L) + 2. Choose a binary d by r
matrix P constant on anti-diagonals, with d+r−1 independent bits.
For any nonzero vector w, Pw is uniform. Take the first nonzero
position of w and expose the independent diagonals in reverse row
order. Each coordinate then has a new independent pivot. Hence for
uniform independent s, the 2^r points s XOR Pz are pairwise
independent over the choice of s and P. For a fixed Aᵢ the expected
hit count is at least 2^(r−a), and variance is at most its mean.
The probability of zero hits is at most 2^(a−r). Summing over i
gives a fixed P for which the **sum D of the uncovered densities**
is at most 1/4. If r ≥ d the identity basis alone also suffices.

**Then remove every hole.** Adding a column g to the span replaces
each uncovered set U by U intersect (U XOR g). For uniform g the
expected density is the square of the old density. Even storing
O(log d) such columns would work. Here is a linear-space encoding.

Suppose D ≤ 2^(−m), starting with m=2. Use a distribution of shifts
with absolute expectation of every nonconstant sign character at
most 2^(−m). Expand the indicator of U in the normalized binary
Fourier basis. Its expected overlap with its translate is the sum
of the squared coefficients times those expectations. The constant
contributes density squared. By Parseval all others together contribute
at most 2^(−m) times density. Consequently

    E D_next ≤ D² + 2^(−m) D ≤ 2^(1−2m).

Choose one such shift with this bound and replace m by 2m−1.
When m>d, no uncovered point remains. This argument needs no
independence between coordinates or guesses about real inputs.

For completeness, use the [small-bias powering construction](https://www.cslib.io/cslib-frontier/CslibFrontier/Probability/SmallBias/Powering.html).
Take l=m+ceil(log₂(d+1)) and a binary field of size 2^l. Choose
independent uniform l-bit words x,y. Shift bit j is the binary dot
product of x with the coordinates of y^j, 0 ≤ j < d. Each nonzero
parity tests a nonzero polynomial in y of degree below d. Unless
the polynomial vanishes the dot product is unbiased. There are at
most d−1 roots. Find the first irreducible modulus by trial division
in O(l) space. All operations are finite and exact.

The sum of the seed lengths 2l is O(d + log²(d+1)) = O(d+1), since
m−1 doubles. Include the initial matrix and the total description is
O(d + log T). Index the span by r + O(log(d+1)) = a + O(log T)
bits. Regenerate a shift locally from that index, XOR it into the
bank, perform the trip and its inverse, then regenerate and undo
the shift even on failure. Keep the index across the call. There is
a real price for rare success. If the good set contains exactly
2^(d−a) seeds, a list of fewer than 2^a permutations cannot cover
all starts by counting, even if selected after seeing that set.
This is a list-size bound, not a general lower bound on space.

## 4. Discovery, validation and total cost

Enumerate the O(d+log T)-bit common description and h-bit program
choices in increasing interval order. Neither the favorable sets nor
the witnesses used to prove existence need to be computed directly.
At a coordinate use the first successful shift. Certify each interval
before making it callable.

1. At the outer level enumerate every starting tape and every legal
   coordinate. Reject any missing answer. Verify one deterministic
   predicted history at each seed, always reissuing its queries with
   that seed. Check every starting bit against the verified preceding
   boundary, or the actual initial configuration.
2. Check every transition and every unchanged cell by querying the
   same proposed history. Include head positions, control, writes,
   halting and output. A finite number of read symbols and O(log T)
   address bits suffice to check one coordinate. There is no need to
   hold a time slice. All earlier requests use certified programs.
3. Determinism gives uniqueness on this actual input by induction on
   source steps. Therefore every accepted predictor returns the same
   true answer for every seed, even if the selected shifts differ.
   A lucky subset of plausible transitions is insufficient. Induction
   on intervals now makes every earlier request legitimate, including
   those made when searching backwards through an unreachable branch.
4. Reuse the certified descriptions. Only the outer verifier ever
   enumerates all seeds. Save one backup of the physical bank to
   restore it after testing. The per-query trip itself also restores
   the seed. Each trial is a sandboxed state machine with no access
   to the backup. On exhaustion return unknown with the bank intact.
   If the hypothesis holds, the common list works for one tuple of
   programs. Different successful earlier choices cannot spoil it
   since all expose exactly the same true row and unchanged bank.

There is one shared program string per accepted interval, one shift
description globally, and a stack of depth at most N with c+a+O(log T)
bits per frame. The outer search, arithmetic and predecessor work
need O(S+d+h+c+log T) reusable bits. Count all input scans, sequential
addressing, clearing, inverse trips, verification and rebuilding.
Every loop terminates, including the contour on a bad description.
A repeated full deterministic configuration would loop, giving the
2^O(M) time bound by configuration counting. There is no exponential
timer retained at every level. One 12-bit test has average one round
and a worst start of 4,096 rounds. Cutting it off after the average
would discard a valid execution.

For a decision on an arbitrary input the fallback is [Williams'
general O(√(T log T)) simulation](https://arxiv.org/abs/2502.17779).
That remains the relevant guaranteed space comparator here. Keeping
a separate copy of the entire bank at every level would add Nd
bits. Conversely (1) works unchanged on clean memory by choosing any
fixed initial bank. This gives no separation from clean simulation.
For the one-head balanced case see the [stronger direct bound and
output convention](GLOBAL_CONES.md). A full output tuple retained
at once must still be counted.

## 5. Can overlapping questions make the forecasts universally short?

Here is a test of the information a program must obtain. Unlike the
[two-owner experiment](GLOBAL_CROSSINGS.md), one probe can depend on
**all** the data and the target bits occur in the source history.
There is no externally encoded forecasting question. This section
restricts how data enter the program. In particular, a joint lookup
of an arbitrary function of the data is outside the lower bound.

### Source with a deliberately easy final decision

Fix k ≥ 2. Use k independent n-bit rows X and a public binary string
s of length n+m−1, m = floor(n/4), n ≥ 4. Define

    zᵢ = AND over rows b of X[b,i]
    Yⱼ = XOR over 0 ≤ i < n of s[i+j] zᵢ,    0 ≤ j < m.

A fixed multitape machine can materialize this entire string as actual
read events in G = O(n log²(n+2)) time for fixed k. Form z by parallel
scans of the copied rows. Multiply the reversed z digits by the s
digits in base 2^ceil(log₂(n+1)). Each coefficient is at most n, so
the low bit of digit n−1+j is exactly Yⱼ. The factors have O(n log n)
bits. Use [Harvey and van der Hoeven's multitape multiplication](https://www.texmacs.org/joris/nlogn/nlogn.pdf).
Reformat, rewind and pad to a fixed schedule with a separate clock
tape prepared from n before the data-dependent phase. A nested scan
over n and two logarithmic counters can lay out the padded length
in the stated time. A final fixed sweep reads all Y bits and takes
their parity. Selecting public input strings for a lower bound does
not require the machine to search for them.

For a nonzero output mask v, the n coefficients of the resulting
parity of z form a uniform binary vector for random s, by the same
pivot argument as before. If its weight W is below n/8, then
2^(−W) > 2^(−n/8). Thus

    Pr[W < n/8] ≤ 2^(n/8) (3/4)^n.

Multiplying by 2^m gives less than one, since 2^(3/8)·3/4 < 1.
Fix one s for which every nonempty parity has support at least n/8.
The final parity can be computed by a double loop with O(log n)
bits and arbitrary input revisits. In particular, the witness cannot
give a general lower bound for the final answer.

### A product bound allowing input-specific program choice

A basic sign is a product of k real factors in [−1,1]. Factor b
can be an arbitrary function of everything except row b. Products
of basic signs remain in this class. The sign of an XOR of k
arbitrary missing-row bits is an example. A program can choose a
different probe after each answer and change all the functions at
each step. In particular a probe may involve every row.

For each fixed program and index allow a score in [−1,1] on **all**
inputs, a sum of such products with absolute coefficient mass ≤ 2^q.
A decision tree making at most q probes qualifies. A path indicator
is a product of terms (1±probe)/2 of mass at most one and there are
at most 2^q leaves. Mixtures also qualify. There is no bound on
the computational effort of the factors. A real score whose *sign*
alone is read without charging the decision does not qualify merely
by scaling it down.

Let Fⱼ = (−1)^Yⱼ. For any fixed positive average correlation with F,
allow one out of 2^h program descriptions selected after seeing X.
Then

    (h+1)(q+1) = Ω_k(n)                                      (2)

with a constant also depending on the fixed correlation. Thus even an
input-specific program making just one batch of q derived Boolean
measurements per requested bit has an obstruction if it retains all
q answers and pays h per interval. A bound with h+1 per interval and
q+1 reusable bits would have product Ω(T/polylog T) for a universal
local guarantee at that interval length. This does not require every
partition to contain such an interval.

**Proof.** Use the [generalized inner product discrepancy method](https://yehudayoff.net.technion.ac.il/files/2016/03/book.pdf#page=66).
A nonempty parity on w active columns has correlation with a basic
product at most

    (1−2^(1−k))^(w/2^(k−1)) = 2^(−bₖ w),    bₖ > 0.

To see this, discard the first missing-row factor by Cauchy–Schwarz
over the other rows and duplicate the first row independently inside
the square. Repeat for the first k−1 rows. The remaining product
omits row k. Conditional on the duplicated rows, averaging the last
row gives zero if even one active column has all k−1 differences
nonzero. The probability that no such column occurs is
(1−2^(1−k))^w. Take the 2^(k−1)-th root.

For program u put Zᵤ = average over j of Fⱼ pᵤⱼ for its scores p.
Expand an even power t with replacement. All-even index multiplicities
occur with probability ≤ (t/m)^(t/2) by pairing, and here the bound
on scores controls the integrand. Every other tuple leaves a nonempty
output parity, with product mass ≤ 2^(qt). Hence

    (E maxᵤ |Zᵤ|)^t ≤ 2^h ((t/m)^(t/2) + 2^(qt−bₖ n/8)).

The expectation is over uniform X. Take H=h+1 and t=2H. If the
left base is at least δ>0, taking the H-th root gives
δ² ≤ 4H/m + 2^(1+2q−bₖ n/(8H)). Either H ≥ δ²m/8 or
H(q+1+log₂(1/δ)) ≥ bₖ n/16. This proves (2). Adaptive rereading
within any of the missing-row functions is free in this argument.

### What the measurement bound says about destructive programs

Consider the interval model above **only when all dependence on X
during execution passes through these probes**. The joint h-bit
description can still be selected after seeing X. Public s, coordinate,
bank and control may select any probe. Count R possible request records
and J distinct reached terminals for one coordinate on one input.
Use an X-independent upper bound for R for each fixed program and
index. The normalized graph has R ≤ 2^(d+c). We may use a smaller
count if some records are impossible. There is no upper bound on pure
computation time apart from deterministic termination after clocking.

Starting at all start markers, the forward trips to the next marker
use disjoint oriented incidences. This holds even in components with
cycles because rotation is a permutation and each trip stops at its
first marker. Charge a probe to traverse a request or test the
presence of a request at a potential reply. Each request has two
potential replies. At a request place the outgoing edge last, querying
only on traversal. At a potential reply arrived at by its pure edge,
query once to test the request. On arrival by the request, leave by
the pure edge. There are at most 3R probe calls across all start
trips, including tests at reply vertices that are never reached in
forward execution. Parallel incidences are kept distinct.

For the lower bound alone, visit starts in random order until the
first terminal. Each successful trip runs with probability 1/J,
each unsuccessful trip with probability 1/(J+1). Expected probe
count is at most 3R/J. All successes have the true label by the
hypothesis. At twice the expected upper bound, truncate and score
zero on exhaustion. Averaging over orders yields a bounded score
of correlation at least 1/2. Truncate also on every *other* input
for that program, including those with no successful start. This
is a convex mixture of bounded-depth trees. The random order is
part of a lower-bound argument only. The simulator uses no sampling.

One may even truncate at a common ceiling of 6 E[R/J], averaged over
uniform X and the requested index for the successful description on
each X. Markov's inequality still gives average correlation at least
1/2. Equations (1) and (2) therefore have the following constraint
on this family of programs, since J ≥ 2^(d−a):

    (h+1)(1+E[R/J]) = Ω_k(n),   hence   (h+1) 2^(a+c) = Ω_k(n).  (3)

The bank size cancels. **This forces only a logarithmic contribution
to a+c** when h is small. A normal input address can already pay that
much. A sequence of two probes, one for the first row bit and one for
the product of the remaining bits, followed by one AND suffices per
selected column. XOR into one running bit. No materialized product
row is needed. For the variant with XOR in place of AND one probe
suffices per output. If s is zero, no probes are needed. Even for
the hard s, a program given joint X access in its pure segments can
escape (3). Requiring every measurement answer to stay live would be
an unjustified generalization.

## 6. What ran

From this directory run `python3 -B -W error global_return.py --check`.
The [source](global_return.py) checks the frozen text, its own bytes,
the [unchanged oracle](../moonshot_core/core_wall2_harness.py) and the
complete deterministic receipt. Python uses explicit sets and rows in
the verifier. There is no metered crossing or hardware claim.

| Test | Result | What it tests |
|---|---:|---|
| Four starts, four possible terminals, arbitrary successor per start | 4,096 maps, 16,384 starts | 4,256 nonhalting starts. One successful first-marker trip per reached terminal, 6,780 total. All four-trip answers and returns agreed with forward execution. |
| Deliberate damage | 12,671 changed banks | Skipping the reverse. A one-trip limit also missed 5,348 halting starts before shifts. |
| Explicit request and reply graphs | 4,096 families | At most 11 probes across four starts, including absent-edge checks. Predicted upper bound 12. |
| All nonempty favorable sets for d=1,2,3 | 273 sets, 2,106 returns | Fixed shifts 0 and 1 missed 516 starts. Omitting the final XOR damaged 1,046. |
| One list across 13 sets at each of d=6,9,12 | 32, 64, 64 distinct shifts | Checked every translate. Separate compressed-column test closed quarter-density holes at all three widths, checking every nonzero parity by root count at the first stage. |
| Nested width-two coupled machine | 64/64 complete outputs | All 16 row pairs, four seeds, four steps. Head, both rows and reversal count checked. Maximum nesting four. |
| Wrong programs | 256 refusals each | Loop response, a changed bank, and an incorrect answer only on seed 3. The constant-zero trial was correct on 76 actual read pairs and rejected on 180. |
| Larger rolling implementations | 28 registered and 9 fresh | Local destructive reads and complete output comparison for balanced S5, tall wrapped tree and two-tape S5. These do retain rolling rows. |
| All three one-bit omitted-row tables | 4,096 combinations | Best absolute correlation 6/8 for AND, 8/8 for XOR. |
| Convolution at n=4,8,12 | 15/16, 508/512, 16,146/16,384 keys | Number meeting the distance threshold. Every product word and key at 4 and 8 matched packed arithmetic. All 256 fresh cases through 127 matched the serial method. |

The nested test implements the two-start terminal contour explicitly.
It enumerates proposals for the two reads of each step, regenerates
earlier writes recursively and retains the starting controller per
step. The same two-bit bank is reused. The outer audit counts 224,532
input reads, 63,184 deliveries and 31,592 misses before retry. The
direct four-step machine reads eight symbols per run from its working
tapes. This is a costly correctness test. The loop trial in the nested
menu is a simulated miss. Actual cycles are tested separately in the
exhaustive graph checks. The cover test tries shorter matrices on the
finite sets and checks them explicitly. The additional field test
checks the compression argument separately. The harness does not
implement a universal interpreter or fast integer multiplication on
a physical multitape machine.

## Decision for the persistent goal

Keep (1) as a sufficient condition. Retire universal one-batch
forecasts of the above type. The [previous rank test](GLOBAL_ACTION.md)
required correctness on unrelated rows, while this construction
uses only actual-row consistency. The next material question is
whether a **uniform sequence of requests under independent head
feedback** can keep enough distinct terminal records while allowing
large transient calculations between calls. Count the request state
and the terminal deficit together. An example with a cheap final
answer or an improvement to list length alone cannot resolve it.

The board check included [Compass's missed-triple control](../../../../_refactor/handoffs/COMPASS-20261226031859.md).
It motivated checking every local constraint. No Compass metric is
used as evidence here. The graph index was behind the checkout and
gave no direct suspension match. The [earlier suspension study](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md)
and prior tests were checked in source. Two Astra Max reviews tested
the arguments, including the shared shift compression and the
average R/J bound. This is a written argument with finite checks,
without a mechanized proof or claim of literature priority.

The original frozen SHA-256 was `ccc8e8a851ea698256d8fda03a9c2c4c24ad92f55226a9f246d7fdf1a551b679`.
The Lab gate required a space immediately after `diagnostic`. The sole
change in the frozen section removed the comma after that word. A
full replay reproduced every measurement. The current plan and code
hashes are in the receipt.
