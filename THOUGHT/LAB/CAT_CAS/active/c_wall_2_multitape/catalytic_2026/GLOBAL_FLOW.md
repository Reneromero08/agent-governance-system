# Can a scan make mistakes while the answer stays exact?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_flow
CORE_TARGET: deterministic multitape simulation and the balanced S5 observable
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional proof algorithm and sharp controls, no full-core solver
Research-Gate: diagnostic whole-row verification and exact seed accounting
REPRO: python3 -B global_flow.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Exact scans](GLOBAL_JOINT.md) ·
[CatOS 4.42](../../../../_refactor/handoffs/CATOS-20261225112310.md).
Test whether exact restoration lets global consistency tolerate some
lost implications when verifying a final observable. Count every
violation, without access to the true path. Seek a uniform discovery
procedure that does not retain a long counter, actual sampled seed,
row or scan list. Include all borrowed and clean cells, precision,
generator cost, movement and pending calls. Compare a direct clean
computation and the same proof rule with no errors.

Predict a strict threshold of one lost path per distinct seed on
average, provided the source returns every seed and gives a common
bit. Try to break it with merged histories, seed-dependent output,
equality at threshold and a seed-independent dummy extension. Test
whether a reversible comparison on two separated n-bit halves forces
a linear exact one-pass scanner at a designated cut while a counted
proof can cross it with a constant-size flag. Require a direct escape
and disclose if cancellation makes the source easy.

One bounded proof test. Exhaust both clean verdicts and all seeds
at n=1 through 6, reserve 7 and 8 as fresh checks. Replay exact and
rounded proof search on the small cases. Independently audit the
arithmetic and the communication obstruction. For the unchanged
S5 core, reproduce the board's sampled character maximum at width
16, then exhaust all 65,536 inputs there. Compare the best possible
functions of the same midpoint summaries and of the full head plus
tape parity, including all three registered targets. Check why a
sample correlation cannot certify every input. Stop after these
checks. No tuning of features, thresholds or widths.

## Verdict

**Restoration gives a rigorous allowance for faulty implications.**
Fix the input. Let D=2^d be the number of legal starting patterns
on d borrowed bits. Suppose the source is deterministic, returns
each pattern exactly and gives the same verdict from every start.
A sequence of whole-row tests can certify that verdict even if the
tests fail to propagate perfectly. Count all lost implications
through time, including those on unreachable rows. **A total below
D is sufficient.** Equality can give the wrong answer.

This concerns approximate *verification*. Answers and tape return
are still exact for every initial pattern. No random seed selection
or measurement is required. The [previous search](GLOBAL_JOINT.md)
required zero loss per implication. Here, a single bit crossing
a midpoint can suffice where an exact one-pass assertion at the
very same midpoint requires n bits. There is also a sharp limit
on that saving for dense nonlinear predicates.

The search below costs O(s log T) total space and 2^O(s log T)
time for s-bit scan descriptions and states, with a factor-two
gap between guaranteed discovery and rejection. This is a
conditional sufficient bound, with no proof that all T-step
machines admit such scans. The [persistent goal](GLOBAL_CONSISTENCY_GOAL.md)
remains active. The fast control example has a cheaper clean solution.

## 1 · Why counting works

Use a time-layered graph of complete configurations for a fixed
read-only input x. Pad early halts by waiting, retaining the answer
and final tape. No global reversibility assumption is needed here.
Each vertex y at layer i has its unique successor F_i(y). Include
control, clean and dirty cells and all heads. Use a single canonical
encoding per vertex. There are D legal starts I. All initial
conditions except the d arbitrary borrowed bits are fixed.

Let B_b be the set of terminal configurations reporting b. A
candidate sequence P_i consists of sets of configurations. Fix
P_0=I and P_T=B_b. For each step charge

    c_i = # { y in P_i | F_i(y) outside P_(i+1) },
    C   = sum c_i.

Every actual start yields a path. Two distinct starting tapes
cannot meet at a common vertex of the same layer. Otherwise their
identical deterministic continuations would have to return two
different tapes. This argument still holds with data-dependent
control, stopping times and arbitrary read-only input rereads.
A path ending with the wrong verdict must have a first exit from
these sets. These exits use distinct time-indexed edges. Hence

    number of starting tapes with verdict different from b ≤ C.

If C<D, at least one trajectory has verdict b. The common-verdict
hypothesis then gives b on **every** start. This claim requires
a separate proof of the hypotheses for the source. Finding a low
cost cannot certify either hypothesis by itself.

With unrestricted sets the minimum actually equals the number of
wrong starts. At intermediate times use exactly the image of I
and allow exits only at the last step. Thus this is an exact
variational characterization. Such images can conceal the entire
computation. The content of a small-space claim is in the cost of
describing, discovering and counting the sets.

**Controls.** Four starts can merge into one vertex after erasing
the bank. Losing its single outgoing edge then conceals four failures.
If the bank is restored but the four answers are 0,0,0,1, loss one
cannot certify uniform correctness. With no borrowed bits D=1,
integer loss below one is zero. Duplicating every edge on untouched
dummy cells and using the same predicates simply multiplies C and D
by the same factor. Even allowing predicates to inspect the dummy
cells, a passing proof contains a fixed dummy slice with zero loss,
by averaging. Its slice label could require d bits and must be
charged if used as advice. No automatic advantage for general
computations follows from appending a bank.

## 2 · Deterministic discovery including precision

Assume T≥2 and a uniformly available time and row bound, with
the costs of obtaining them charged. The standard fixed-tape
encoding uses polynomial-length rows of a fixed alphabet. A
finite-state relation on two synchronized rows checks a machine
step. Enumerate the old control and scanned tuple, verify each
head, read and write and compare flags with one-position delays.
Include the original input by generating its letters when needed.
At most O(T) physical movement per such access is sufficient.
Every valid pair needs **one** accepting verification path. This
is achieved by deterministic checks, or by guessing only uniquely
forced values and verifying them. In particular, arbitrary accepting
multiplicity must not be mistaken for an exact count.

At each boundary allow one deterministic scanner on the entire
configuration. Its program, parameters, persistent state, scratch,
addresses, counters and input-head position fit s≥log₂ T bits
up to fixed factors. It may read the actual input repeatedly.
The hypothetical row passes once in either prescribed direction.
Bound an interpreted step by its work cells and a configuration
clock of 2^O(s) steps. Define a default on malformed descriptions,
overruns or nontermination, using private simulated work only.
All proposed scanners are total, even during rejected searches.
Account for endpoint scanners too. D need only be represented by
its exponent d.

**Count one edge.** Use the [joint scan product](GLOBAL_JOINT.md)
to check P_i, the machine transition and the complement of P_(i+1).
At a spatial cut, keep the two scanner states, finite step verifier,
boundary symbols and control guesses. Check a reverse scanner by
testing its step from right to left, including its initial state
at the right boundary. Count accepting paths in this implicit
position-layered graph. Each valid predecessor word contributes
exactly one, since the successor and both computations are unique.
Use labelled transitions or their multiplicities when different
letters have the same endpoints. Bisection over positions sums,
over every middle vertex, the product of the two subcounts. The
labels cost O(s) bits. A full row is never retained.

**Search the sequence.** In the time-layered graph put all scanner
descriptions at each intermediate time, with edge weights from the
previous paragraph. Fix input and terminal predicates at the two
ends. Bisect the time interval and minimize, over all middle
descriptions, the sum of the two subcosts. Evaluate both candidate
verdicts. No stored scanner list, path advice or supplied minimum.
The sensor program may change from step to step. The comparison
budget counts the generator itself.

**Avoid a hidden d-bit counter.** Store zero exactly. For a
positive count use an integer exponent and p leading binary digits,
rounding every sum and product upward to the next representable
value. Minima merely select a value. Alignment for addition uses
the leading digits plus a bit for a discarded nonzero tail. Products
need 2p mantissa bits before rounding. Each operation on nonnegative
inputs overestimates by at most a factor 1+2^(1−p) relative to the
operation on its stored arguments. No cancellation is used.

For clarity, let L be the maximum polynomial row length, pad the
position graph with unique start/end vertices, and use at most
2^a middle labels per split for a=O(s). Balance the sum over
these labels by a binary tree of depth a. **Storing this entire
sum stack would cost extra.** Instead use a sequential sum over
at most 2^a terms, with p increased by a bits. Its error exponent
in units of 1+2^(1−p) is at most the larger incoming exponent plus
2^a. A product adds the two exponents and one. For a graph of
length L+2, an upper bound by induction over the split tree is
(L+2)(2^(a+1)+2), including endpoint and letter sums if a is
large enough to cover the fixed alphabet. A time addition increases
the maximum exponent by one and taking a minimum adds none.
Use the conservative bound

    K = (L+2)(2^(a+1)+2) + T + 2,
    p = a + ceil(log₂(L+T+4)) + 6.

Then (1+2^(1−p))^K < 2. Exponents for the counts themselves
need only logarithmically many bits in the maximum path description
length O((L+2)(a+1)+log T). The mantissa, alignment and all
indices at one frame fit O(s) bits. Induction gives, for each
verdict, true minimum ≤ computed minimum ≤ twice the true minimum,
with strict upper factor for a positive minimum. Testing the
computed value **strictly below D** is always sound. A true cost
≤ D/2 always passes. A value in between can leave the algorithm
inconclusive. No exact threshold comparison with discarded digits
is assumed.

The two nested bisections each have O(log T) depth. A count is
called at a time-search leaf so the stacks add. Enumeration costs
2^O(s) per level, including the machine and scanner checks, public
input access and resets. Total O(s log T) bits, 2^O(s log T)
time. For a fixed number of extra full passes include all their
states in s and match the turn boundaries. The general simulator
needs a source encoding and a sound uniform small-s guarantee.
If there is no passing verdict we report failure. All counts are
classical. The verifier uses no live external dirty region and
therefore returns every external tape unchanged. An implementation
that materializes the d-bit source bank must separately count all d
bits. They are not a free resource.

## 3 · A real separation between the two kinds of proof

There are two n-bit borrowed words u,v in consecutive regions and
one clean flag initially zero. Public bits a,b specify two updates.
Interleave u and v by adjacent swaps, XOR the flag with a and
[u=v], then undo the swaps. Repeat with b. The interleaved
comparison is a finite-state row relation. Keep one unmatched bit
and a mismatch flag when checking the relation. It is a bijection
on whole rows. Intermediate scans within that check are not extra
proof boundaries. There are 2n(n−1)+2 named stages, including every
swap. The swap schedule uses O(log n) counters. Physically carrying
out the comparison uses a full traversal with constant local state
and head tracking. Even returning to a fixed origin per swap costs
at most O(n³) movement. The source carries 2n dirty bits, the flag,
control and O(log n) indices, and restores both words on every input.

The answer is a XOR b because the two identical equality tests
cancel. Direct simplification wins using constant data space. This
example tests a change to proof power on a fixed computation. It
cannot demonstrate a speed advantage over that direct algorithm.

**Exact requirement.** There are 2D possible rows and D starts,
where D=2^(2n). Every stage permutes the rows. With zero lost
edges a transported set can only grow. It starts and ends with D
members for the correct verdict, so at every cut it must be exactly
the image of the starting set. At the middle after deinterleaving,
membership is

    flag = a XOR [u=v].

At fixed flag a XOR 1 this is equality. After reading u a one-way
scanner must distinguish all 2^n prefixes. For two different prefixes
append the first prefix as suffix. One answer is true and the other
false. Reverse scanning gives the same lower bound. Thus even with
a position-dependent transition table an exact scanner needs at
least n bits here. A free generating program cannot erase that
requirement. This bound concerns the actual row order and the one
continuing scan, without extra side facts.

**Counted escape.** Retain only the predicted flag. XOR a and b
at their respective stages and ignore the equality corrections.
Each comparison loses exactly 2^n accepted predecessor words.
The swaps lose none. The total is 2^(n+1), below D for n≥2
and at most D/2 there. Both comparisons are nonlinear for n≥2.
The proof ignores a real error and pays for it twice, even though
the source eventually cancels it. At n=1 the cost equals D, as
does the best wrong verdict. Allowing equality would be unsound.
The scanner needs constant data state and O(log n) bits including
generation. The implicit simulator's O(log² n) bound counts the
search. Its actual dirty use is zero. Running the source directly
without simplifying it would still require its full 2n-bit bank.

**Boundary on dense nonlinear updates.** For any bijective sequence
let A_i be the true image of the initial set. When the verdict is
correct and the terminal set has exactly D elements, A_T=B_b.
At each time

    |A_i symmetric difference P_i| ≤ C.

Missing true states require earlier exits. Extra states have
distinct continuations ending outside B_b, requiring later exits.
The two charges are disjoint in time. Conversely, summing these
symmetric differences over all layers bounds the lost-edge cost
from above. Each lost edge either starts at an extra state or ends
at a missing one. A spurious extra start and a missing endpoint
cannot both be needed for the same charge.

For example replace both equality gates by the parity of pairwise
products. The source still returns its bank and the same answer.
A proof of cost ≤ D/2 now has midpoint error ≤1/4 over all 2D
states. Fix the better of the two flag values. This gives absolute
correlation at least 1/2 with the binary inner product sign.
The [rectangle calculation](GLOBAL_CROSSINGS.md) bounds that
correlation by 2^(c−n/2) for c communicated bits. A p-pass scan
of the separated halves with s bits supplies c=O(ps+1). Hence
ps=Ω(n) even with this allowance. This is a mathematical control,
not a second fitted experiment. It applies to the stated margin.
An arbitrarily small positive advantage need not satisfy it.
Unrestricted rereads of the hypothetical row and a direct
algebraic simplification remain outside the lower bound.

## 4 · Board replay on actual S5

The board's generated feed lagged recent handoffs. The graph
identified the [joint study](GLOBAL_JOINT.md) and
[global readout](PHASE_CANCELLATION.md). We opened the newer
[CatOS report](../../../../_refactor/handoffs/CATOS-20261225112310.md),
its [measurement code](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_cross_lab_suite.py)
and [receipt](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_cross_lab_results.json)
directly. The companion [FormalGen control](../../../../FORMALGEN/formalgen/abc_bridge.py)
records no unrestricted crossing. The [tensor bridge](TENSOR_WORKSPACE.md)
counts communication. The present proof counts distinct departing
configurations at specified times. Neither calculation uses a
one-shot tensor price as a bound on unlimited rereads.

The generator sign identity holds for all 480 local cases.
Reading the old bit x toggles the parity of the permutation by x.
Thus a single sweep transports the head sign by multiplying by
the old row parity. This is exact for the actual input row of
that sweep. Written tape parity is generally different. The two
uniform random-letter transition matrices in the board experiment
do not give the law of the repeated deterministic writeback.

Using seed 42 and the earlier widths' random draws, the reference
reproduced the board's 3,000-sample maximum of 0.05193465 at w=16,
on the sign-twisted standard character versus final bit zero. Then
it evaluated all 65,536 tapes, initial identity head, midpoint after
8 sweeps, endpoint after 16. We report absolute Pearson correlations
over seven characters with or without midpoint tape parity, excluding
constant features. Error counts minimize over **all functions** of
each specified summary by choosing the majority separately in each
bin. This grants free tables and actual endpoint labels for diagnosis.

| End target | Largest population correlation | Best constant errors | Cycle type + parity errors | Exact head + parity errors |
|---|---:|---:|---:|---:|
| Head sign | 0.009511 | 32,762 | 32,443 | 31,184 |
| Tape bit at position 0 | 0.007934 | 32,714 | 32,366 | 31,235 |
| Tape parity | 0.006311 | 32,648 | 32,363 | 31,246 |

The largest population mode changed to the sign-twisted
five-dimensional character versus final head sign. Characters
are class functions. These features do not represent all matrix
coefficients or all nonlinear state relationships. This finite
census confirms small correlations at width 16. It cannot prove
an exponential law across widths. The 65,536 tapes are **different
inputs**, not interchangeable seeds for one common answer. They
cannot be used as D in section 1. The bare S5 computation for a
fixed input here has D=1. The [rolling comparator](TEMPORAL_REUSE.md)
still uses w+6 bit_length(w)+31 modeled bits and w² transitions.

## 5 · Checks and decision

    python3 -B -W error global_flow.py --check
    python3 -B -W error global_flow_audit.py

[Reference](global_flow.py) · [Receipt](global_flow.json) ·
[Independent audit](global_flow_audit.py). Frozen prefix through
“checks. No tuning of features, thresholds or widths.” has SHA-256
c6d9891ec9365570ab5c5e0a35507aef233495236a15e387a9f472094b60bd78.

All 349,520 seeded executions at n=1 through 8 returned their
starting words at both checkpoints and produced the common answer
for each of four public choices. For a=1,b=0 the exact and
four-significant-bit searches over all flag predicates agreed on
the minimum for both verdicts at all sizes. At n=8 the two costs
were 512 and 65,536. The independent forward relaxation drops
identity-on-flag swap stages, whose inclusion cannot improve a
minimum by the triangle inequality for lost edges. The small
four-bit check is a stress test. The general guarantee uses the
larger derived mantissa. The code uses dense integers and a cache
for audit, so its resident memory does not measure the analytical
bound. The audit separately checks prefix distinctions, all 240
midpoint bins, character counts and errors with tuple transitions
and a fixed character table. An initial transcription error in
the audit's reverse three-cycle failed the digest. Correcting it
matched the unchanged reference receipt.

**Decision.** Retain the counted proof mechanism. Stop using
unconditioned sample decay or dummy replication to argue for an
exact simulator. A genuine advance now needs a construction of
disjoint, common-answer paths on a general machine, with a cheap
description of the initial set and a low total loss through the
nonlinear computation. A verifier cannot assume the desired
answer or discard the cost of generating that encoding. No
sub-square-root guarantee for arbitrary machines has been earned.

carrier: catalytic_tape
geometry: time-indexed cuts through distinct starting-tape trajectories
tape-native loop: interleave, compare and toggle, undo swaps, repeat and restore
repro: python3 -B global_flow.py --check
hardware dependency: none
