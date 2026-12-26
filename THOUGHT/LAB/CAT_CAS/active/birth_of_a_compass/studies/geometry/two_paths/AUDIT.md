# Price certificates for two ordered views

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting

## Setup

Use the [stock game](../../cooperation/ambiguous_peers/AUDIT.md). There are m ordinary
targets plus two observers. Each family can be the target, each has
two distinct private settings, and only that family's own receiver
can distinguish its settings. Every ordinary receiver gives the same
exterior reply to all nonowners. At either observer the other observer
can emit any exterior letter. At each observer the ordinary target
at position j can emit letter j or j+1. A target's position can differ
between the two observers. Private markers are separate. Calibration
specifies exact supports. Questions return a single bit, with at most
f inversions, and must preserve a common transcript across wirings.

A panel restriction removes whole ordinary families and their
receivers. It retains every other signal, including gaps left in either
order. It does not compress the coordinates. Observers always remain
possible targets. Screening a family during deployment keeps that
family in the task and pays for a private membership decision.

## Lower and upper certificates

Draw an edge exactly when two ordinary supports overlap in a row.
A set of size at least two that is connected in both rows cannot be
split by either observer while all its members need an honest path.
The [previous equivalence](../../cooperation/ambiguous_peers/Ambiguous.lean) shows
why this also obstructs a physical strategy that interleaves private
questions with observer questions.

On a path, connected subsets are precisely intervals. In a path
forest they must stay within one component. Hence we need to hit
every common interval of size at least two. Include the whole panel
when it qualifies. Conversely, once all such intervals have been
hit, any remaining subset of size at least two is disconnected in
some row. Split along components there and recurse. No excluded
target can reappear on that projected branch.

### The interval algorithm

Order the components at the first receiver arbitrarily and orient
each from either endpoint. Concatenate without inventing any new
edges. At the other receiver index each oriented component and
leave a vacant index between components. Scan intervals within
each first-row component in increasing order of their right endpoint.
Maintain the smallest and largest second-row position as the left
end moves. Their difference equals the interval length minus one
exactly when the interval is consecutive in both rows.

Whenever the current interval is still unhit, select its right
endpoint. The newly hit interval begins after the last selected
point, since its right endpoint cannot be earlier. The selected
intervals therefore form a disjoint packing of size h, and the h
points hit every interval. No other hitting set can be smaller.
[The scan](cover.py) takes quadratic time once the two forests are
known. Fitting questions under a tight budget can take exponential
time.

For any m >= 1, the installed lower bound is

    (m+2)(2f+1) + 2 + h.

The first term is the private floor. Every packed interval forces
a distinct ordinary family above that floor. If any ordinary family
is at the floor, it conflicts with both observers since all third
receivers overlap. Both observers must therefore be upgraded. If all
ordinary families are upgraded, the two observers still conflict,
costing at least m+1 extras. This suffices for the bound since
h <= floor(m/2) and h <= m-1. The same bound applies to nonempty
restricted panels using their actual number of surviving peers.

### Buying and using the bank

Pay one extra at each selected ordinary target and each observer.
Screen those families by membership. A positive reply invokes the
[proved private sweep](../../cooperation/ambiguous_peers/AUDIT.md#from-the-projection-to-a-physical-plan).
After f+1 negatives per screened family it is impossible for any
of those families to be the target. There are d = f+1 copies left
at each observer. The remaining peers have their entire private
stocks. If the surviving subset can be split using at most d
questions per observer on every path, the guarded controller
realizes the price. It resolves possible opponents before taking
a branch, even if the first reply was inverted.

With t = m-h retained targets, d >= t-1 always suffices by recursive
splitting. To fit shorter schedules, try every union of current
components up to complement and memoize the two remaining widths.
If the first minimum hitting set fails, any other minimum set has
to choose one point from each of the same disjoint witness intervals.
The search tries those choices as well. A successful tree proves
the selected set hits every obstruction. A failure to fit proves
only that this particular sequence of screening then splitting
cannot attain the bound. A physical plan might combine the phases.

The [independent checker](witness.py) verifies connectedness in both
rows by flooding the actual supports, disjointness of the lower
witnesses, the installed bill, stock after screening, stable bits
on all active supports and the correct peer at every leaf. It needs
no ordering metadata.

## Why there is no constant obstruction size

For m = 2k >= 4 compare 1 through m with the evens followed by the
odds. Each row is one path. The two paths have no shared edge since
the internal steps of the second row have size two and the middle
jump has size m-1. Any common interval of length at least two
contains consecutive numbers and therefore both parities. It must
contain both m and 1 at the second row's junction, hence every
target in the first row. This is an example of a simple permutation
in the terminology of [Brignall's survey, sections 1 and 2.2](https://arxiv.org/pdf/0801.0963).
Gaps in the fixed support graphs matter here. Forming a shorter
permutation by closing those gaps would pose a different question.

Every proper subset has h=0. On the full panel h=1. A simple
construction proves the registered sufficient allowance
f >= ceil(log2(k)) on both the full and all restricted panels.
On the full panel screen m. On a proper panel choose any missing
label. If both extreme labels remain, split the natural row across
the gap at that label. Each child now misses at least one extreme.
The second row can separate the two parities within each child.
Within a parity all natural supports are disjoint. At most k peers
need ceil(log2(k)) further questions from the first observer.
Omit empty splits.

Consequently, for any proposed bound on the size of a group to
check, take a larger even panel. Every proper nonempty restriction
reaches the two-extra price at sufficient f. The full panel
requires three extras. This is a limitation on testing for
obstructions by inspecting small induced groups. Pairwise data
**assembled into the entire overlap graph** still suffice to find
the obstruction.

### A sharper fit found during the run

When one row has pairwise disjoint supports and has a positive
remaining width a, with b copies left in the other row, it can
start a code for up to 2^(a+b) surviving peers. Number them from
zero in the other row's path order. Use a bits of the disjoint row
to reveal the rank modulo 2^a. Inside each residue the second row
now has disjoint supports too, since consecutive positions have
different residues. Its b bits suffice for the remaining quotient.
The same reasoning works for path forests by concatenating
components. This is the shortcut in `channel_tree`.

On the full even panel, screen the last natural label. Split parity
using the second row. Each parity has at most m/2 peers, and the
first row is disjoint on that parity. Set a=d and b=d-1. The
registered full-panel price is therefore attained whenever

    m <= 4^d,     d = f+1.

This is also the smallest d for this two-stage construction at even
m. The m-1 surviving peers need at least that many different honest
paths among 4^d possibilities. Since m and 4^d are even for d >= 1,
m-1 <= 4^d implies m <= 4^d. This counting argument concerns the
schedule after screening. It gives no general converse for plans
that identify observers and peers jointly.

### Equal prices can hide unequal room

At one fault the post-screening widths are two and two. Testing
every singleton exclusion at m=4,6,8,10,12,14,16,18 gave respectively
4,6,8,10,10,6,4,0 feasible choices. At twelve, excluding 2 or 11
fails. In the recorded renaming, the first greedy endpoint maps
back to 2. The third attempt selected 9 and achieved 45 copies.
The exact physical replay checked 1,288 assignments. This tie
diagnostic was added after the initial runs.

For the repeated four-target blocks, each block contains a separate
obstruction. Excluding the final natural label of each block leaves
gaps separating all blocks in the first row and leaves no obstruction
within a block. Hence h=m/4 for these orders. The recorded trees
verify the upper price for each tested width.

## Verification boundary

The [preregistration](PROTOCOL.md) was committed at `d8686b66` before
the trials. The residue code, tie diagnostic and exhaustive trace
grouping are follow-up work. Counts refer to synthetic finite panels,
with installed single-use copies as the objective. This experiment
does not charge for calibration, optimize execution time or establish
that separate agents can learn the calibrated supports independently.

### Order census

[enumerate_orders.py](enumerate_orders.py) fixes natural order at the
first receiver and varies the second. For each induced subset, flood
one component of the first graph. If it is the whole set, try the
second. If neither splits a nonsingleton, it is an obstruction.
Otherwise test the two smaller sides recursively. Trying just one
legal split suffices since a winning strategy restricts to any subset
by removing constant questions. The largest separable size gives
the minimum number of exclusions independently of interval scanning.

| Targets | Second orders | Subsets tested | Only the full set obstructs |
| ---: | ---: | ---: | ---: |
| 4 | 24 | 360 | 2 |
| 5 | 120 | 3,720 | 6 |
| 6 | 720 | 45,360 | 46 |
| 7 | 5,040 | 640,080 | 338 |
| 8 | 40,320 | 10,281,600 | 2,926 |

Every price in this graph comparison agreed and the selected
deletions left separable subsets. No physical replays are included
in the table. The result for seven targets in particular concerns
a set of permutation orders, independent of the fault count.

### Physical deployments

[experiment.py](experiment.py) starts from anonymous masks. The
generator's order, the family renaming and the expected price are
available to the evaluator only. The tape transports the support
table and the purchased controller and checks exact restoration.
Negative controls reject incomplete reciprocal support, a cycle and
a branching overlap graph. The clean eight-target construction
declines when seven retained peers cannot fit four honest leaves.

The 34 full benchmarks use 83,492 exhaustive assignments plus 34,989
sampled assignments. Eleven prices also agree with the general
[optimizer](../../cooperation/ambiguous_peers/resolve.py). The 350 restrictions
use 102,040 exhaustive and 81,685 sampled assignments. They cover
all nonempty proper subsets at lengths four, six and eight and five
single-target removals apiece at lengths 12, 16, 24 and 64. The 67
one- or two-target restrictions use the general optimizer, since
a designated receiver can itself become ordinary. The other 283
have paired lower and upper certificates. Adding the twelve-target
retry gives 186,820 exhaustive and 116,674 sampled assignments in
the original deployment runs, including repeated panels. Each sampled
run includes every private label and fault count, deterministic
boundary patterns and seeded draws of serials.

### Exhaustive follow-up

[coverage.py](coverage.py) rebuilt the 21 full benchmarks at f <= 2
under the same renamings and compared their certificates and stocks.
The method avoids spending time replaying a fault on every unused
copy. Fix a target and run with no faults. In each subsequent run
pick the next inverted reply at a later position on the current
trace, then rerun, allowing the continuation to change. Stop extending
at the fault limit. An ordered sequence of observed faults determines
one trace. For any nonempty such sequence, deleting its final fault
preserves every earlier reply and the identity of the question
at which that last fault occurred. Thus each
sequence is generated exactly once.

If a trace consumes u of N copies with k observed faults, the number
of fault assignments of size j giving that trace is

    C(N-u, j-k)    for k <= j <= f.

All other queried copies must be honest. Only unused copies can
vary. The verifier checks each representative's answer, stock,
support stability and fault prefix, then checks that the counts sum
to C(N,j) **separately for every label and j**. On all four
eight-target benchmarks the entire map from query traces to these
multiplicities agrees with direct serial enumeration.

| 64 ordinary targets at two faults | Installed copies | Representative replays | Covered assignments |
| --- | ---: | ---: | ---: |
| One block | 333 | 604,466 | 7,340,784 |
| Sixteen blocks | 348 | 830,260 | 8,015,964 |

The [coverage receipt](coverage.json) reports 1,879,830 representative
runs covering 19,120,996 assignments across all 21 cases. These
are overlapping checks of the same plans. Do not add them to the
earlier replay totals. Larger fault allowances retain their original
sample checks.

### Lean and FormalGen

[TwoPaths.lean](TwoPaths.lean) adds nine declarations to the earlier
stack. [The receipt](proof.json) checks all 158 declarations.

* `span` and `missing` show that interval closure under both orders
  forces the full range as soon as two distinct labels are present.
* `alongPaths` turns paths with overlap witnesses into a statement
  about all stable binary predicates. `blocked` rules out a projected
  tree that keeps the whole connected group. `pay` and
  `distinctPayments` use physical necessity to force a different
  upgraded peer in each disjoint group.
* `inStock` and `fresh` show that a fitting plan only asks available
  serials and never repeats a spent one. `sameTrace` proves that two
  fixed serial fault masks give identical transcripts for a fixed
  row and plan exactly when they agree on the queried serials of
  the first run. Lean numbers copies by remaining stock. The Python
  replay numbers them by increasing offset, a fixed reversal within
  each receiver.

The identification of connected path subsets with intervals,
greedy optimality, the residue construction, the counting argument
and agreement of the Python implementations with the mathematical
definitions are separate proofs or executable checks. The Lean
kernel does not execute the optimizer.

carrier: catalytic_tape
geometry: shared intervals in two orders and minimum private stock
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
