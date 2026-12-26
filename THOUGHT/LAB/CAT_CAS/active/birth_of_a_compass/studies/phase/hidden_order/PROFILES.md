# Twenty-six messages are necessary and sufficient to quote the value

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks

## The question

After one noisy reading at each even position on a **known** 22-cycle,
a sender transmits one deterministic message. The recipient knows the
sensor law, the uniform high count and the decision model. Only after
the message is fixed is the ticket return announced. The recipient must
give the exact optimal expected net value of two more probes with
feedback, conditional on the initial replies. Every control can be
chosen on either probe, including repeats. Waiting is unpriced.

For this problem **26 possible messages suffice and fewer cannot
work in general**. Five fixed-width bits suffice. The lower bound
already holds with eight highs and the original 2/67 and 30/67
sensor. It applies to a message usable across prices. It leaves
open the memory needed to execute a policy, identify the word,
transmit a full posterior or price just one ticket.

The [earlier study](../active_cadence/METHOD.md) grouped histories
by total hits and adjacent hit pairs capped at two. It obtained
twenty possible profiles for that particular test. Here is a case
where this earlier summary loses information.

| Initial record, positions 0, 2, …, 20 | Hits | Hit pairs | Miss pairs | Net value |
|---|---:|---:|---:|---:|
| 11111110000 | 7 | 6 | 3 | 0.0185002 |
| 11110101010 | 7 | 3 | 0 | 0.0170228 |

The sensor is reversed, the gross return is twelve and both rows
have the same initial likelihood, best single-probe value and best
planned pair. They differ in the best feedback value. These are
histories 127 and 687 in [the transfer record](transfer.json).
The best strategy starting on an even position earns the same
amount in both cases.

## Upper bound

Keep three numbers from the cyclic binary record.

* m is the total number of hits.
* z is the number of adjacent miss pairs, capped at two.
* t is the number of adjacent hit pairs, capped at two.

Equivalently keep m and the capped pair count for the **minority**
mark. The uncapped counts differ by 2m−11. If the difference in
counts is at least two the majority count caps at two. Otherwise
the majority count is one larger before capping. Across m = 0,…,11
the numbers of attainable profiles are 1,1,2,3,3,3,3,3,3,2,1,1.

### Why a pair of proposed probes has only a few relevant features

Group the 22 hidden bits by the initial observations. There are warm
hits, warm misses and unseen positions. Under any uniform K-subset
prior and homogeneous binary channel, posterior weights are invariant
to relabeling **within each group**. The one-tick ticket return is
affine in C, the number of adjacent high pairs. Write L(S) for the
sum of the record likelihoods over all words on which every position
in S is high. L(S) depends only on m and the three group counts of
distinct members of S.

The likelihood of an extra binary reply is affine in its bit. Two
replies therefore use products of at most two distinct bits, including
on a repeated probe. For each resulting set S with at most two members,
the C-weighted mass is the sum of L(S ∪ endpoints) over all edges.
Count edges by the mark on their warm endpoint and by whether each
endpoint is already in S. Those counts are determined by

1. each selected position's type, a warm hit, a warm miss, or an
   unseen slot with zero, one or two bordering hits,
2. whether the two positions coincide, touch or are separate.

Indeed each warm type has twice as many edges as warm positions of
that type. A chosen warm vertex accounts for two such edges. A
chosen unseen vertex accounts for b edges to hits and 2−b to misses.
For the two selected endpoints, the overlap of those counts is given
by whether they touch. Subtract the overlap once when taking their
union. This accounts for every term without assuming the ticket
itself is exchangeable.

### Why the order of choices matters

For each possible first probe, form the set of all second-probe
types and relations actually available from it. Keep that set
together with the first type. A second probe can differ after
a hit and a miss, but the first probe must serve both branches.

For the same first type, a set contained in another can be discarded.
Every continuation on either branch remains available in the larger
set, with identical likelihood and expected return. Thus summing
the two branch maxima and then taking the best first probe depends
only on the remaining sets. The [Lean lemma](Order.lean) proves
the inequality on a common nonnegative integer scale.

The [finite check](shape_certificate.py) enumerates all 2,048
histories, 22 first positions and 22 continuations. It records one
bit per second type and relation, checks every discarded set has
a retained superset, and verifies that histories with the same
(m,z,t) have exactly the same collection of remaining sets. There
are 26 such profiles. This check uses no probabilities or prices.
Together with the preceding argument it gives an upper bound for
every ticket return and every stated channel on positive-mass records.

In [shapes.json](shapes.json), type 0 means warm miss, 1 warm hit,
and 2+b an unseen slot with b bordering hits. The bit index is
3 times the second type plus 0 for separate, 1 for touching or 2
for identical. The locations realizing those bits may differ between
histories. **Equal value does not determine which control to operate.**

## Lower bound

Fix the original sensor and eight highs. Use gross returns 11, 14.5
and 17.5. The [exploration note](PROFILE_QUESTION.md) records how
these witness prices were selected. No claim is made that three is
the fewest prices that work.

For each record compute all three conditional optimal returns as
exact rational numbers. Their triples, even rounded down to billionths,
are distinct across all 26 profiles. If two profiles shared a
message, a deterministic decoder would have to give the same
answer on both for every price. At least one of the three prices
would then give the wrong value. A codebook must contain at least
26 entries. [Order.lean](Order.lean) checks distinctness and this
lower bound for any codebook covering the audited triples.

The primary [integrator](edge_moments.py) counts forced high bits
using grouped binomial sums. For partially known orders, integer
edge weights count how many candidate graphs contain each pair.
The [independent audit](audit_order.py) builds every word, multiplies
the actual ticket weights around each compatible traversal, applies
the sensor matrices, prices all four terminal outcomes for all
ordered probe pairs, and compares the exact conditional values on
all 2,048 histories at the witness returns. It also checks all
twelve transfer comparisons and the partial disclosures. The
[certificate](audit.json) records the completed comparisons.

## Limits

The 26 classes assume a known ring and no deadline or wait cost.
Named cross-links, arbitrary unknown orders and future tasks with
different adjacency rules may require a richer message. The result
does not imply a universal physical state count or a bound on the
workspace needed to compute the statistic.

## Next step

carrier: catalytic_tape
geometry: anonymous lag graphs and the family of compatible cyclic orders
tape-native loop: borrow, shift by pi, extract paid counts, reverse and verify
repro: python3 -B run_order.py check
hardware dependency: none
