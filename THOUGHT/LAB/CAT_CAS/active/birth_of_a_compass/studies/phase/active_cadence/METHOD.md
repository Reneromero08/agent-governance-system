# Why the same reply can have a different value one gap away

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe

## A passive bound

Write the high bits as x₀,…,x₂₁, indices modulo 22. Put
eᵢ = x₂ᵢ and yᵢ = x₂ᵢ₊₁. The number of high-to-high steps is

    C = Σᵢ xᵢ xᵢ₊₁ = Σᵢ yᵢ (eᵢ + eᵢ₊₁).

In the [original sensor](../hidden_phase/README.md) the partner 1
receives 1 + 14xᵢ tickets out of 67 when the first symbol is 0.
The sum of those weights is 22 + 14·8 = 134 on every word. Thus
conditioning on the new (0,1) observation does not reweight words.
It does reweight the phase within each word. The conditional
probability of the repeat is

    Σᵢ (1 + 14xᵢ)(1 + 14xᵢ₊₁) / (134·67) = (246 + 196C) / 8978.

Paying one for an eleven-unit return gives expected net
196(11C−32)/8978. Buy on a known word iff C ≥ 3. On a noisy
record buy iff the conditional mean of G = 11C−32 is positive.

Given all even bits with s high, the remaining 8−s highs are uniform
among 11 odd slots. Each odd bit has expectation (8−s)/11 and the
weights of the odd bits sum to 2s. Therefore

    E[G | e] = 2s(8−s) − 32 = −2(s−4)².

Any history using only even slots reweights these nonpositive
quantities. This includes adaptive revisits and stopping. The
observer's internal randomness must be independent of the hidden
word. This is a bound on the expected value of the **specified**
ticket. The even observations retain information about the clock.

Odd positions are exchangeable as full-word probes after the even
record. Swapping any two preserves the posterior over words and
swaps the two probe channels. Consequently their reply distributions
and expected information gains about the entire word agree. The
swap can change C because its adjacency weights can differ. Optimizing
information about the word and optimizing the bet can select different
measurements. Equal marginal probabilities alone would be insufficient
to establish that symmetry in a general sensor.

## Exact search

The first reading fixes the coordinate origin. Shorter-period
alignments are included. The initial record h has bit i set on a hit
at position 2i. Wait d from 1 through 22 means a probe at the old
position plus d modulo 22. A second wait starts there. The first
eleven readings cost 20 elapsed ticks. Times in the report start
after these 20 ticks.

The [channel calculation](cadence_source.py) checks the two trusted
neighbors on all 151,200 charts. It borrows, shifts and restores
the two arrays of possible histories and final replies on the lab
tape. These arrays index the complete observation alphabet. The
solver, its probability tables and the verifier use ordinary memory.
There is no bound here on total computational workspace.

For fixed h let L(x) be the product of eleven integer likelihoods,
30 or 2 on hits and 37 or 65 on misses. Set X₂₂ = 1 and Xᵢ = xᵢ
otherwise. The tables contain

    Nᵢ = Σₓ L(x) Xᵢ
    Bᵢⱼ = Σₓ L(x) G(x) Xᵢ Xⱼ.

For fixed e, forcing k distinct odd slots high leaves
binom(11−k,8−s−k) completions. Each other odd bit is high on
binom(10−k,7−s−k) of them. These counts give B before observations.
Then multiply each even coordinate by the two-by-two reply matrix.
All likelihood arithmetic uses integers. The [audit](payoff_audit.py)
forms the actual full words, counts consecutive pairs directly,
inverts the coordinate products and separately checks the masses
using grouped coordinates. It reconstructs the best single, pair
and branching waits using absolute positions, checks every terminal
action and prices every policy.

For a hit the extra likelihood is 2 + 28Xᵢ, for a miss 65 − 28Xᵢ.
Products of two such factors use at most the two-bit table B, even
when both sample the same position. Take the positive part of each
terminal signed mass, since declining earns zero. For two probes write
M(d,r) and H(d,r) for the resulting values after a first miss or
hit, each summed over the second reply. Planning and feedback give

    max_d max_r [M(d,r) + H(d,r)]
    max_d [max_r M(d,r) + max_r H(d,r)].

The [policy file](policies.jsonl) stores the first wait, second waits
after miss and hit (zero for a single probe), and a bit mask. Read
bit a + 2b to buy on replies a then b, with 1 for hit. Read bit a
for a single probe. Use shortest waits on ties and decline at zero.
To convert total signed mass S for k extra probes to mean net value,
multiply by 196 / (8978·319770·67^(11+k)). For a single history
replace 319770·67^11 by its N₂₂.

[Hard deadlines](time_prices.py) limit both second waits to at most
the remaining time. Prefix maxima over the allowed waits implement
the two expressions. An independent schedule drawn from other cases
uses the exact schedule frequencies to weight the fixed values.
[Conditional routing](ghost_reply.py) keeps the initial record and
first wait d. Draw a separate reply with hit probability
(2N₂₂ + 28Nᵢ)/(67N₂₂), where i = (20+d) mod 22. Route the second
wait on that draw. Average the two planned values with these weights
and cross-check by enumerating all eight combinations of routing and
real replies. Both controls keep all real measurements for decoding.

## The rules extracted from the search

Treat adjacent **observed** slots as neighbors on the eleven-point
ring. A gap is the odd slot between two of them. Its number of
bordering hits b can be 0, 1 or 2. Let m count all initial hits
and p count gaps of type 2, capped at two. A pair spanning the last
and first slots counts.

With one probe, a miss always declines. On a hit in a gap, buy iff
b ≥ 1 and m ≤ 2b + 1. Among useful gaps take the largest b,
breaking ties by the shortest forward wait. If none is useful,
wait one tick and decline. The 30 feasible (m,b) classes suffice
for every gap including those the optimal observer skips.

With two probes the following rule reproduces every choice, including
ties. Always take the nearest allowed slot in the forward direction.
A second visit to the same slot costs 22 ticks. A free choice in the
table means take the required probe one tick later and ignore it.

| Initial pattern | First | After miss | After hit | Buy if |
|---|---|---|---|---|
| 1–3 isolated hits | A missed endpoint of a type 1 gap | Type 1 gap away from that endpoint | Type 1 gap touching it | Second hits |
| 4 isolated hits | A type 1 gap or its missed endpoint | Free choice | Complete a touching gap and missed endpoint pair | Both hit |
| 2–4 hits with a pair | Type 2 gap | Next type 2 gap | Free choice | Either hits |
| 5 hits with a pair | Type 2 gap | Next type 2 gap | Type 0 gap | Exactly one hits |
| 6–7 hits | Type 2 gap | Free choice | Next type 2 gap | Both hit |
| All other patterns | Free choice | Free choice | Free choice | Never |

The [rule](local_rule.py) checks all 2,048 records against the
[search](cadence_plan.py), including the set of **every** maximizing
first slot. Here are two distinct levels of compression.

* **Value.** Twenty feasible (m,p) classes determine the mass of
  the record, the best one-probe value, the best planned pair and
  even the best feedback scores for even and odd starts separately.
  The four per-history fields in [rule.json](rule.json) store the mass,
  one-probe score, planned score and maximum of the two feedback scores.
* **Action.** To select a position one still needs the layout.
  The count pair alone cannot say which side of a particular hit
  to inspect. The rule uses local neighborhoods and forward order.

A strict gain from feedback occurs exactly for one to three isolated
hits or for five hits with at least one pair. The former require
revisiting a miss first. The latter require a type 2 gap first.
With four isolated hits, revisiting is sometimes chosen by tie break
but is never required. These boundaries are exhaustive for the stated
parameters. The observations used to derive them also serve as the
exhaustive test set. This is not a transfer experiment.

## Ideal sensor and proof scope

With true even bits known, each unobserved odd slot contributes
0, 1 or 2 when high. The [cost search](mode_cost.py) groups slots by
these weights and tracks remaining highs and the distance to the
threshold C = 3. Stop when the smallest and largest possible C imply
the same action. Otherwise add the number of live words to the sum
of the child costs for each candidate query, taking the least sum.
The worst-case recurrence minimizes one plus the larger child depth
separately. A planned order instead minimizes the sum of unresolved
counts over its prefixes. The [second solver](verify_cost.py) uses
explicit word families for feedback and every subset of queried slots
for planning. Full reconstruction stops only once all unseen bits
are determined by the remaining number of highs.

[Lean](Cadence.lean) proves the payoff threshold, passive arithmetic,
closure under arbitrary nonnegative integer weights and a branch
inequality. It checks the decision boundaries on the 30 gap rows and
20 score rows, and the maximizing waits in the isolated-hit example.
[FormalGen](proofs.json) verified the same source with the Lean kernel.
The [binding](cert_tables.py) checks the tables against the computation.
The probabilistic model, enumeration, extraction and coverage checks
remain in Python. The results leave open how far this model applies
to other observers and which dynamics would produce these clocks.

## Next step

carrier: catalytic_tape
geometry: cyclic high sets and the positions reachable at a chosen cadence
tape-native loop: borrow, disturb by pi shifts, extract paid histories, uncompute and verify
repro: python3 -B run_cadence.py check
hardware dependency: none
