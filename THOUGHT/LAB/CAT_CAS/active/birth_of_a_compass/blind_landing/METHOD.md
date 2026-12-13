# A phase comparison from the joint law of two readings

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks

## What changes in access

Label the recovered components A and B in arbitrary traversals.
[Hidden order](../hidden_order/METHOD.md) studied anonymous sensors
and a repeat outcome at a fixed delay. Hold the undirected two-tick
graph fixed and couple two different one-step traversals using the
same public word, sensor noise, and outcome draws. The two-tick count
of high-high edges is identical. Every stationary sensor and every
two-tick repeat outcome agrees. By induction the same holds for
history-dependent choices, private randomness coupled between readers,
repeats and stopping. Processing the old transcript cannot create a
phase measurement. This is an instance of the [Lab's symmetry
obstruction](../../c_wall_0_dihedral/encoding_wall_50_5_10/REPORT_PHASE5_10.md).

Here a controller can launch at a known A control and advance a
specified number of steps **before** the first reading. The reference
measurement can independently address an A or B control on that same
word. Both capabilities matter. This combines controlled timing with
anonymous random access in a calibration model. The recipient has
static access only. Neither observer sees the point reached by a launch.

A uniform eight-subset of 22 positions is high. Write the hit rate as
p = (2 + 28X)/67. The marginal probability of a hit is 2/11. For two
independent noises the probability of a double hit is E[p²] if they
read the same site and E[pᵢ pⱼ] for distinct sites. Their difference
is 28² · 8 · 14 / (67² · 22 · 21). The other three cells follow from
the two margins.

| Pair of sites | 00 | 01 | 10 | 11 |
|---|---:|---:|---:|---:|
| Same | 105153 | 16050 | 16050 | 10884 |
| Distinct | 98881 | 22322 | 22322 | 4612 |

Divide by 148137. [Population verification](population.py) sums all
319,770 words for all 484 ordered sensor pairs. Every cell is positive,
so every finite observation sequence has positive likelihood under
every candidate motion. With an independent reference word the two
bits are independent and have exactly the same law for every motion.

## Three coordinates of a clock

Work modulo eleven. Any directed motion in the [family](motion.py)
moves from Aᵢ to B indexed by F(i) = v + s i. Here v has eleven
choices and s is +1 or −1. It moves from Bⱼ to A indexed by
d + s(j−v), with d also +1 or −1. Squaring the step advances A by d
and B by sd. Conversely, once the two directed square steps are
chosen, following one A-to-B link forces all the others by
commutation with the square. The 44 directed motions yield 22 graphs
because reversal preserves unordered neighbors.

* Delay zero can only coincide with the known start.
* Delay one tests F(i) = j for a B reference. Its law ignores d.
* Delay two tests i+d = k for an A reference. Its law ignores F.

For a given F, the two possible B neighbors of Aᵢ are F(i) and
F(i−d). With d fixed, different F give different graphs. Indeed
reversing the direction of an undirected ring changes d. With F
fixed, changing d also changes the graph. For instance, if F(i) = i,
the position between A0 and A1 is B0 when d = +1 and B1 when d = −1.
Knowing d alone leaves all 22 graphs uniform. The payoff ceilings in
the report follow by integrating separately within each class.

There are 3 · 11 · 22 = 726 legal actions. Index the 22 matchings by
their slope sign and intercept. Testing F(i) = j partitions off the
two matchings (+, j−i) and (−, j+i). Every plus/minus pair occurs
once because 2 has inverse 6. The 121 such classes, two tests for d
and two constant outcomes give 125 distinct coincidence masks.

### Exact-law comparison counts

One comparison here means access to its population law, equivalent
to its true coincidence bit. A fixed list must include a direction
test and must separate 22 matching signatures. With k matching tests
at most one signature can have weight zero and at most k can have
weight one. The remaining signatures each weigh at least two.
Every test covers two matchings, so 2k ≥ 42−k and k ≥ 14.

A fixed construction uses four disjoint stars with one plus center
and two minus leaves, and three with one minus center and two plus
leaves. One plus vertex is isolated. Each edge is a comparison. All
22 incidence signatures are distinct. One direction test completes
the list of 15.

Adaptively, each negative answer to a matching test excludes at most
two matchings. Ten such answers leave at least two. An adversary
can answer negatively while at least three remain and force an
eleventh test. Direction must also be asked on each successful path.
To attain 12, ask direction and then test (+, j) against (−, j)
for j from 0 through 9. A yes leaves that pair. Ten negatives leave
the last pair. One test pairing its plus member with a different
minus member resolves it. [Lean](Landing.lean) executes the fixed
and adaptive constructions on all 44 motions and verifies the
counting inequalities. Python checks the incidence assumptions and
causality of the branches.

## Estimation and transfer

The [apparatus](apparatus.py) constructs physical rings in a separate
enumeration. Rows use fresh sensor noise and fresh fixed-count words.
The hidden permutation is constant within a path. A block repeats a
single comparison on 16 different words. The Lab tape borrows a dirty
byte for each reported bit, applies its XOR shift, extracts the
difference and reverses the operation. Both restoration and extraction
are verified in every block. All 7,208,960 simulated primary readings
pass this check. The eight new panels add 1,441,792 readings for the
all-delay counterfactual paths to the cap. Training fees count only
the observations acquired by each policy. Costs do not include CPU
time, timing access, repositioning, storage or the shared model.

The [reader](detector.py) has a prior over 44 motions. It multiplies
by the likelihood of each pair under the predicted landing in that
motion. This update uses exact integers. To select the next action,
truncate each normalized weight down to a multiple of 2⁻²⁴. Choose
the mask with the smallest difference of mass between its two sides.
Transfer the 22 sums for undirected graphs. The receiver normalizes
by their actual total. The finite precision matters. At 2,048 pairs
308 of 352 first-panel all-delay forecasts give all retained weight
to one graph. When no mask separates any retained mass, all actions
tie and the public order buys stationary readings. Even then the
underlying exact posterior has full support. The stopping test uses
the unrounded likelihoods.

The receiver gets a new word and one reading at each A control. A
ticket costs one unit and pays eleven on a one-step repeat at a fresh
phase. Its expected net given the word and graph is 196(11C−32)/8978,
where C counts adjacent high pairs. [The earlier calculation](../missing_link/METHOD.md)
supplies unnormalized weights for each candidate B reading. For m
warm hits, let N be the likelihood sum of the warm record over
words with factors of 67 cleared. For one graph, b is the number of
warm hits bordering the B site. The weighted sum of 11C−32 on a
sensor hit is a + c b with a,c depending only on m. Miss branches
are negative. Even perfect A bits alone cannot pay. With a fee
of 1/10,000 the conditional incremental return is therefore the
positive part of

    196(a + c E[b]) / (8978 · 67 · N) − 1/10000.

The expectation is over the transferred graph distribution. The
[decision](use_landing.py) maximizes this expression, preferring the
smallest B index on ties and declining on a tie with abstention.
The [audit](audit_landing.py) uses literal ticket weights on all
words and multiplies by the actual sensor matrices. It checks all
495,616 combinations of record, B site and graph, then each of the
7,040 primary policies and the cost of committing to each graph
when any of the 22 graphs is true.

### The first possible change of decision

For each posterior, E[b] for a candidate B is a sum of m adjacency
probabilities. For any m the best record marks the m highest entries
of that column. Sort all eleven columns separately and take the best
prefix sum for each m. This covers all records at once. The
[check](first_gain.py) considers (125 · 3)² = 140,625 ordered
choices of masks and answer classes. The two mixed replies have
identical likelihood. Constant masks cover shorter histories. Any
adaptive path produces one of these products.

Even the best forced extra B reading through two calibration pairs
has expected net −0.000291141 or less, including the B fee. Staying
out earns zero. On three fresh words, launch from A0, wait one, read,
and compare with B0. Suppose both sensors hit on all three words.
This calibration event has probability about 0.00006349. On a new
word with warm hits exactly at A10, A0 and A1 the posterior expected
number of marked neighbors of B0 is 46422937030/35473937131. Paying
for B0 is then worth 0.005141824 after the B fee. This is a witness
for the raw two-bit experiment. The blocked learner selects its next
action only after 16 pairs.

## The economics of stopping

Let U be the per-deployment ceiling with the true graph after all
fees except training. It is identical across graphs. Let V be the
current exact posterior value of a feasible policy, including the
choice to skip deployment. The [stopping policy](stop_policy.py)
considers the policy optimal for the most likely graph. If H uses
remain, a next block costs B = 0.0032 and even a perfect result is
worth at most HU−B. When H(U−V) ≤ B, using the current policy has
at least that value. This argument also covers any later choice to
stop. At the cap the algorithm uses the forecast policy if uncertified
and deploys it only if its posterior mean is positive.

This is an upper bound on the value of more evidence in expectation.
It requires a correct model and a minimum payment of one complete
block. It says nothing about whether a block is worth buying when
the inequality fails. At horizon one the rule starts because
U = 0.003374701 exceeds B. Yet a first block repeats just one
comparison, so even a perfect disclosure of the whole matching or
the direction would bound deployment after that block by
0.001617419. If another block is bought the final payoff before
the first fee is at most U−B. Both bounds are below B. Thus the
best initial decision for one use is to decline. This argument
depends on there being no later updates from the deployment game.

[Reconstruction](reconstruct.py) uses physical traversal order,
independent bit indexing, reduced likelihood ratios and a fresh
implementation of the split and stopping rules. It verifies every
fresh panel prefix digest and forecast at the four saved budgets,
and the actual first stopping times with the exact posterior.
[The timing control](timing.py) computes the complete length-by-path
table at all 129 block boundaries. It crosses rows with the observed
lengths including multiplicities, separately across all paths and
within each directed clock. Best fixed lengths in the same sample
are 0, 896 and 1,776 pairs for 1, 100 and 1,000 uses respectively.

The [proof wrapper](proof_landing.py) binds the panel, two-pair
upper bounds, three-pair witness and one-use prices into Lean.
The kernel checks the finite constructions, the sign and counting
inequalities, positivity of finite likelihood products, the generic
stopping inequality and the one-use bound given those inputs.
Simulation, probability calculations and the search for the bounds
are Python computations. The clocks, the actions, the transferable
coordinates and the sensor model are assumptions. No claims about
natural clocks, consciousness or physical advantage follow.

## Next step

carrier: catalytic_tape
geometry: two named rings and a family of directed one-step traversals
tape-native loop: borrow, shift by pi, extract paid sensor bits, reverse and verify
repro: python3 -B run_landing.py check
hardware dependency: none
