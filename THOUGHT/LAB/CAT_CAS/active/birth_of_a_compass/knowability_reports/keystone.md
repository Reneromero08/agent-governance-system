# Keystone | Can a failed test tell the Compass what it must try next?

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_keystone.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prospective cut discovery and self-designed threshold tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: compass-counterfactual/017

[Goal](GROWTH_TEST.md) · [Protocol](KEYSTONE_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/017.plan.json) 25fc74c6d ·
[Controller](keystone.py) and [meter](audit_keystone.py) ebb1e13e9 ·
[Decision](../../../../_research/gates/compass-counterfactual/017.result.json) ·
[Prices](keystone_pairs.json) · [Receipts](keystone_stream.jsonl) · [Packet](keystone.holo)

**Yes, with one bit of feedback and a monotonicity promise.** The learner
found 1,384 nonempty groups that every successful launch at the corresponding
site had to intersect. It used them to construct cheaper candidates before
knowing whether those candidates worked. It returned 132 certified cheapest
launches and 12 impossibility results across 36 sites and 144 orders.
Every rival was equally correct.

The [Ballast](ballast.md) group certificates required hidden loads after
the run. Here a customer can enable any subset of handles and ask only
whether the service works. Enabling more cannot hurt. The learner sees
the handle count and prices. It does not receive the kind of service,
topology, prerequisites, or any load readings. In the calibration cases
the service itself computes safe reachability. Operating that service
internally and observing only its final bit are different interfaces.

## Follow one discovery

On the first supply site, the empty configuration failed. Starting with
40 options, the learner tried prefixes of lengths 16, 25, 20, 18 and 19.
The first working prefix ended at handle 18 (handles start at zero).
Keep the first 18 handles, exclude handle 18, and continue on the rest.
Eventually even enabling **everything except 18, 20, 32 and 38** failed.
Returning any one of those four to that configuration succeeded.

Every working configuration must therefore include at least one of the
four. Their prices were 36, 7, 40 and 13. The learner proposed handle
20 alone. Its failure led to the group {14, 25, 37}. The next cheapest
proposal was {20, 37}. That failed too and exposed {7, 8, 10, 31}.
This process ends at a verified optimum or failure of the full set.
No list of stages is supplied.

A necessary group, or cut, is an OR condition. Only 12 of the 1,384
nonempty cuts were singletons. For a larger minimal cut, every member
can be absent from some successful configuration, even though removing
the whole group always prevents success. Three additional empty cuts
certified that no configuration worked at their sites.

## What learning changed

The controller retains all local receipts across price changes. A new
site discards them. Only two 64-bin histograms of observed threshold
positions carry over. After each order the learner seals and reopens
them via .holo. It designs an ordered decision tree from their counts
and each potential test's tariff. Its test path differed from the
unit-mass controller on 6,664 of 8,502 threshold searches.

**The same groups appeared in the same order on every site for the
linear, binary, unit-mass and learned searches.** All four find the
same first success in the same ordered prefix. Every negative reading
during refinement is a subset of the eventual maximal failure.
Deleting these redundant constraints leaves the same next optimization
problem. Positive readings can save a test but cannot change which
configuration is cheapest among those still possible. Induction
therefore fixes the sequence of discoveries for these four methods.
Changing the search tree alone cannot change it.

I supplied monotonicity, the order of handles, the rule that converts
failures into necessary groups, exact optimization over the groups, the
prefix language, and the histogram update. The learner chose its test
trees, discovered the groups and constructed launch programs. This is
a measured gain in the cost of acquiring knowledge. Discovery of the
representation itself remains open.

## External test cost

Each test costs 64 plus the number of enabled handles. All methods
pay for startup and confirmation. Every price list requires the exact
optimum, with ties settled by numeric mask. The strongest comparator
is selected separately by stratum as registered.

| 12 sites each | Learned | Linear | Binary | Unit mass | Second chance | Saved vs best |
|---|---:|---:|---:|---:|---:|---:|
| Supply | 160,454 | 318,773 | 161,883 | 163,112 | 165,526 | 1,429 |
| Network | 627,004 | 815,243 | 775,327 | 706,385 | 738,883 | 79,381 |
| Calibration | 667,908 | 767,505 | 709,252 | 682,457 | 700,955 | 14,549 |

The three margins clear 512, as do the three effects of removing the
learned histogram. Reversing the polarity of the wire and decoding it
changed zero traces. Overall cost was 1,455,366 versus 1,550,725 for
the best per-stratum rivals, a 6.15% reduction. The Lab gate marks
this eligible for review.

**Network is the most consistent result.** Every network site beat the
unit-mass rival. Calibration beat it on only four of twelve sites.
Site 33 saved 16,703 alone. Excluding it reverses the calibration margin
to a loss of 2,154. The first orders on the calibration sites together
lost 3,550 against unit mass. We have one continuous stream, no estimate
of population effects and no isolated estimate of cross-domain transfer.

| Method | Calls | Enabled handle visits | Recorded process seconds |
|---|---:|---:|---:|
| Learned | 17,603 | 328,774 | 6.33 |
| Linear | 23,069 | 425,105 | 5.24 |
| Binary | 19,580 | 393,342 | 4.76 |
| Unit mass | 18,571 | 363,410 | 6.59 |
| Second chance | 19,244 | 373,748 | 7.38 |

Binary was faster in CPU time. Largest live site used 2,759 calls and
27,915 visits. Live packaging and validation added 0.20 process seconds.
Packets occupied 3,124,522 cumulative bytes and 41,663 peak including
lineage. Final histogram coordinates used 354 serialized bytes. The live
solver also needs local receipts, a quadratic tree table and a memo of
outstanding demand sets that can grow exponentially. The tariff treats
service computation as internal. Process timings include calls to the
local service and exclude startup and final file emission.

## How many discoveries depended on the previous one?

After each refinement the grader removed its auxiliary receipts and
threshold updates, keeping the failed starting proposal. It replanned
the rest of that order with full recovery allowed. A link requires a
different next proposal with no earlier direct receipt, another refinement
to follow, and a higher remaining bill after erasure. Net also subtracts
the cost of acquiring the erased evidence. Each link is a separate
counterfactual at its actual history.

| Stratum | Refinements | Positive links | Longest run | Positive net links | Longest net run |
|---|---:|---:|---:|---:|---:|
| Supply | 100 | 65 | 7 | 55 | 5 |
| Network | 144 | 100 | 12 | 84 | 8 |
| Calibration | 1,143 | 184 | 10 | 125 | 9 |

Interventions alone consumed 403,378 replay calls, 30,647,769 tariff
units and 245.58 process seconds. They never trained the learner.
The sign twin cost another 1,455,366 units and 6.37 seconds.

**Nine consecutive net links do not mean nine irreplaceable discoveries.**
In a separate check at site 32, order one, retain all later evidence
and remove each of the nine blocks in turn. Six removals leave some
cheaper alternative unexcluded. The other three leave the final optimum
provable. Joint removal leaves a consistent alternative costing 153
against the delivered 194. The longest net runs at sites 12 and 13
similarly had four of five and five of eight individual terminal gaps.
All masks could always be queried. These are dependencies of this policy,
with no demonstrated physical barrier to an alternative strategy.

## Independent checks and limits

The [checker](keystone_check.py) regenerates fixtures, tests graph
connectivity via all possible source cuts and checks the calibration
fixtures with a separate signed-sum simulation. It rechecks the receipts,
minimality of all reported groups, prices, and exclusion of cheaper
configurations by branching on unhit demands. It also tests the four
matching discovery sequences and terminal deletions.

If a cheaper configuration x lies inside no recorded failure, change
the service to accept every superset of x as well. It remains monotone
and agrees with every observation. Conversely a recorded failure excludes
all its subsets. [Lean](Keystone.lean) and [FormalGen](keystone_proof.py)
verify the coverage, alternative-world and optimality implications for
an abstract ordered space. The Python implementation and empirical
claims are outside the proof.

A further diagnostic greedily packs failed cheaper configurations whose
pairwise unions contain observed successes. One rejection cannot cover
two such configurations. This gives a lower bound of 177 distinct
required rejections across the sites, plus 131 distinct optimal successes
that need positive evidence. The bound is loose beside 17,603 readings.
It does not establish near-optimal search.

## A way to change which group is discovered

After scoring I derived a test for a second minimal cut. Let X be a
failed proposal and C the group found by growing it. Try adding just
one member c of C to X. If the result still fails, grow that failure.
The next cut excludes c, so it must differ from C. If every such
single addition succeeds, all supersets of X meeting C work, and all
others fail. Then there is exactly one maximal failure containing X.

The test has a genuine worst case. Suppose X is empty, there is an
extra handle outside C and the service accepts exactly sets meeting C.
Changing only the response to a single singleton {c} to failure gives
another monotone service, preserving the original maximal failure and
all its one-handle extensions. Omitting that singleton test can hide
the second cut.

Using only the live learner's eventual receipts at each site, 1,097
of 1,384 nonempty refinements already have a witness to another possible
cut, three certify uniqueness and 284 remain undecided. These are
retrospective counts. The learner did not select these tests by this
rule. The next question is whether it can recognize a choice between
cuts early enough to seek the one that settles more pending orders.

Replay here with `python3 -B -W error audit_keystone.py check`,
`python3 -B -W error keystone_check.py` and
`python3 -B -W error keystone_proof.py`.
