# What the two halves can tell each other

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies

## Starting from a specific failure

The [price reader](../pricing_a_measurement/REPORT.md) could tell
how much work its two exhaustive searches would need. Its strongest
fallback tried combinations of one tap, then two, then three,
until it ran out of visits. Its new development search found a
failure on the fourth fresh problem. The first three took 29,
743 and 51,588 visits. The fourth had 74 taps, rank 31 and 43
silent directions. The old sensor had a feasible 22-tap recipe.
The full approaches would examine 8,796,093,022,208 combinations
or 94,489,280,511 table extensions. Fallback spent 65,536 visits
without certifying the minimum.

A tap has a binary response on each difference invisible to the
detectors. A recipe is a set of taps. Its response is their sum
modulo two. A replacement is safe when it leaves the response
unchanged. The verifier checks that criterion in the original
measurement coordinates as well.

## What was learned

I supplied an ordered subset enumerator, a dictionary, the idea
of using two fragments, a grammar of truth tables and arithmetic,
the budget optimizer, the development tasks, and the native write
rule. The reader needed a function that maps a query and a fragment
to a dictionary key, and a second function to combine two masks.
It considered all 256 pairs of binary Boolean operations applied
bit by bit. The [experiments](forge.py) used its own response map.
No external optimal recipe was supplied.

Three experiments consumed 514 candidate checks. An arbitrary
triple left all candidates. Splitting a known selection into
disjoint pieces left two. Giving both fragments the same selection
with an empty desired result ruled out the last alternative.
The only pair that survived was XOR for both operations. The
separate verifier checks the identity on bits and checks mask
combination and cost on every four-column binary row.

On 247 small subset emissions and 10,404 compositions the reader
identified a binomial count among six expressions and an additive
coverage radius among ten. Storing every selection through size
a and looking up selections through size b covers every solution
of size at most a + b. The [planner](plan_search.py) maximizes
that guaranteed radius within the two budgets and breaks ties by
the predicted visit and storage counts. The probabilities are
diagnostics. They do not select the plan.

The resulting procedure belongs to the familiar family of
[meet-in-the-middle searches](https://arxiv.org/abs/2301.07134).
Here both fragments may draw on the same set of taps. This test
concerns deriving an operation in a supplied language and using
it after a restart. It makes no claim of algorithmic novelty.

## Why one dictionary entry per response suffices

If the desired response is t, scanning a fragment of response y
asks for the stored response t XOR y. The result is the symmetric
difference of their masks. It preserves the target response, and
overlapping taps cancel. Retain a shortest mask for each stored
response. Replacing another mask of equal response preserves
that response and cannot increase the upper bound on the
number of taps.

During construction a direct match is minimal by increasing
cardinality. If the first later hit occurs at scan length b,
any shorter solution than a + b could have been split into
at most a stored taps and fewer than b scanned taps. It would
have been found earlier. A hit costs at most a + b. The proof
also covers a zero-size index when searching directly. An
interrupted scan makes no minimum claim. [Lean](Joining.lean)
verifies the lookup law, cancellation bound, conditional
replacement and the lower bound for a positive scan length.
The last lemma assumes all earlier splits were considered. Lean
does not verify the search implementation or establish sample
independence. An initial proof attempt omitted the positive
scan premise and failed. A zero-length scan belongs to the
direct construction case.

On the development failure the learned plan stored 2,775
nonempty combinations of up to two taps and budgeted at most
5,550 visits for solutions up to size four. It found a four-tap
solution at 3,793 visits. Direct enumeration of the 67,599
strictly shorter nonempty subsets confirmed the minimum.

## Inherited state and costs

The [weight writer](write_search.py) uses the existing view and
eight quaternary digits to encode four executable operations.
This changed 2,096 parameters and added none. The fit used 2,184
gradient rows. The largest error over 1,092 numerical targets
was below 3e-12. The [operator packet](operators.holo) retains
the witness, all surviving rules, the parent and rollback
digests, the development bill, the weights and proof checks.
Decoding needs the ancestor, the prompts and the interpreter.
The probability counts live in the packet. The 96 calibration
problems took 2,125,041 visits with a peak of 3,160 entries.
The packet tests digest tampering and return of the borrowed
bytes. Restoration concerns those bytes only.

carrier: catalytic_tape
geometry: equivalent measurements indexed by responses of partial recipes
tape-native loop: carry the unresolved family and learned search program on a disturbed loan, uncompute and verify the return digest
repro: python -B run.py check
hardware dependency: none
