# What the Compass cannot learn from individual answers

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic structural limit and counterexample, no optimization claim

The [Junction protocol](JUNCTION_TEST.md) grants arbitrary yes/no tests
of a service. Its one structural promise is monotonicity. Enabling more
handles can never turn success into failure. How much can the Compass
learn about relations between configurations before settling either one?

**For two unresolved configurations X and Y, success of X is guaranteed
to imply success of Y exactly when X is a subset of Y.** No number of
previous answers changes this criterion while both remain unresolved.
The result holds for any partial order and does not depend on how the
experiments were chosen.

## Construct the competing explanation

Call X unresolved if no recorded success sits inside X and no recorded
failure contains X. Assume consistent receipts. To test an implication,
try to build a service that accepts X and rejects Y. The following three
conditions together are necessary and sufficient.

1. X is not contained in Y.
2. No recorded failure contains X.
3. No recorded success is contained in Y.

Each is necessary by monotonicity. For sufficiency, accept precisely the
supersets of X and of all recorded successes. This service is monotone
and preserves every receipt. It is a concrete counterexample the
learner can generate on demand, without enumerating the possible worlds.

The argument goes further. Pick **any** order-preserving assignment
of answers to the unresolved region. Extend it with all answers already
forced by the data. The result is a valid service. An inconsistency
would have to lie within the chosen assignment, within forced values,
or across the boundary. In the last case a forced success below an
unresolved point or a forced failure above one would already settle it.
So the geometry left to learn is exactly the original order restricted
to the unresolved points.

## A consequence for symmetry

For incomparable unresolved X and Y, either direction can fail in some
compatible world. For distinct comparable points, one direction can
fail. Thus two different unresolved configurations cannot be certified
equal. If only one remains unresolved, its answer can still take either
value by choosing the minimal or maximal consistent service.

A permutation is therefore proved to preserve the service for **every**
world consistent with the receipts precisely when every point it moves
is already settled and agrees with its image. Fixed points may remain
unresolved. An apparent pattern can still guide where to look. Under
this contract, proving a new symmetry cannot supply the first answer
on a moved, unresolved point.

## How expensive can this be?

Consider n handles with unit prices and a true service that works with
at least k handles, 1 ≤ k ≤ n. The learner sees only the monotonicity
promise. To certify both the minimum launch size k and the minimum
outage size n−k+1, it must observe every configuration of sizes k−1 and k.
Any single missing answer there can flip while preserving monotonicity
and changing one optimum. Conversely, the two layers settle the whole
service. The certificate has exactly

    choose(n,k−1) + choose(n,k) = choose(n+1,k)

readings. This is a certificate size, not a claim that an uninformed
learner always finds that certificate without additional work.

| n | k | Required readings |
|---:|---:|---:|
| 16 | 8 | 24,310 |
| 40 | 20 | 269,128,937,220 |
| 64 | 32 | 3,609,714,217,008,132,870 |

At n = 16 even the certificate exceeds Junction's per-site 4,096 calls.
This example is a separate worst case. It was not one of the supply
sites and does not explain their measured cost by itself.

With an independently justified promise of full permutation symmetry,
one representative per cardinality suffices and binary search locates
the threshold. Guessing symmetry from the same receipts does not earn
that promise. A single changed boundary point is a falsifier.

## A way through, and its cost

A different observation can change the remaining geometry. For example,
a sensor that reports whether X and Y agree can certify equality while
leaving both values open. On two handles let the empty set fail and
the full set pass. Both singleton answers can still be false or both
true after a report of equality. This violates the conclusion above
because the evidence now constrains two points jointly. If implementing
the sensor just reads both answers, a direct observer collecting those
answers obtains at least as much information. Any experiment claiming
an advantage must price that implementation and test the direct rival.

A second route uses a genuine structural constraint. Suppose at most
one handle controls the answer and constant functions are allowed.
If the empty set fails and the full set succeeds, the remaining
hypotheses are dictators, each following one handle. A test now splits
the still-possible controlling handles. Reading only those same two
bits with the broader monotone contract leaves all nonconstant monotone
functions. The difference in inference comes entirely from the promise.

## Verification

[JunctionFreedom.lean](JunctionFreedom.lean) proves the separation
criterion, the exact implication rule between unresolved points and
identity under universal equivalence. [JunctionLimit.lean](JunctionLimit.lean)
proves the two necessary boundary layers for a strictly increasing
integer rank. [Junction.lean](Junction.lean) checks the set relationships
behind the compressed choice of experiments. Run
`python3 -B -W error junction_proof.py` for the FormalGen locks, mutations
and Lean checks. [The independent finite checker](junction_check.py)
also tested 122,880 ordered pairs across all 1,920 consistent partial
three-handle transcripts against all 20 monotone services. Run
`python3 -B -c 'from junction_check import freedom; freedom()'` here.
The extension, permutation corollary, counting and proposed alternative
interfaces are mathematical arguments in this note.
