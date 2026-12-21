# Cedar | When feedback is unavoidable

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B audit_cedar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic exact query theorem, constructive induction and adversarial checks

[Plan](CEDAR_TEST.md) · [Prior limit](chime.md) · [Controller](cedar.holo) · [Receipts](cedar_stream.json)

**The Compass learned a way to ask whether a previous discovery works
somewhere else.** It predicted all 959 small services and reconstructed
all 14 larger ones. Relearning from scratch exhausted the budget on eight.
A direct implementation matched every live query. Erasing the rules
and synthesizing them again recovered both. This adds **zero verified
irreplaceable inventions** to the autonomous chain.

There is a stronger result about feedback. On 256 switches, any exact
solver within our budget needs at least 19 batches on some service.
Even with every action available immediately, no single list of
experiments works at this price. This is a worst-case theorem about
information. The Compass did not independently cross 19 walls.

## One question becomes another

The only physical question is which subset of the switches to turn on.
The answer is one bit. After disconnecting, predict the answer on every
subset. We supplied the promise of a monotone AND/OR formula using each
relevant switch once, a greedy search for a minimal success M, a language
of candidate tests and combiners, recursive decomposition, and the
mechanism for storing and challenging disjoint alternatives. No wiring
or naming convention crossed sites.

In [122 simulated worlds](cedar_induce.py) through four switches, the
learner considered 192 first rules. One survived. Using the entire
successful set as anchor left none. For each member i of M, turn on
all of M except i and vary the outside switches Z. Call this answer
gᵢ(Z). On an arbitrary input with pivot bits xᵢ the rule predicts

    f(x,Z) = AND over i of (xᵢ OR gᵢ(Z)).

Suppose the minimum is A and B, and the real circuit is
(A AND B) OR (C AND D). With B on and A off, the learner recovers
C AND D. With A on and B off, it tries C and D together. This one
success lets it reuse the entire component for B. General circuits
can have alternatives covering only selected groups of pivots.

Of 1,280 second rules, two survived 346 simulated comparisons.
For a component C of one replacement function, try either a minimal
witness of C or all its inputs on a new function, with other outside
inputs off. Call the result seen. If r is the recipient's answer with
C's inputs disabled and c is C's value, the new prediction is

    r OR (seen AND c).

The first surviving test won by fixed order. The second changed the
actual query sequence on 11 of 14 cases with exactly equal cost and
success. Both are valid. The [learner](cedar.py) creates the actual
subproblems, discovers their scopes and decides which components to
attach. The controller traveled through .holo. The harness separately
saved and reopened each completed machine in memory before testing.

## Why it generalizes

Trace a minimal success down the hidden formula. At AND it needs both
branches. At OR exactly one branch contributes, since leaves are
disjoint and redundant ones could be removed. Split each unused
branch at its top ORs into independent alternatives. Each alternative
can replace precisely the pivots below its fork. These sets are
nested, equal or disjoint. At fixed Z, each successful alternative
removes the need for all pivots below that fork. What remains is a
conjunction. The single-deletion experiment tests exactly whether
that pivot is still required.

Thus each gᵢ is an OR of whole alternatives. An alternative is present
unchanged or absent, and all other inputs can be set to zero. A single
witness detects membership. Disable previously learned supports and
recurse on the remainder. Alternatives serving every pivot are separate
top OR components. The remaining spine is a single pivot or an
AND-rooted component, witnessed by M. This closes the induction.

Each relevant switch enters as a pivot once. At most n+1 calls to
the recursive builder, including empty ones, use at most n+2 probes
each before sharing tests. Charge a sharing test to its recipient
pivot and one pivot of the earlier disjoint component. These pairs
never repeat. Hence B = (n+1)(n+2)+n² bounds even requests before
memoization for the mathematical procedure. The implementation also
has a two-million-request guard, inactive on the tested sizes.

The [independent checker](cedar_check.py) rebuilds a formula from the
nested groups. It compares support and every pair's lowest common
AND/OR gate with the hidden formula. This identifies the reduced tree.
At an OR root the graph of AND pairs splits into the child components.
At an AND root its complement splits instead. Recurse to singletons.
This certifies the represented function under the promise. Literal
interpreter checks are exhaustive through five switches and sampled
above that.

## Feedback under arbitrary replanning

Every nonempty proper subset S is individually indispensable for a
fixed questionnaire. Take i inside and j outside S. Compare i with
i AND j. Wrap both functions with each remaining switch using AND for
members of S and OR for nonmembers. They disagree exactly at S. This
uses permission for irrelevant variables. The endpoints are known.
Even a fixed order with early stopping must reach its last required
question on some input.

For adaptive batches, retain an undecided tail. A batch of m new
readings misses some bit pattern on k = bit_length(m) fresh switches.
Wrap the tail in a ladder of AND for pattern ones and OR for zeros.
All those readings are determined before deciding the tail. Only
the missing pattern passes through. Apply this to every batch,
ignoring repeats, while at least two switches can be reserved. With
two left, AND and OR tails still disagree somewhere. This constructs
a consistent adversarial transcript for any exact deterministic
policy, including one that chooses when to stop. Therefore some path
must spend at least n−1 total units of k. This argument does not
cover a permitted probability of error.

The cheapest positive k costs 2^(k−1) probes, and zero costs zero.
These costs have nondecreasing differences. Distribute n−1 units as
evenly as possible across r batches for a lower bound on probes.
For fixed r this eventually exceeds any polynomial budget.

| Switches | Budget B | Batches required in worst case, at least | Cost floor with one fewer batch |
|---:|---:|---:|---:|
| 12 | 326 | 2 | 1,024 |
| 32 | 2,146 | 3 | 49,152 |
| 96 | 18,722 | 8 | 45,056 |
| 256 | 131,842 | 19 | 172,032 |

The small unrestricted planner branches on every informative subset,
using exact feasibility on both answer sets and the binary counting
bound. The fixed requirement was checked by pairs for every interior
point through five. The live procedure spends some redundant probes,
including endpoints.

| n | Functions | Live worst | Optimal adaptive worst | Fixed |
|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 0 | 0 |
| 2 | 4 | 4 | 2 | 2 |
| 3 | 17 | 7 | 5 | 6 |
| 4 | 100 | 11 | 8 | 14 |
| 5 | 837 | 17 | unscored | 30 |

## Transfer and cost

| Panel | Live readings in order | Relearning each replacement | Live maximum recursive depth |
|---|---|---|---:|
| 12 | 73, 51, 65 | 117, 84, 177 | 4 |
| 32 | 305, 385, 193 | cap, cap, 312 | 12 |
| 96 | 2,084, 2,533, 2,525 | 11,191, cap, cap | 17 |
| 256 | 14,674, 13,614, 17,475 | cap, cap, cap | 23 |
| Pairs 12 and 32 | 64, 409 | 304, cap | 16 |

The 3,584 independent request draws included repeats and acquisition
overlap. There were 3,533 distinct new settings counted within sites.
All agreed. The 3,027 sharing checks attached 1,536 additional roles.
Depth 23 is a call stack measurement.

| Arm | Finished | Readings | Sent bits | Cache hits | Completed packet bytes | Acquisition CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 14 | 54,450 | 12,445,340 | 367 | 85,070 | 1.894 |
| Direct | 14 | 54,450 | 12,445,340 | 367 | 83,908 | 1.854 |
| Substitute | 14 | 54,450 | 12,445,340 | 367 | 83,908 | 1.883 |
| Relearn | 6 | 451,593 | 106,147,800 | 2,669 | 11,853 | 15.859 |

Each received bit also costs one bit. Every paid answer passed through
a nonzero XOR disturbance of a borrowed byte with exact restoration.
The machine packets use the Lab geometry envelope. The controller
alone was 1,639 bytes. Synthesis used 1,754 simulated truth bits
and 0.013 CPU s, repeated cold for the deletion control. Live
archive, structure checking and prediction took 0.014, 0.175 and
0.150 CPU s. Direct took 0.010, 0.177 and 0.144. Substitute took
0.009, 0.172 and 0.145. Relearning took 0.003 and 0.022 for archive
and prediction on completions, with literal checks only. Its identical
query cache remained available. It interns outputs after relearning.
All eight failures exhausted the paid cap. Full record run including
controls, census and serialization used 23.23 CPU s and 420,704 KiB
peak RSS. Timings are single process observations. Only deterministic
evidence is compared byte for byte.

## The failed assumption and the price of checking it

Majority of three switches fooled the learner. Its model was
A OR (B AND C). All seven paid answers agreed. A alone was never
asked. The learner did not flag its mistake.

**Post-run deduction, no extra acquisitions.** For an arbitrary
monotone service, test every minimal success and maximal failure of
the proposed model. Every other setting is forced by monotonicity.
Conversely each such boundary point can be flipped alone while keeping
monotonicity. An omitted point leaves two compatible answers even
with full adaptive replanning. Thus the exact additional cost along
a confirming path is the number of untested boundary points. If a
test fails, the model is refuted and repair may cost more.

The [boundary audit](cedar_limit.py) computes the two counts from the
reloaded representation. AND multiplies counts of minimal successes
and adds maximal failures. OR does the reverse. Disjoint inputs justify
the products. Irrelevant switches are off at minimal successes and on
at maximal failures. A sensitivity pass counts already paid points.
We checked both counts and generated sets against all 959 small
functions. The audit gives an explicit missing point for every larger
site and isolates exactly A alone on the majority example.

Site 11 used 13,614 readings. Only ten were among 593,446,409,443
boundary points. Even with its exact model in hand, confirming this
behavior under monotonicity alone needs 593,446,409,433 more readings.
Seven of 14 sites could afford full confirmation with the remaining
budget. The other seven could not. This is about confirming behavior,
not identifying the internal implementation.

## Replay and scope

Run beside this report with assertions enabled.

    python3 -B audit_cedar.py check
    python3 -B cedar_limit.py
    "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B cedar_proof.py

The [Lean file](Cedar.lean) and [FormalGen check](cedar_proof.py)
verify seven supporting lemmas covering deletion, Boolean reuse,
ladder passage, split cost, hiding a tail from one batch, and both
directions of the monotone boundary certificate given finite coverage.
A changed statement failed the lock. Tree decomposition, the multi-batch
argument, counts and Python implementation remain outside the proof.

Next test whether the learner can derive challenges from its own
predictions, preserve alternatives and choose which distinctions
matter to a downstream job when complete verification is impossible.
Compare with a direct planner using the same monotonicity information.
No further tuning on this panel. Software only, no hardware dependency.
