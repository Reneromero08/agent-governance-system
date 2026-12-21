# Duel | Can competing plans generate a decisive experiment?

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B audit_duel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise

Research-Gate: diagnostic representation theorem, exact controls and counterexamples

[Goal](GROWTH_TEST.md) · [Peel](peel.md)

## Decision

A fresh black box has n independent q-valued sensors. Each single sensor
varied from baseline zero attains every answer. Promise there exists a
fixed order reading each sensor once with one programmable q-state
register. Peel did not require that promise. No gates, order, truth
table or protocol feedback are available to the learner.

Produce an exact executable plan AND all legal last choices at every
restriction visited while choosing the least legal last and removing it.
Give the recipient a reusable test of any proposed order, drawing no more
observations. Score the longest forced prefix supported by the learner's
own evidence. A forced decision is not a newly invented learning rule.

## Supplied mechanism

Pay for baseline, singles and pairs, with at most three simultaneous
nonzero inputs in any later experiment. Name a reading by its output
when acting alone. A possible last update must be the same map against
every possible single reference. Keep every such candidate. Compare
the first two by running their proposed actions in both orders on
virtual states. Generate the first disagreement in lexicographic
(state, first value, second value) order. If it exists, find the least
third sensor that can prepare the state, instantiate the experiment
by inverting the singleton observations, and reject every contradicted
prediction. Repeat on survivors. Never require the teacher to identify
a failed step. If the actions commute, predict that all remaining
candidates are legal. The final two sensors are interchangeable.
This tie rule needs proof or a counterexample.

Save the induced experiment or equality indexed by both entire normalized
maps through .holo, including within-device reuse. Relabel the baseline
output to zero by swapping, use no other output alignment. Replay a
compiled test only on the exact same normalized maps. Do not carry
device answers. Count setup, observations, state preparations, simulation,
archive, verification and execution separately.

## Falsification

A recipient must reconstruct each menu using only paid data. Independently
compute every legal last along the selected path by propagating all
simultaneous output pairs with a candidate reading present versus reset,
in the actual hidden controller. Allow arbitrary alternative encodings
and orders. On small systems inspect every subset cut on the full truth
table and compare all valid orders with the learned order test. Check
64 random assignments on each large system. A single wrong menu, wrong
prediction or unjustified exclusion in the promised class rejects the
claim. Seek a case where pairwise precedence alone loses information.

Remove the carried library and resynthesize every test. Separately remove
experimental comparisons, reporting the pair candidates at the same
restrictions, and use the fixed virtual probe (1,1,1) instead of finding
a disagreement. A fixed probe that cannot separate two hypotheses on a
noncommuting pair leaves that decision unresolved. Compare with direct
sparse enumeration through support three, charge its grid analytically
and use full residual checks where feasible. No performance promotion
or tuning. A simpler planner may simulate the same experiments exactly.
A linear sequence of decisions is not evidence that learning compounds.

## Frozen cases and budget

Use Random(1007101) continuously. Each world shuffles sensors, then
independently shuffles the nonzero symbols of each sensor, then shuffles
output names. Make gates before those shuffles. Start with all 81
binary maps on three symbols with two-sided identity 0, remaining four
cells in lexicographic order. Repeat each as a five-sensor fold. Next
use four blocks in order (n,q) = (6,3), (17,4), (39,3), (96,3).
Each block has a repeated commutative map with nonzero product 1 only
on (2,2) and 0 otherwise, modular sum, a repeated uniform random map,
and a new independent uniform random map per step. Random maps have
identity 0 and draw nonzero-argument cells only, uniformly in tuple
order. Then ordered permutation composition on three objects using
lexicographic names with n=6 and n=21, q=6. Lastly include an explicit
broken promise, four inputs over three symbols with sum increased by
one only at the all-ones input. Check it against unaltered sum with
identical wiring. Keep it outside the promised score. Random(1007201)
for dense checks. Small means n at most six. One census, no retries or
filtering. Per device cap 100,000 distinct probes, one comparison per
discarded candidate plus one per nontrivial restriction for a tie,
at most q cubed virtual trials per comparison. Record unresolved cases.
Stop on a counterexample. No optimization on this stream.
