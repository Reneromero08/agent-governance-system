# Why the reader may look after every reply

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel

The calculation concerns **one reader selected in advance, one
finite run and one fixed true translation**. The reader can release
the move, forecast and map at different times. The target is at most
1% probability of any false release during that run.

## An internal check on a translation

Condition on the full observable history, the first token u and the
current phase tag. A proposed translation d splits the eleven possible
replies into a group of four neighbors and a group of seven other
edges. For the true translation require that each group is uniform
within itself. Either group can have any probability, including zero.
That probability can depend on all information available at this time.
The number and timing of incompatible replies are unrestricted.

Choose strictly positive weights q on the eleven possible replies
before learning the actual reply v. Let G be the group containing v
under d. Multiply the capital against d by

```text
F(d,v) = |G| q(v) / sum(q(w) for w in G).
```

For instance if the proposed group contains four replies with weights
15, 1, 1, 1, a hit on the first returns 60/18 and a hit on any of
the other three returns 4/18. Their uniform average is one. For
any weights and either true group the same cancellation gives one.
The mixture over the two groups therefore also gives one. A predictor
can be wrong about the clock, unreliable, or trained on past replies
without invalidating this step. It cannot see v before setting q.

This is the point of the test. A translation can allow arbitrary
changes in how often the two groups occur. If the predictor repeatedly
distinguishes members *within* one of them, that counts against the
translation. A predictor unable to make these distinctions may simply
fail to release anything.

## Stopping and simultaneity

Start each account at one. At a node in the finite tree of possible
histories let p be the probability of reaching it and w be p times
the capital against the true dictionary. The previous calculation
implies that the children's w values sum to the parent's w. This also
holds at a split that merely reveals the next question or tag, where
no capital changes. A conservative payout can only decrease that sum.

Stop counting a path the first time its capital reaches K. At each
first hit, K times the path probability is at most w. These nodes
have disjoint descendant sets. Summing upward, the probability of
ever hitting K is at most 1/K. This includes all inspection times
through the horizon. A nonempty unanimous release can be wrong only
if the true dictionary has been excluded. The same event covers
every output. One true dictionary needs protection regardless of the
number of alternatives.

For one account use K = 100. For five accounts start one at each of
32, 64, 96, 128 and 160 completed probes. Each can be treated as a
unit account held flat until its start. Use K = 500. The total
probability of any hit on the true map is bounded by 5/500. Keeping
only the best of five starts while still using 100 would spend a
larger risk allowance. The reported comparisons concern separate
rules. Selecting a favorable rule afterwards is outside this bound.

The guarantee addresses the unconditional probability of a false
release in one run. It gives neither certainty nor a guarantee of
1% errors among answered cases. The probability of any error across
an entire collection of trials is a different quantity.

## Exact numerical check

For each distinct factor a/b compute an integer k satisfying

```text
2^k <= (a/b)^4096 < 2^(k+1).
```

Verify both inequalities with integer powers, moving negative powers
to the other side. Accumulate k in a signed 32-bit array. Its checked
maximum magnitude is below the machine bound for 192 draws. A sum
of 27,214 is sufficient for 100 and 36,724 for 500. Rounding down
can delay exclusion. It cannot produce an exclusion ahead of the
exact product. For multiple starts subtract the least cumulative
sum at eligible starts. The largest gain is the difference from
that minimum. [The independent audit](audit.json) built the true
groups directly from endpoints, used separate products for all
starts and compared exact with rounded exclusion times.

[Lean](Trust.lean) verifies the ticket identities and recovery of
incidence from a known tagged law, the group-sum inequalities, the
finite first-hit tree argument, the five-account inequality, the
implication from a false unanimous decision to a missing true map,
the running minimum identity and the ambiguity of equal records.
Probability and capital can be scaled by a common denominator on
the finite rational trees here. In the group lemma B is the parent
capital weighted by the probability of taking the group. Each x
holds a forecast weight and the child probability-weighted capital.
Arbitrary branching is represented by binary additions. The
conditional-uniform premise, the translation of the sampling model
into those inequalities, and the connection to the Python
implementation still require the reasoning and checks above.

## A concrete boundary

If replies are biased within a true group, the factor can have
conditional mean greater than one against the actual dictionary.
Consider a sensor wired to report the law of a second dictionary.
Any algorithm with the same input and randomness receives the same
record as in an honest run with that second dictionary. When the two
correct actions differ it cannot reliably choose in both worlds
without extra information. See [the paired cases](misreport.json).

## Next step

Test a specified bound on within-group distortion and adjust each
payout for its worst permitted conditional mean. Compare both risk
and the resulting cost in decisions withheld.

carrier: catalytic_tape
geometry: dictionaries partition each next reply into four neighbors and seven other symbols
tape-native loop: borrow sign bits, apply pi shifts, extract phase and readings, undo and verify
repro: python3 -B run_confidence.py check
hardware dependency: none
