# What does a detector forget?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions

The learner resolved 17 competing comparisons with three questions.
Its choice generalized to 1,408 of 1,408 directed substitutions.
In FORMULA's circuit model the old arithmetic failed on a pair of
errors the learner picked. The learner inferred a period of two,
stored it in the inherited weights and identified detector equality
on 1,536 of 1,536 constructed tests. In 229 cases equal detector
readings concealed **different logical effects**.

## An alternative to trusting a tie break

Program 4091 in the two [earlier development batches](../learning_the_objects/REPORT.md)
provided 297 accepted markings. The reader recomputed 17 candidate
comparisons with zero errors in its history. The old selection
compared the number of marked records. The new procedure generated
17,126 possible changes by flipping one or two records. It asked
about the change that split the remaining comparisons most evenly,
then repeated on the remaining family.

| Development case, zero based | Changed record indices | Veto result | Remaining |
| --- | --- | --- | ---: |
| 12 | 0, 1 | rejected | 8 |
| 47 | 0, 1 | accepted | 4 |
| 0 | 0 | rejected | 1 |

The selection, questions and replies survived reverse enumeration
and 32 shuffles. With three requests the first cases left 12,
the first separating cases left four, and 64 random orders left
between six and 17. These arms had the same table of alternatives
and case allowance. Scanning the table to choose a question takes
additional work. The learner chose the comparison. The experiment
supplied the minimax question policy and permitted flips.

The [first native edit](comparison.holo) preserved each vertex's
net balance as the criterion. Given a known optimal reference,
another binary marking is optimal exactly when it preserves those
balances. Interior flow is conserved and the source balance is
the transported amount. Agreement between two uncertified proposals
alone is insufficient. The new [transfer](flow.json) used the
student from the previous experiment to supply 128 anchors. All
passed independent maximum flow. Of 1,408 substitutions, 360 were
legal, including 129 that changed an anchor. The original count
got 1,080 decisions right, literal equality 1,279 and the new rule
1,408. Only the new rule was perfect among all 17 candidates.

## What the second edit learned

The [meter](instrument.py) extracts the circuit constructor from
FORMULA's v8 study and anonymously presents the detector coordinates
affected by each individual mechanism. Its bit-packed simulator
drops logical outputs at the port. A second call can only test
whether two chosen calibration patterns have identical detector
responses. This is a software interface separation. It is not
a sandbox against arbitrary code.

The [question planner](observe.py) lifted the ordered additive
summary to measured singleton signatures, then considered the
empty pattern versus one to three records. It grouped the 4,107,271
possibilities by the greatest common divisor of the component
differences. Of these, 1,768 could distinguish the integer rule
from a nontrivial common period. It computed 66,953 differences
explicitly. All other triples had a coordinate of multiplicity one.
Two distinct mechanisms, anonymous indices 0 and 192, had the same
individual signature. Their joint response matched the empty
response. Each nonzero component difference was two. Under the
supplied common additive congruence assumption the only possible
nontrivial period is two. A single random query, and even all eight
fixed random queries, left the period unresolved.

This is a conditional inference. One collision does not by itself
prove a global law of nature. The extension operation was supplied.
The reader identified when the earlier arithmetic failed, chose
the witness, derived the period, wrote it and used it on new
circuits. Synthetic periods 2 through 7 were each identified in
three or four questions. Exact addition remained unresolved after
eight negatives. Three contradictory response patterns were rejected.
The experimenter's binary basis algorithm is enabled only for a
learned period of two. This recovers a known property of the
[Stim error model](https://github.com/quantumlib/Stim/blob/main/doc/file_format_dem_detector_error_model.md#semantics).

## Entire families and the information boundary

The [second edit](congruence.holo) retained the first. Each changed
2,096 parameters, introduced none and preserved all 1,056 target
outputs within 3e-12. They used three and four quaternary digits
respectively, 2,112 gradient rows each and the same channel view.
The previous programs and the rollback addresses also decoded.
The network still needs the interpreter, ancestor and readout
convention. The detector bank itself is stored in the carrier.

Each of 16 held-out settings used one singleton probe per error
mechanism, totaling 207,752 probes. The reader stored a compact
generator of every same-observation change in [detectors.holo](detectors.holo).
For a binary map of rank r acting on n mechanisms each observed
configuration admits 2^(n−r) patterns, with unequal probabilities
in general. Here are the dimensions for the X basis. The two noise
settings have equal dimensions and are not independent discoveries.

| Distance | Mechanisms | Detector rank | Invisible directions | Rank with logical effect |
| --- | ---: | ---: | ---: | ---: |
| 5 | 1,958 | 120 | 1,838 | 121 |
| 7 | 6,605 | 336 | 6,269 | 337 |
| 9 | 14,969 | 720 | 14,249 | 721 |
| 11 | 28,413 | 1,320 | 27,093 | 1,321 |

The [audit](stim_audit.py) independently read physical instructions,
eliminated rows and checked all 197,768 proposed generators. It
replayed 512 deliberately equivalent pairs, 512 single-coordinate
departures from those equivalences and 512 random pairs. Learned
and conventional predictions were both perfect. Unmodified integer
addition and total mark count each got 1,024. In every setting the
logical row added one independent dimension and a concrete
zero-detector, nonzero-effect pattern replayed. The [witnesses](stim.json)
are selected only by the auditor after sealing. The 229 ambiguous
sample pairs are a property of the test design, not an estimate
of the failure rate in operation.

No deterministic rule seeing only the common detector reading
can always predict the hidden effect. This is different from
knowing the two candidate patterns and predicting whether their
effects differ. Can anonymous detector geometry constrain that
second question without ever learning from logical answers?

## Provenance and limitations

[Protocol](PROTOCOL.md) cc7a7583, [three substitutions](substitutions.holo)
4f83fd7f, [first write and questions](questions.holo) ae4e1046,
[second write and transfer](detectors.holo) 3b8ca210. During the
run another Lab change made the generated index and staged index
temporarily disagree. The question and transfer hashes were
committed in the conversation before obtaining paired responses
and before logical scoring, respectively. The Git commits followed
once the index change landed. Flow scoring also began after its
file was frozen but before its Git commit succeeded. No other
agent's files were included. The hashes were

```
questions.holo  7aa661fb1c205f6d4ccc5e39532722190fc39e5c1ba45b7a5625901c953a31ec
detectors.holo  6c7714344a09240085c6467fe165634f09687c7421f094d4ca59db8f89103002
```

All six .holo payloads carry restoration checks on the borrowed
buffers. FormalGen and Lean checked [four conditional statements](Quotient.lean)
on balanced replacement, separation, common divisors and the
impossibility of reading two different labels from one observation.
They do not verify the simulator or the learner implementation.

Use the Lab Python environment for `python -B run.py check` with
the system `python3` on PATH for the installed Stim 1.16.0.
The study uses a classical circuit error model and simulator access
to elementary interventions. It establishes a change of calculation
and the limits of the given observations. It provides no evidence
of access to logical outcomes on unknown physical runs.

carrier: catalytic_tape
geometry: equivalence classes of candidate markings under learned comparisons of observations
tape-native loop: carry the remaining alternatives and their generator through borrowed bytes, uncompute and verify exact restoration
repro: python -B run.py check
hardware dependency: none
