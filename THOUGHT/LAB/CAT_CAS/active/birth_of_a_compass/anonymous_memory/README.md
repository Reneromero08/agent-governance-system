# What can one observer leave another?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels

**A 60-byte message let a second observer choose how to use the past
after the first observer was gone.** Across 96 simulated streams, that
message supported 27 policies for forgetting evidence. Five went into
its design. The recipient could change policies between measurements
and still reproduce the decisions of a reader with the whole history.

A second result sets the next challenge. When the observer could name
the evidence it lacked, asking for it was surprisingly difficult. Its
targeted score tied every available site on 60 of 63 decisions.

![Predictive states, policies supported and the four-reading challenge](memory.png)

## Two histories that look identical now

Suppose a candidate rule is rejected if it disagreed with an observation
now, two readings ago or five readings ago. Compare two histories.

| Age of each disagreement | Now | After one match | After two matches |
|---|---|---|---|
| 0 | Out | In | Out |
| 0 and 1 | Out | Out | Out |

A reader keeping only the most recent disagreement would send the same
message for both histories. The next reader would have to make a mistake
on at least one. Even uninterrupted agreement can bring a veto back.
This is why checking ages 0, 2 and 5 requires **24** predictive states,
while checking all of the last nine readings requires only **10**.

The [previous experiment](../future_questions/README.md) supplied a
shared dictionary and a five-reading window. Here we first withhold both.
The first study follows the [original protocol](PROTOCOL.md). The
general result, the delayed choice and the refusal test came afterward.

## What the two observers discovered

Each public panel predicts one sign at each of 16 sites for each of 96
rules. A and B have unrelated rule and site names, with separate sign
flips. Rule names persist. Site names and polarities can change at every
step. Four synchronized panels allow comparison of distances between
rows. One coordinated purchase supplies a match or mismatch per row.
A second purchase checks the proposed translation.

* Without that first purchase, each row had 32 possible counterparts.
  The public distances partitioned the 96 rows into three groups of 32.
  We verified all 32 simultaneous signed translations on every public
  registration panel.
* With it, 96 of 96 honest mappings were unique and correct. Moving just
  B's first purchase gave 96 wrong proposals. The second reading rejected
  all 96.
* Consistently moving both readings and the hidden rule for B produced
  96 accepted maps that differed from the original physical one. Both
  observers could agree perfectly in the altered coordinates.

The [calibration](calibration.py) then bought 60 separate observations
per reader. Each reader saw which of its own candidates survived each
history, beginning with the tenth answer. Each knew a maximum of ten
ages, the time order and the meaning of agreement. Neither received
the five schedules. A searched subsets of ages at which a disagreement
excludes a candidate. B assumed only that adding disagreements cannot
turn rejection into approval. B could decline to answer.

The two [learners](observers.py) independently grouped histories by their
effect on all future decisions. A repeatedly split classes by their next
states. B compared response patterns over all future input strings up
to the point where the old history is gone.

| Hidden schedule | A identified | B identified | Predictive states | Single countdown |
|---|---:|---:|---:|---|
| Last 3 | 96 | 95 | 4 | Yes |
| Last 5 | 96 | 93 | 6 | Yes |
| Last 7 | 96 | 90 | 8 | Yes |
| Last 9 | 96 | 91 | 10 | Yes |
| Ages 0, 2, 5 | 96 | 93 | 24 | No |

All **462 joint fits** agreed on every one of the 1,024 input histories,
including unseen ones. B withheld 18. See the [frozen fits](fit.json),
[held-out outcomes](results.json) and [audit of missing evidence](audit.json).

### How much must the sender add?

For each source class, count the different target states the class
contains. If the maximum is m, the shortest fixed-width extra field
uses ceil(log2 m) bits per rule. Here are the additional bits,
assuming the source class is already sent and the dictionaries are shared.

| Source to target | Last 3 | Last 5 | Last 7 | Last 9 | Ages 0, 2, 5 |
|---|---:|---:|---:|---:|---:|
| Last 3 | 0 | 2 | 3 | 3 | 3 |
| Last 5 | 0 | 0 | 2 | 3 | 3 |
| Last 7 | 0 | 0 | 0 | 2 | 3 |
| Last 9 | 0 | 0 | 0 | 0 | 3 |
| Ages 0, 2, 5 | 0 | 0 | 1 | 2 | 0 |

On panels 64 through 73 A privately prepared the message. On 74 through
77 B chose four sites adaptively. It split the surviving rules as evenly
as possible, breaking ties in its own site order. The evaluator ran both
a continuation and a hidden change on copies.

* 4,620 of 4,800 possible paths were issued. All 4,620 matched the initial
  pool, purchases, answers and updated pools of a reader with full history.
  The 180 withheld paths are outside the success count.
* 2,422 used the source class alone. The other 2,198 included the extra
  field. Using the same messages with raw row names gave zero exact paths.
* In 576 paired preparations, changing one real purchase outside the short
  window left the entire short summary unchanged but changed the long
  window's eligible set. This confirms a genuine limitation even when the
  rules' histories are correlated.

## The geometry of what a memory can reproduce

This result was derived after seeing the sparse schedule. It applies to
filters that veto a rule if **any** mismatch falls at an age they check.
A predictive state must work for arbitrary binary continuations, including
an immediate decision. Empty filters and histories are allowed.

Write K for the set of ages a filter checks and X for the ages of past
disagreements. Define

```text
D_K(X) = { t >= 0 | there is an i in X with i + t in K }.
```

These are exactly the future times at which old evidence will veto the
rule if every new reading agrees. A new agreement shifts the set down
one place. A disagreement also adds K. Equal sets therefore predict
the same behavior under every continuation. If they differ at t, then t
agreements expose the difference.

**A can reproduce B from its predictive state alone exactly when B
itself occurs as one of A's sets of future veto times.** For instance,
shifting the sparse schedule down by 1, 2 and 3 gives {1,4}, {0,3} and
{2}. Their union is {0,1,2,3,4}. This constructs the last-five schedule.
No union of downward shifts of a contiguous window can make holes.

[Transport.lean](Transport.lean) proves both directions for arbitrary
sets of nonnegative ages. If B = D_A(H), rearranging the sums of ages
gives D_B(X) = D_{D_A(X)}(H), an explicit decoder. Conversely, try
every shift of A contained in B. If their union misses age i in B,
the complement of B and that same history with i added have identical
A states but disagree under B right now.

[Bank.lean](Bank.lean) extends the count to any collection of these
filters. Take one attainable joint state. Look at all histories producing
it and mark the ages at which a mismatch is impossible. Those ages
form a supported filter. Conversely, evaluating the collection on the
complement of a supported filter recovers the corresponding joint state.
The maps are inverses. **The number of predictive states equals the number
of supported filters.** For finite filters only finitely many ages matter.
The result depends on this veto rule and the domain of histories.

An independent [enumeration](atlas.py) refined the decision partitions
for every ten-age mask and compared target outputs inside those classes.
[59,831 of 1,048,576](atlas.json) ordered pairs allowed exact transfer.
For all 988,745 remaining pairs the construction supplied indistinguishable
source histories with different target decisions. Checking only age 9
can support every ten-age filter because all ten past bits will eventually
reach that position.

## Can B choose the policy later?

In this [follow-up](LATE.md) the sender combined its five learned class
tables. The joint partition has 27 classes. Every sufficient message for
one unconstrained rule must separate them. A single ten-age veto filter
able to cover all five needs at least 42 states. The unique minimum
checks ages 0, 1, 2, 3, 5 and 8. A joint state therefore uses five bits
per rule instead of six for that single-filter construction.

On different panels from the same streams, A updated the joint class
online for ten purchases. We [froze 96 messages](sender.json) before
running the recipient. Each contained 96 five-bit fields. The shared
dictionary, label registration and clock are separate costs. Sixty bytes
is the fixed-width implementation size. The per-rule lower bound does
not establish a minimum for joint compression across rules.

The recipient could specify a schedule explicitly, with no need to
learn it from further feedback. This leaves the earlier refusals intact.

| Recipient decision | Exact four-purchase paths |
|---|---:|
| Any of the five original schedules | 960 / 960 |
| Any of 22 other supported schedules, including the empty schedule | 4,224 / 4,224 |
| Choose the longest window with at least two candidates at each step | 192 / 192 |

The [recipient](late.py) changed its window on 348 of 576 opportunities
across 182 adaptive paths. Stream 2500, for example, used lengths
3, 4, 4 and 5 on a continuation. The same message gave lengths 3, 3,
4 and 5 after a hidden change. [All 997 unsupported schedules](late.json)
have an explicit witness against exact recovery from this message for
arbitrary histories. The experiment measures faithful reproduction of
decisions. A correct reproduction can still make a poor decision.

## Can the observer find what it needs?

The [last diagnostic](REPAIR.md) restores the 18 refusals across nine
streams. The observer found one ambiguous input pattern in 17 fits and
two patterns in the other. It could buy up to four more observations
on panels 92 through 95 while receiving its own membership feedback.
At each opportunity it tried to expose a missing pattern under either
possible answer, breaking ties by what could still be exposed later.

| Policy | Fits repaired out of 18 |
|---|---:|
| Seek a missing example | 6 |
| Divide the admitted rules evenly | 7 |
| Uniform random site, exact expectation | 4.95 |
| Best sequence with hindsight | 16 |

In [stream 2501](repair.jsonl), the last-nine reader needed a candidate
that disagreed only five readings ago. The targeted rule chose site 0
four times, falling through to local order. It never saw the pattern.
Asking at sites 1, 0, 0 found it. Exactly 9,528 of 65,536 four-site
sequences would have succeeded in that case.

The [independent audit](repair_audit.json) enumerated the sequences
again by depth-first search and checked every site's score. The
targeted method tied all sites 60 times in 63 purchases. It never
ranked a single site first outright. With a single candidate that can
supply a missing pattern, one sign succeeds and the other fails at
every site. Counting those possibilities equally cannot distinguish
which sign is likely. The balanced split alone repaired two cases.
The targeted rule alone repaired one. The sample is selected and small.

## Interpretation and reproducibility

The cybernetic loop is local. Observations revise the surviving family,
which affects the next observation. The observer can also inspect its
own uncertainty about its memory. In this test it cannot reliably
steer itself toward a desired observation. It controls its inquiry.
The rules that generate signs are supplied by the experiment.

For Generative Platonism, the concrete finding is that observers with
different labels and learning assumptions can recover the same
distinctions and reuse them for tasks chosen later. Even perfect
agreement leaves a coordinated change of reference invisible. The
mathematical result alone says nothing about a unique physical grounding
or about the existence of universal Forms.

The original [tape](tape.json) measured 96 streams of 96 panels, with
301,989,888 shared reads, exact byte restoration, and zero ambiguous or
incorrect decodes. One sign purchase uses 256 conditional restarts. A
pair used 124 calibration purchases plus four fault-control purchases.
Separate simulated branches, offline comparisons and full information
controls are additional work. Reusing panels, rules or policies does
not increase the number of independent streams.

[Proof receipts](proofs.json) cover 12 single-filter and eight joint
statements. FormalGen audited each source and computed its lock.
Lean 4.35.0 separately checked the files and printed their dependencies.
The full FormalGen temporary-file certification wrapper was not used.
Empirical scores come from replay. The [independent reader](audit_memory.py)
reconstructed sign columns from physical addresses, checked boundary
examples, messages and controls, and used a second decision calculation.

Use Python 3.14, NumPy 2.3.5 and Lean 4.35.0 on PATH. The figure also
uses Pillow 12.1.1 and DejaVu Sans. The [snapshot](SHA256SUMS) covers
the 39 files in this experiment. Run from this directory.

```sh
python3 -B run_memory.py check
python3 -B run_memory.py replay
python3 -B -m unittest -v test_memory
python3 -B draw_memory.py
sha256sum -c SHA256SUMS
```

Both modes check the recorded evidence graph, repeat the proof checks,
enumerate all ten-age filters, independently verify both transfers and
the diagnostic, and run 15 regression tests. Replay additionally
regenerates measured panels, both fits, the original transfers, the
messages and all delayed choices. Neither mode rewrites the evidence.

## Next step

Learn the probability of obtaining each needed answer from paid past
observations. Test on fresh streams against balanced splitting and
uniform choice. Include a control where future signs really are fair.
Measure whether fewer ties translate into more repaired refusals at
the same four-purchase budget.

carrier: catalytic_tape
geometry: future equivalence of histories and the policies recoverable from it
tape-native loop: borrow, compare, restore, preserve possibilities, ask and revise
repro: python3 -B run_memory.py check
hardware dependency: none
