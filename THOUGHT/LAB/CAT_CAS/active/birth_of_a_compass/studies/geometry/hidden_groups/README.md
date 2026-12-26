# Can the Compass discover the geometry of its own ignorance?

**It can sometimes prove that no available comparison will work.**
The Compass identified 119 of the 120 such worlds. In 86 other worlds
a comparison existed but the budget ran out. Those two kinds of
abstention call for different actions. One needs a different instrument
or a new assumption. The other may need more readings.

The distinction comes from an **added, paid calibration signal**.
We hid which inputs shared a reversal. We supplied the law that a
shared reversal channel also carries a common fluctuation. The learner
had to infer the wiring. It never learned that law from the task.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A map of what remains possible

[Self-calibration](../../instruments/self_calibration/README.md) showed how a pair
where two forecasts **agree** can calibrate a pair where they
**disagree**. Both pairs must share an unknown fixed reversal.
We call a group containing both roles mixed. Knowing a mixed group
lets the observer distinguish the forecasts in the noiseless limit.

Here a handle gives access to one anonymous pair of opposite states.
There are six handles and 203 ways to group them. With only the
ordinary readings, all 64 noiseless sign patterns are possible under
**either** forecast when the grouping is unknown. In particular, each
handle could have its own reversal.

The [instrument](laboratory.py) adds a synchronized binary pulse on
each tick. Each hidden group draws an independent fair bit. A handle
sees that bit through its group reversal and a private fixed offset.
The pulse contains no forecast label. It costs one reading per handle.

```text
raw(i,t)     = offset(i) XOR reversal(group(i)) XOR pulse(group(i),t)
profile(i,t) = raw(i,t) XOR raw(i,first)
```

The second line removes both fixed terms. For example, 0010 and 1101
have identical profiles. A third history 0011 differs on the last tick,
so it cannot belong to their group under this law.

The [observer](observer.py) keeps **every partition obtained by
splitting equal-profile classes**. This family is the geometry of
the remaining uncertainty. Each further tick can split a class.
It can never join two classes that already differ.

- If every class has one role, every compatible partition has that
  property. No remaining grouping permits the reference to calibrate
  the question. This conclusion does not require knowing the full map.
- If a class has both roles, at least one compatible grouping permits
  calibration. A grouping with all handles separate still fits. A match
  is statistical evidence for a link. It cannot certify one in finite time.

At 12 ticks, 119 families excluded useful links. The other 693 still
allowed both possibilities. The true partition survived in all 812
families, with a mean of 12.20 candidate partitions per world. The
point estimate groups equal profiles together. It recovered **810/812**
true partitions and classified the existence of a mixed group correctly
in **811/812**. The point estimate and the surviving family answer
different questions.

## Registered run

[Protocol](PROTOCOL.md) was committed as `d820f68b` before measurement.
Four seeds per partition give 812 fresh worlds, 692 mixed and 120 pure.
The learner sees 6,000 honest episodes from three pairs. It freezes two
tied forecasts. In a randomly ordered menu the learner recovers four
agreements and two disagreements from anonymous previews in all 812
worlds. Four further physical starts are reserved for forecast loss.
The evaluator alone knows the physical identities and true grouping
except in the free-map control.

The learner selects the first agreement-disagreement link in visible
order, measures the agreement first and corrects the disputed reading
using [the earlier stopping rule](../../inquiry/when_to_stop/README.md). Each tick
costs six observations from a joint limit of 128. Twelve ticks leave
56 observations for both stages. The evaluator reuses the same underlying
world and ordinary votes in every condition. Every registered threshold
passed. The controls and shorter widths use the same forecasts and
choice rule.

| Condition | Exact map | Mixed status correct | Right | Wrong | Withheld | Mean cost | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free true map | 812 | 812 | 692 | 0 | 120 | 38.13 | .8922 |
| Assume one group | 4 | 692 | 505 | 307 | 0 | 44.34 | 1.0674 |
| 4 ticks | 469 | 759 | 670 | 75 | 67 | 65.04 | .9310 |
| 8 ticks | 786 | 808 | 688 | 3 | 121 | 86.34 | .8942 |
| **12 ticks** | **810** | **811** | **607** | **0** | **205** | **109.34** | **.9054** |
| Independent pulses | 4 | 124 | 2 | 0 | 810 | 72.25 | .9997 |
| Permuted pulse rows | 40 | 628 | 383 | 220 | 209 | 108.99 | 1.0446 |
| 2% pulse bit flips | 277 | 655 | 471 | 0 | 341 | 100.91 | .9266 |

Right means recovering the binary cut on all 16 states up to polarity.
Each primary answer also matched the separately trained controller.
Loss is expected mean squared error on the four untouched starts, with
1 for withholding. Eight ticks gave the lowest observed loss among the
blind policies. Better mapping consumed readings needed to act.

**Where a comparison existed**, all 692 primary choices shared a true
channel. The Compass answered 606 correctly (87.57% of 692), made
0 errors in those 606 answers, and reached the budget limit 86 times.
Assuming one group got 447 right and 245 wrong in these same worlds.

**Where no comparison existed**, it withheld 119/120 times. In
[seed 1688500](records.jsonl#L786), handles 1 and 2 (zero-based)
belonged to different groups but their raw histories both read `4ba`
in hexadecimal. Their actual reversals happened to agree. A correct
forecast hid a false inference about the instrument. The other map
error, seed 1645000, left the chosen link intact. Zero observed wrong
forecasts does not give a zero error guarantee.

**When the assumed law broke**, permuting the authentic histories
preserved every profile and multiplicity but led to 220 wrong answers.
Corrupting 2% of the calibration bits excluded the true grouping in
534 worlds. The same rule then dismissed 156 genuinely mixed worlds
as having no useful link. The certificate requires clean shared pulses
on the very channels used by the task.

## Proof and follow-up checks

[Hidden.lean](Hidden.lean) proves the compatibility equivalence and
the negative certificate for arbitrary handle and group types. It
also proves the singleton alternative, exact recovery under distinct
normalized group pulses, and the reversal identities. In each of the
120 pure worlds the [tests](test_hidden.py) exchange forecasts and flip
just the disagreement groups. Adjusting the private offsets leaves
the calibration panel and every noiseless task bit unchanged.

Two independent groups match with probability `2^(1-t)` after t ticks.
At 12 ticks this is 1/2048 per pair. With k groups and m possible
profiles the probability of exact recovery is the product of
`(1-j/m)` for j from 0 to k-1. Averaged uniformly over the 203
partitions it is 99.794%. The [post hoc calculation](certificates.py)
also counts accidental mixed links on pure partitions by inclusion and
exclusion. At 12 ticks that risk averages 0.181%.

In a separate [prefix replay](certificates.json) all 119 negative
certificates appeared by tick 11, including 95 by tick 5. Stopping on
the first such certificate would save 5,424 individual observations
across these worlds without changing any decision. The main table
charges every registered tick.

## Reproduce

[Results](results.json) include separate mixed and pure counts,
conditional errors, controller agreement and loss. [Records](records.jsonl)
store each seed, hidden map, previews, roles, pulses, votes and scores.
Hexadecimal strings start with the earliest bit at the low end.
Outcome fields give answer, cost, reason, estimated partition, chosen
link and family size. Sensor checks cover 207,872 cached rows, 51,968
old phase trials and 116,928 pulse cells including independent controls.
The phase meter disturbs borrowed state and verifies byte restoration
with matching SHA-256 digests. The stochastic world generator itself
has no reversibility requirement.

[FormalGen](verify.py) checks the Lean dependencies and links the
[compatibility](evidence_compatible_iff.json) and
[exclusion](evidence_negative.json) receipts to the replay. Lean proves
the mathematical implications under their assumptions. The Python
replay checks this implementation and these finite results.

Run here with NumPy 2.3.5, Lean 4.35.0 on PATH, Lab FormalGen and
managed disk scratch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_hidden
python3 -B run.py --check
python3 -B certificates.py
lean Hidden.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the Compass test whether the calibration signal still tracks the
task channels? Give it a mixture of stable and rewired instruments.
Charge for an independent intervention that can distinguish them.
Score false declarations of impossibility separately from wrong answers
and budget exhaustion.

carrier: catalytic_tape
geometry: refinement of partitions by normalized shared fluctuations
tape-native loop: borrow, disturb, read, uncompute, restore, verify and select
repro: python3 -B verify.py
hardware dependency: none
