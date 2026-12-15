# An opening learned from silence, and a sensor with a blind region

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows

The fixed startup can be removed. **All four purchase targets failed.**
The [frozen learner](protocol.md) at `922d6b660` and the [buyer](buyer48.py)
remain unchanged. The first prediction attempt stopped before recording
or grading when the harness expected four fields from the old reader.
Commit `2fd7e207b` accepted the fifth field. All scores below were
reproduced from a cold restart after that correction.

## Same forecast date, less evidence

These are 64 fresh bags. Ordinary counts include three schedules per
bag. Core adds a lookalike clock, a perturbed triple and the lookalike
with an obsolete prefix. The delayed learner sees identical observations
on the two lookalike schedules. All cases count and the bootstrap samples
whole bags. Success requires exactly 128 correct signs and a lower
follow-up bill than join. All displayed main readers declined the
remaining core cases. None released a wrong core answer.

| Reader | Ordinary /192 | Ordinary purchases | Ordinary bill | Core /384 | Core purchases | Core bill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long 44 | 192 | 1,966,080 | 151,029,000 | n/a | n/a | n/a |
| 47, cap 640 | 192 | 94,696 | 12,929,947 | 383 | 190,984 | 26,452,953 |
| 48, cap 384 | 191 | 28,751 | 7,933,598 | 379 | 60,371 | 16,259,388 |
| 48, cap 256 | 171 | 27,592 | 7,927,811 | 334 | 57,273 | 16,223,344 |
| 48, cap 160 | 152 | 24,662 | 7,801,081 | 277 | 50,739 | 15,969,552 |
| 48, cap 102 | 36 | 19,322 | 7,662,412 | 56 | 38,794 | 15,403,351 |

Individual caps determine the registered 26, 40, 64 and 100 times
targets. At 384 the sole ordinary miss had exactly one missing cell.
The additional 3,098 purchases above the 256 policy across all 384
core cases recovered 45 forecasts. This is an aggregate saving from
stopping early where possible. It does not turn a 384 cap into 160.
Time still advances over all 4,096 ticks. A skipped job is unserved.

At 256 the simpler first-witness rule verified 332 core cases and a
random opener verified 329. Relative to these, gains of two [-7,12]
and five [-1,12] do not establish a better opener. Both alternatives
also had lower bills. On the known alternating trap the new buyer won
30/64 versus 26 first-witness, 18 random and zero for full rollback.
It lost to Reader 47 at 34. Starting immediately verified only 276 core
cases and released one wrong answer. In particular it scored zero after
an early change. Waiting out that change helped, even though waiting
does not recover from a change after the search begins.

## The sensor teaches itself a rule

The learner asked its earlier clocks to label past **erased** events
only when every retained completion forced a sign. Among 16,735 such
events it found 976 at site 3 and fee 131 pointing against the selected
arm, with no contrary teacher. The same rule survived 17 leave-one-bag-out
fits. A shuffled target selected nothing. A preliminary exploratory
single-clock audit had suggested this bucket. The rule itself is selected
from the historical data by the isolated course, never supplied as an
input literal. All 51 paid histories are reused.

On the entire fresh bank, the active 256 policy recovered 8,290 signs
with zero observed errors. Only 2,584 distinct (bag, tick, sign) keys
occurred because the schedules reuse jobs. On the core, removing the rule
increased purchases from 57,273 to 67,008, increased bill from 16,223,344
to 17,800,644 and reduced verified answers from 334 to 330. The paired
interval for the gain was [0,9]. The registered sensor test therefore
failed. The ordinary verified count tied exactly.

## Why the gain stopped

The [post-grade audit](boundary48.py) reconstructed the nominal row
size draw from the generator. The buyer could not see it. Actual row
lengths fluctuate around this draw.

| Nominal size | Bags | Verified at 256 | Verified at 384 | Reader 47 | Extra signs at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 11 | 16/66 | 61/66 | 65/66 | 0 |
| 8 | 13 | 78/78 | 78/78 | 78/78 | 1,294 |
| 9 | 12 | 72/72 | 72/72 | 72/72 | 1,745 |
| 10 | 17 | 102/102 | 102/102 | 102/102 | 1,287 |
| 11 | 11 | 66/66 | 66/66 | 66/66 | 0 |

All 50 core misses occurred at nominal size seven. Size eleven also
never activates the new sensor and still succeeds. This is a
retrospective association. **The absence of a new sign alone is a
bad trigger.** The [independent scalar reconstruction](why48.py) used
only purchased signs. Among the 50 refusals, 38 had a free cell in
every surviving law and 12 had both complete and incomplete rivals.
At 102 the corresponding counts were 288 and 40. A law with k free
cells admits 2^k distinct forecasts because every cell occurs in
128 steps. Rearranging the same evidence cannot force a unique one.

All 192 fair, late and out-of-width stress cases were refused at 256.
On the separate new interruption schedule the learner verified 24/64,
issued one wrong and declined 39. On bag one a width-42 forecast
disagreed with 37 future signs. Four opportunities to expose the
mismatch fell in the audit tail. All were missed. The bare reader
without the extra sensor made no wrong release there. Correct
individual observations can still support an obsolete explanation.
Keep Reader 47 available for rollback.

On the three earlier exposed refusals, 256 recovered bag 37 at 179.
At 384 the same program also recovered 40 at 301 and 51 at 304.
These diagnostics contribute nothing to the fresh test.

## Construction and limits

The supplied engine starts with 112 signed laws, no seed, and queries
where continuations disagree. The learner used a least-observed clock
to propose edits to the arm circuit. Its instruction changed from mask
1 to masks 1, 80, 128. Across the first 191 all-blank offers this raises
the minimum matches from zero to 64. At the learned 16-tick audit
reserve the actual all-blank opening has 239 offers and minimum 80 at
the 256 cap. At 102 it has 85 offers and minimum five. The guarantee
concerns an uninterrupted opening and matching-arm opportunities.
It does not guarantee an informative answer or survive arbitrary
changes to the clock. Feedback changes the calendar.

The ninth EIGEN_BUDDY view read back nine bytes. The first two are the
two-law handoff and a delay of two 1,024-tick units. The rest encode
the reserve, circuit and added sensor. Two rank-576 solves changed
1,024 allowed weights, preserved all eight earlier views, rejected
stale weights and restored the parent exactly. Numerical storage has
no demonstrated advantage over the same literal program.

The programmer supplied the grammar, version space, teaching test,
GF(2) features, optimizer, loss, schedule options, writer and interface.
The learner generated difficult exercises, selected the sensor atom,
synthesized the circuit and chose when to start and audit. The 75
dependent exercises scored 38 right, zero wrong and 37 refusals for
the selected program. All 48 offered timing and threshold combinations
were tried. This is bounded search.

The old observations cost 2,006,821 plus 97,767 filter operations.
The [school packet](school48.holo) records 327,318 selection units,
263,409 packed work, 51,068 packing units, 25,534 visits and 23,934
checks for teaching. There were 19 fitting passes including omissions
and shuffle. The circuit tested 100 candidates, 4,648,000 offer checks,
957,600 slots and 38,268 possible edits. Simulations used 300,850
recovery units, 316,800 generated ticks, 778,569 purchases and
76,279,723 policy work units. These are separate operation counters.
Deployment charges elapsed time, operations, solver bills and switches.
Verification, interpreter, I/O, training and neural recovery are excluded.

OpenCode Go DeepSeek Flash supplied two exploration reports and the
[least-contact implementation](adversary48.py). It matched explicit
enumeration on 510 small calendars. A second implementation computed
the same minima from signed imbalances. [FormalGen and Lean](Exposure.lean)
checked attainability, the lower bound, witness length, the universal
criterion and the 256-input circuit. The reduction from a physical
channel to signed offer counts remains a modeling assumption.

From this folder use Lab Python, single-thread BLAS, Lean 4.35.0
and managed disk Scratch.

```sh
python -B run48.py check
python -B verify48.py
python -B why48.py check
python -B boundary48.py
```

[Predictions](predict48.holo), [grades](results48.holo) and
[ambiguity records](disputes48.holo) are separate packets.
Can the Compass invent a paid comparison inside its own solver
when the established observation channel stops providing signs?
