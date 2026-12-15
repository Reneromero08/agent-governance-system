# When competing predictions tell the Compass where to look

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows

Reader 47 passed all six [frozen checks](protocol.md) at `38f6c6d61`.
On the 384 ordinary and structured challenge cases it verified 381
forecasts, declined three and issued zero wrong continuations. Reader 46
verified 352, declined 13 and issued 19 wrong continuations. The 384
cases share 64 base bags. A success requires all 128 future signs and
a cheaper follow-up solver bill than join. The 192 separate stress cases
are included below.

## What changed

Consider two clocks that fit every purchased reading but predict
opposite signs at the next tick. A nonblank answer rules one out.
A blank can leave both alive. The buyer uses that distinction to
choose **when** to spend. It can finish with multiple descriptions of
the same forecast. On ordinary tasks 24 of 192 forecasts began with
several candidate laws. All 216 candidate laws across those tasks
were still there at the end.

In the previous exposed failure, two laws fit the seed and one survived.
Reader 47 recovered all 128 signs at 516 purchases including 35 early
questions. This example is separate from the fresh bank.

Each cell in the next table counts verified forecasts. Errors count
wrong completed forecasts across the first four columns. Costs include
the forecast jobs. Purchases count history only.

| Buyer | Ordinary /192 | Lookalikes /64 | Triples /64 | Change /64 | Errors | Purchases | Bill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reader 46 | 192 | 54 | 53 | 53 | 19 | 188,927 | 25,208,634 |
| Veto after purchase | 178 | 47 | 52 | 33 | 0 | 188,927 | 27,612,707 |
| Try twice the width | 192 | 64 | 53 | 61 | 6 | 190,842 | 25,486,840 |
| Single law | 192 | 54 | 53 | 57 | 12 | 189,219 | 25,380,648 |
| Never cut history | 192 | 64 | 64 | 0 | 0 | 185,524 | 26,552,578 |
| Rotate on settled checks | 192 | 64 | 64 | 61 | 0 | 191,748 | 25,966,892 |
| Random times | 98 | 30 | 32 | 26 | 0 | 191,748 | 29,622,067 |
| Even spacing | 124 | 39 | 40 | 35 | 0 | 245,537 | 36,452,163 |
| Reader 47 | 192 | 64 | 64 | 61 | 0 | 191,748 | 27,070,793 |

The random buyer receives the active early count in hindsight. Every
one of these 384 pairs also matched total purchases. The difference
is 195 additional verified forecasts for targeting. Arm choices can
also change as a result of query timing. Even spacing spent more.
The refusal-only control sacrificed 42 parent successes. Simple
doubling tied on lookalikes and missed 11 on triples. Never cutting
lost the entire change bank. Preserving competing possibilities,
selecting the useful past, and purchasing separating evidence make
different contributions.

The paired whole-bag intervals for the active gain over Reader 46
were +10 [5,16] on lookalikes, +11 [5,17] on triples and +8 [2,14]
on change. The latter includes nine recoveries and one loss. Against
doubling, the triple gain was +11 [5,17]. Against random timing the
lookalike and triple gains were +34 [26,42] and +32 [24,40].
These are descriptive 2,000-resample intervals.

## What the audit bought

On 64 fair, 64 width-61 and 64 late changes Reader 47 issued nothing.
Reader 46, veto and rotating checks each released one wrong late answer.
The rotating buyer tied all four useful counts at a lower bill. The
extra audit precaution bought one observed difference on late changes.
An opposite arm offers an opportunity to catch a false prediction.
Erasure still exists. This matches the idea in Neon's
[Wave 33A controller](../../neon_compass_aids/knowability_bridge/compass_reader45_popper_observability_and_cp_em.py).
Its bank and earlier core are different. No independent transfer claim
follows from the two implementations.

The active stress bill was 13,083,637 with 82,458 purchases. Across
the 384 forecast cases active spent 1.49% more purchases and 7.39%
more bill than Reader 46. Peak was 640 over a 4,096-tick observation
window. Skips are unserved. The work proxy charges packed blocks,
actions, membership, switches, clocks and the solver as specified in
the protocol. Training, neural recovery, checking, interpreter and
I/O costs are separate. This is a gain in forecast reliability.

## What learned

Four incomplete memories from 51 earlier paid streams supplied 144
imagined exercises. Errors or omissions opened edits until all 16
reachable programs had been tried. The winner retained all fitting
signed laws, used a shorter suffix only if the parent cut history,
and challenged settled forecasts with the opposing arm. In practice
it earned 84 right and zero wrong, versus 73 right and 13 wrong for
the initial program. These are dependent simulations. The programmer
supplied the grammar, possible edits, loss, arm interpreter, sensor
assumptions and the generator. The learner selected the combination
and wrote it through a supplied reversible weight writer. These tests
do not separate neural storage from an equivalent literal instruction.

The earlier logs cost 2,006,821. Training added 300,850 recovery units,
883,435 recall units, 608,256 generated ticks, 1,059,552 mask tests,
202,218 simulated purchases and 20,734,915 units of policy work.
These counters count different operations. There were no new solver
purchases for the lesson. Two rank-512 solves changed all 1,024
permitted weights. The eighth view read back [1,3,1]. Seven earlier
views stayed within the declared tolerance. The journal restored the
parent exactly and a stale write was rejected.

## Reproduction

Use the Lab Python environment with single-thread BLAS for deterministic
linear algebra, Lean 4.35.0 and disk-backed managed Scratch. From this
directory run the following commands.

```sh
python -B run47.py check
python -B verify47.py
python -B tests47.py
python -B audit47.py check
```

The cold replay reproduces [practice](practice47.holo), [the neural
reader](reader47.holo), [sealed predictions](predict47.holo) and
[grades](results47.holo) byte for byte. [FormalGen and Lean](Refutation.lean)
checked five statements, rejecting four statement mutations. Agreement
is sound if the true law is present and retained readings are faithful.
This proof concerns the mathematical filter and its 128-step implication.
It does not verify the Python program or guarantee the assumptions in a
changed regime.

## Where the reader ran out of evidence

The [scalar replay](audit47.py) reconstructed candidate cycles directly
from paid readings and reproduced every active decision. It found no
wrong sign among 112,494 nonblank readings out of 273,630 observations.
There were 154,579 opportunities where the arm matched the hidden sign.
This gap matters. Even the correctly oriented arm can lose the reading.
The late release by rotating checks was bag 31. The buyer that challenged
its own forecast received a contradiction at offset 3,656 and abstained.

All three structured refusals involved change. The [audit packet](audit47.holo)
holds explicit pairs of compatible worlds for bags 37 and 40. Bag 37
still had a 26-step alternating and a 52-step repeating description.
Its first disputed forecast was position four. Bag 40 had one
56-step description with slot 18 unknown and a dispute at position 35.
Both spent all 640 purchases. Bag 51 stopped at 417 because the
inherited choice of one clock failed before opening any rivals.
The last 224 seed ticks still admitted two laws with 35 open cells
between them. There was no evidence yet for choosing a unique forecast.

Two OpenCode Go DeepSeek Flash explorers identified the orientation
convention and the dependence on faithful readings. A Flash implementation
mistakenly treated rival laws as joint constraints. The corrected scalar
checker keeps alternatives separate. Explicit enumeration of 3,081 small
families checked 36,972 splits and 110,916 updates, including a regression
for the erroneous merge.

Can competing clocks generate useful questions from the first tick,
even when the old gate finds no winner? Can their agreements teach the
sensor to read some of the observations it currently throws away?
