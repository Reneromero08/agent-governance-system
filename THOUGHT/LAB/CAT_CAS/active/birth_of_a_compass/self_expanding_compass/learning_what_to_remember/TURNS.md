# A half turn generates a quarter turn by feedback

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface

**Reader 36 learned to expand a verified symmetry and stop when the
next step would break it.** On 48 small clocks the frozen pipeline
expanded the family on 14, correctly stopped at two settings on 16
and found no starting move on 18. A [subsequent code change](#recovering-the-first-move)
recovered those 18 with the same weights.

## How an island walk becomes a test of the rule

In the [Gen-6 island experiment](PHASE_SIX.md), Reader 35 found two
changes that cancel. Flip bit 17 of the borrowed word and rotate the
four sampled neighbor choices by two places. Either change alone
altered all 32 walks. Together they preserved every ordered neighbor
request, including on walks that failed to find a path.

Reader 36 started with that half turn. In the table, the first number
is the amount added to the word modulo 262144. The second rotates the
sampled choices modulo four.

| Move | What the checker found |
|---|---|
| Inherited half turn (131072, 2) | Preserves the reading |
| First proposal (65536, 1) | Changes the reading |
| Corrected proposal (196608, 1) | Preserves the reading and generates all four settings |

Applying the corrected move twice gives the inherited half turn.
Disabling the correction leaves just two settings. Reader 36 replayed
the arithmetic on the 32 stored initializations. The graph walks were
already complete. Equivalent settings replay the same search, so they
can identify redundant retries.

## What changed in the learner

[Plan](TURN_PLAN.md), [fit](discover36.holo) and [new reader](reader36.holo).
The previous program sought binary translations. For Reader 36 I
supplied two ordered registers, ordinary modular addition, a grammar,
a test for inclusion of a previous orbit and a checker answering
whether a proposal preserves the readings. The program never sees a
coupling coefficient. Its learned instruction 31 says to halve both
parts of the last accepted change. If that fails, add the original
first component to the first proposal component. If neither advances
the family safely, stop. The new generator becomes the input to the
same rule. An accepted orbit has to contain all the previous moves.

Practice used inherited parity sensors on 16 small static pairs of
dials. Reader 35 supplied a joint move on eight. All eight expanded
to the largest family. Four grew from 2 to 8, two to 16 and two to
32. The other eight did not initialize. No 64-member family was
learned successfully in practice. The fitter scored 64 instructions,
sharing 63 distinct per-example judgments with 17,811 individual
state comparisons. Finding the initial proposals also cost 160 group,
144 shift and 1,724 point requests. The winning program was unique.

## Transfer frozen at d4b377f9e

The [protocol](TURN_TRANSFER.md) and [full panel](turns36.holo)
separate finding a first move from extending it. The small clocks
use shuffled labels and up to two extra low bits on one register.
Independent grading enumerates every possible starting state and
bounds the valid shifts using the current and next labels.

| New small clocks | Found a seed | Maximal end to end | Maximal given a half turn |
|---|---:|---:|---:|
| Advancing | 14/24 | 14/24 | 24/24 |
| Tripling | 16/24 | 16/24 | 24/24 |

The 18 gaps were all missing starts. The inherited method used 548
group requests, 433 shifts and 4,197 points. With the inherited seeds,
expansion used 73 further shift requests and the seed and proposal
checks visited 20,687 states. Supplying the seeds led to 137 requests
and 108,269 state visits. The second arm does more successful work.
A group request is much stronger than one point observation.

## Recovering the first move

After scoring, commit `1eaad85f5` added an [engineered fallback](complete_turns.py)
around the frozen reader. The [original results](turns36.holo) and
[Reader 36 weights](reader36.holo) are unchanged. The two 48/48 results
answer different questions. In the original control the evaluator gave
the reader a half turn. In the repaired pipeline the code had to find
and verify a starting move on the finite table.

If shifting both registers by `(a, b)` is invisible, it takes `(0, −b)`
to `(a, 0)` without changing the reading. The fallback pairs matching
readings at these two positions, trying short cycles first. It accepts
a shift only if every state keeps its reading and shifting before a
clock step gives the same state as shifting after it. The learned
instruction then expands that verified move.

| Test | Result |
|---|---|
| Previously successful clocks | All 30 plans identical, zero extra point probes |
| Missing starts | All 10 advancing clocks expanded and all 8 tripling clocks stopped at two |
| Additional clocks from the same family | 30/30 returned the exact family |
| Controls with identical readings and one changed transition | 15/15 refused an invalid start |

The 18 recoveries used 114 extra point probes in total. That count
excludes the separate certification scans, which can visit every
state for each candidate. The [regression test](test_complete_turns.py)
checks the generated family and future behavior. The small-clock repair
does not establish that the learner can invent its own starting rule
or find an initial move on a 256-bit clock.

## Scaling given the half turn

On the wider family, the policy gets one yes or no per proposed
shift from an algebraic service. Both the starting half turn and
this service are supplied. There are eight advancing and eight
tripling clocks per width. The calls below sum over the eight
advancing clocks, excluding initialization.

| Dial bits | Family size per clock | Learned calls | Binary control calls |
|---:|---:|---:|---:|
| 8 | 2^8 | 85 | 64 |
| 16 | 2^16 | 177 | 128 |
| 32 | 2^32 | 369 | 256 |
| 64 | 2^64 | 767 | 512 |
| 128 | 2^128 | 1,527 | 1,024 |
| 256 | 2^256 | 3,091 | 2,048 |

All 48 expanding cases reached the maximum. No-feedback halving
reached it on zero and same-budget sampling on two. The direct binary
control also got 48, using 4,032 checks versus 6,016. On the 48
tripling controls Reader 36 stopped at two after just two checks each.
The binary control spent 4,032 checks on those clocks before rejecting
its full claim. Direct algebra with access to the hidden coefficients
requires no probes. All 1,152 fresh loans restored the original bytes.

The largest orbits are represented by a generator and an order.
They were never enumerated. Each 256-bit expanding example took
376 to 395 checks. In the unbroken family each round doubles the
order and costs one or two checks. Integer work grows with width.
These are conditional scaling results in constructed domains.

## Why feedback works here

With 2h ports and odd slope a, preserving the display requires
u + a v to be divisible by 2h, using port units. A doubled pair that
works leaves two possibilities for a half. The error is zero or h
modulo 2h. A correction of h resolves the second. Tripling the clock
adds the requirement that 3u + a v is divisible by 2h as well.
Subtracting forces u to be a multiple of h. Odd a leaves only the
identity and the half turn. [Lean](CyclicShift.lean) checks the
integer identities for lifting, repeated use and the obstruction.
The [post-transfer audit](lift36.holo) checks the FormalGen lock and
all 96 returned wide generators. It does not prove the Python learner.

## Retention

A single view offered rank 720 for 728 demands. Pooling two responses
restored full rank without enlarging the 896 permitted parameters.
All 896 changed. All 712 earlier protected readings stayed within
1.02e-12. The 120 unpromised padding readings changed. Independent
cold decoding rejected 536 corruptions, tolerated 112 edits to
ignored digits and rolled back exactly. The [1,408 checks](rule36.holo)
were identical and [1,325 historical readings](first36.holo) were
within 6.67e-16. Pooling was an engineering change.

## Reproduce the results

Run these commands in this directory with the Lab Python environment.
The first two replay the original reader and arithmetic checks. The
third tests the separate starting-move repair.

```sh
python -B run_turns.py check
python -B turn_law.py check
python -B test_complete_turns.py
```

**Open question.** Can the Compass derive a starting rule from earlier
successful moves, reject misleading matches and transfer the rule to
an unfamiliar system without a hand-written fallback?

carrier: catalytic_tape
geometry: nested cyclic families of joint changes that preserve all observed labels
tape-native loop: apply the generated shift to a borrowed pair, compare, invert and require the original bytes
repro: python -B run_turns.py check
hardware dependency: none
