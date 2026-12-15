# A generated rule for which arm to try

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows

The [frozen test](pair_protocol.md) at `7c8eea1c5` passed its
same-window test and missed the 16-fold target by one forecast.
The blind cohort consists of 48 new bags with three correlated
orders each. A verified row predicts all 128 future signs and
improves the following solver bill against join. Wrong counts
completed inaccurate tables. Late counts wrong completions on
48 additional sudden changes. Nobody verified a late change.

| Buyer | Verified /144 | Wrong | Peak paid | Paid jobs | Primary bill | Late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Near, original | 84 | 0 | 635 | 62,710 | 7,759,046 | 0 |
| Near, fixed arm | 108 | 0 | 593 | 60,153 | 7,366,313 | 2 |
| Near, spread | 90 | 0 | 640 | 91,203 | 10,762,224 | 0 |
| Near, pairs | 138 | 0 | 505 | 58,108 | 6,983,861 | 1 |
| Near, generated | 138 | 0 | 506 | 58,002 | 7,082,267 | 2 |
| Wide, original | 86 | 0 | 640 | 78,883 | 9,787,873 | 0 |
| Wide, fixed arm | 115 | 0 | 640 | 75,344 | 9,264,731 | 2 |
| Wide, spread | 78 | 0 | 640 | 91,947 | 11,334,858 | 0 |
| Wide, pairs | 143 | 1 | 578 | 71,576 | 8,744,559 | 2 |
| Wide, generated | 143 | 0 | 599 | 71,665 | 8,863,900 | 1 |
| Long, either 44 or 45 | 144 | 0 | 10,240 | 1,474,560 | 111,318,978 | 2 |

All scheduled buyers made zero installations on 48 fair streams.
Long made two provisional installations. The near arm change gained
54 forecasts without losing any, with paired bag bootstrap interval
[41,66]. Wide gained 57 [44,69] without losses. Near uses 1,280
opportunities and 320 seed purchases. Wide uses 4,096 and 416.
The two-visits-per-arm control tied both totals at lower software
cost. Wide pairs gave a wrong answer where the learned controller
abstained. No unique win over that simple control. Skipped jobs
are not served. An average 497.7 purchases to reach 143 forecasts
does not establish equivalence to the long buyer.

The external peer comparison replicated the distinction between
coverage and risk. On the last 640 consecutive jobs Neon obtained
115 verified, 28 wrong, 47 wrong late. The guard obtained 117, 4
and 0 respectively. Its primary bill was 9,512,454 versus 8,634,188
for Neon alone. The peer also recorded 26,326,461 inner visits.
All rows and controls are in [the outcomes](pair_results45.holo).

## What changed

The old learner asked at a missing phase slot and alternated actions
on successive visits. For an inverted clock that can give opportunities
to only one of two possible answers. Of 797 gaps in the near seed,
the old controller left 285 blank. Every one had received multiple
questions testing only one of the signs. The new controller left
three blank. All three had opportunities for both signs. An additional
three histories failed the initial clock gate for both controllers.

No solver truth or task rows entered [the compiler](synthesize45.py).
The learner worked out which nonblank signs are attainable through
each arm by testing its inherited observation code on 10,240 legal
symbol combinations. For hypothetical calendars it generated actions
from possible completions. It then distilled two monomials from these
examples. Choose the second arm when visit parity differs from
the conjunction of inversion and turn parity. The programmer supplied
the objective, two-world simulation, feature bits and GF(2) compiler.
The action program lives in [its own packet](actions45.holo) and
does not add an eighth neural view.

Training used 8,192 simulated world checks, 648 truth cells and 14
reductions for the live rule. Sensor interchange was a separate
control. On 2,048 longer irregular test calendars its counts were
balanced on every one, versus 861 imbalances before. These counts
measure opportunity only. Deployment bills include 106,002 near
or 104,553 wide units for executing the rule. They omit induction,
verification, I/O and interpreter overhead.

DeepSeek Flash via OpenCode Go supplied independent audit proposals.
The coordinator corrected elapsed offsets to completed turns, admitted
offset zero, rejected unknown arms, fixed a faulty expected count
and discarded an assumption that erased readings necessarily carry
no information. A second same-route work request completed alongside
the delayed original. [FormalGen and Lean](Opportunity.lean) checked
the decoder, cancellation and coverage for the two possible signs.
A changed statement was rejected. The physical interpretation still
depends on a faithful filter and the selected law.

## A counterexample for the next learning problem

On wide bag 19, ordinary order, a 25-step reversing clock had 46
repeat agreements and one blank. The reader discarded the first 41
observations. Its own paid observation at zero-based index 17
contradicted that clock. A 50-step repeating clock had 36 agreements
and nine blanks, with no contradiction anywhere. The reader spent
145 intervening questions looking for a missing answer in the wrong
representation before its audit triggered abstention. Both clocks
were available at the end of the seed. This diagnostic is exposed.
How can the Compass generate a test of its own decision to forget?

## Replay

Run `python -B pair45.py check`, `python -B validate_action45.py`,
`python -B crosscheck45.py` and `python -B explain45.py` here.
The independent reconstruction matched 960 complete decision logs,
bills and predictions for original and generated targeting in both
windows across all conditions. It shares the seed replay and memory
functions, and uses separate buyer, sign and export logic.

carrier: catalytic_tape
geometry: which sign each admissible experiment can expose
tape-native loop: restore action packet, compare hashes and replay choices
repro: python -B pair45.py check
hardware dependency: none
