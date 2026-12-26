# Can the Compass tell when its formula language is too small?

**It can prove that new interactions are necessary and build them from
binary operations. Knowing the required order still leaves predictions
undetermined.** That distinction was visible before the last measurement.

At 48 of 64 positions the Compass ruled out every quadratic explanation
on all 96 archived deceptive twins. In 75 cases it had already proved
that a fifth-order term was necessary. Its provisional formula got all
16 remaining predictions right in **zero** of those 96 cases.

After buying observations at all 64 positions it recovered all 96 rules.
Each passed fresh verification and transferred to the new switch and delay
task. Always enabling every Boolean product achieved the same endpoint.
The experiment shows how to diagnose missing interactions and construct
a formula. Generalization to unobserved positions was much weaker.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grow.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A proof you can follow on the first twin

The [previous experiment](../coordinate_repair/README.md) produced a
unique formula that failed on a deceptive twin. In setup 0, new noisy
comparisons indicated flips at chart positions 7, 11, 13, 14, 15, 19,
21 and 23. The Compass sampled 0..31, then chose the odd positions
in the upper half because the matching lower face had the most errors.

It had now seen all 32 positions with the low bit set. **Seven** of
those 32 needed a flip. The other five bits vary freely on this face.
Every product involving at most four bits leaves at least one of those
five bits free. Consequently it is true an even number of times.
XOR preserves even parity. The seven flips rule out every such formula.

The [journal](records.jsonl) records the witness `0xaaaaaaaaaaaaaaaa`.
The solver constructed the product of chart bits 1 through 5 (mask 62).
That product fires exactly once on the witness. It contributes a kind
of variation that the previous vocabulary could never express.

### How many worlds remain?

The 16 unobserved positions were 32, 34, ..., 62. Translate the two
fixed bits so this missing face is at x = y = 1. Two descriptions
agreeing everywhere else can differ only by

```text
x AND y AND D(the other four bits)
```

The coefficients independent of x and y, and those involving just one
of them, vanish on the three observed choices of (x,y). For degree at
most five, D can use terms of degree at most three. Its 1 + 4 + 6 + 4
free coefficients yield **32,768** completions.

Add the simulator's balance constraint. The observed positions contain
24 positive readings. Exactly eight of the 16 remaining must be positive.
This leaves **12,870** choices. Every choice has degree five. The witness
rules out degree four and below. The difference between two balanced
tables has even weight, which kills the six-bit coefficient because that
coefficient equals the XOR of the entire table.

The [independent census](census.json) enumerated all 12,870 choices for
setup 0. At every unobserved position exactly 6,435 chose each sign.
Swapping the readings of packets 69 and 65 gives one concrete alternative
that preserves the observed data, sign counts and degree. Equal counts
describe the admissible set. The actual generator favors some patterns.

After full measurement the recovered coordinate gave mask 6 and lag
241 on fresh commands. It forecast 85 of 128 changes at that lag and
74 at one tick.

## How growth works

The [protocol](PROTOCOL.md) was frozen in `4a7e8641`. The experiment is
a targeted follow-up on known failures. Earlier inspection revealed
only 11 different error masks among the 96 archived twins. We therefore
included a paired scrambled chart and new balanced error patterns.

The [learner](language.py) receives the rejected table, a six-bit chart
and access to familiar successor packets from conditional restarts. No
target degree, validation record, reference mask or case label enters
the fit. The initial vocabulary contains 22 terms covering the constant,
single bits and pairs. We supplied XOR, AND, the search rule, and the
ability to request comparisons. It discovers the necessary terms inside
this finite Boolean language.

1. Spend 256 independent restarts at each requested packet. Disagreement
   with its familiar successor votes for a flip. Require 144 votes for
   one side. Withhold on uncertainty.
2. Try to fit the observations by binary elimination. Track the original
   rows combined at each step. An impossible equation gives a set with
   odd target parity where every available term has even parity.
3. Split that set using one chart bit at a time. Restricting to its one
   side implements multiplication by the bit. Choose the shortest product
   with odd parity, breaking ties by mask. Add that feature and refit.
   There is no prescribed sequence of degrees. A feature odd on the
   witness lies outside the span of the entire current vocabulary.
4. Freeze a provisional program after 48 positions. For unforced
   coefficients, choose zero, preferring lower-order pivots. Finish
   discovery separately. All evaluations use fresh comparisons drawn
   after the programs are fixed. Verification cannot revise them.

The [simulator](growth_world.py) generates common panels for paired
comparisons. Each learner receives only the requested positions. The
partial program is frozen before the remaining 16 purchases. Its
unobserved-position scores refer to that freeze. The same device and
some packet identities appeared in earlier studies, with different
observations.

## What 48 positions bought

| Condition, 96 each | Grew beyond pairs | Correct order | All 16 correct | All 16 correct if unchanged |
|---|---:|---:|---:|---:|
| Archived | 96 | 75 | 0 | 96 |
| Same sensor, affine chart scramble | 96 | 74 | 0 | 17 |
| Fresh eight errors | 96 | 74 | 0 | 12 |
| Quadratic | 0 | 95 | 55 | 30 |
| Cubic | 93 | 93 | 29 | 39 |
| Quartic | 94 | 83 | 8 | 50 |
| No error | 0 | 96 | 96 | 96 |
| **All stable** | **475** | **590** | **188** | **340** |

The provisional formula scored 7,496/10,752 (69.72%) on unobserved
positions versus 9,791/10,752 (91.06%) by keeping the old reading there.
It did anticipate 403 of 961 actual changes. The additional false flips
more than erased those gains. A proof of minimal interaction order gives
no guarantee that choosing free coefficients as zero is a good prior.

In the native chart every archived flip was in the first half. A policy
that kept the unseen readings unchanged had a large advantage in this
ordering. The scrambled chart removes that advantage in most cases.
The 96 scrambled trials are a second presentation of the original 96
sensors, so the rows are paired.

### Post-run check of a stronger prior

The [tests](test_growth.py) also count what would remain if a learner
knew there were exactly four flips of each old sign. For a sign with n
unobserved positions and j known flips, choose 4-j of those n positions.
Multiply the counts for both signs. This extra fact was withheld from
the learner.

| Condition | Median completions | Unique after 48 |
|---|---:|---:|
| Archived | 1 | 96/96 |
| Scrambled | 28 | 17/96 |
| Fresh eight errors | 28 | 12/96 |

The 12,870 alternatives in setup 0 use balance and degree alone. The
extra count prior excludes all but one in that specific presentation.
This is why the assumptions defining a set of possible worlds matter.

## Completion and independent testing

Across the seven stable conditions, no accepted fitting vote was wrong.
The full policy added terms in 480 cases. It left all 96 clean and all
96 quadratic vocabularies intact. It found degree five on both
presentations of every archived sensor. Of the 96 new eight-error
cases, 93 required degree five and three required degree four.

| Policy on 672 stable cases | Positions bought | Fit samples | Verification samples | Exact tables | Correct tasks |
|---|---:|---:|---:|---:|---:|
| Fixed quadratic | 43,008 | 11,010,048 | 1,572,864 | 192 | 191 |
| Provisional at 48 | 32,256 | 8,257,536 | 5,505,024 | 188 | 188 |
| Grow on contradictions | 43,008 | 11,010,048 | 5,505,024 | 672 | 671 |
| Always enable every term | 43,008 | 11,010,048 | 5,505,024 | 672 | 671 |
| Stop when balance forces the rest | 39,006 | 9,985,536 | 5,505,024 | 672 | 671 |

All observations are priced per policy. A sample here is one restarted
pair. The balance policy uses the extra fact of 32 positives on the
chart. After 48 it buys old zeros first and stops when all remaining
labels are forced. It inferred 4,002 positions correctly, including 94
changes, saving 9.31% of fitting samples. This gain comes from the
supplied count constraint. Full discovery has no such input.

The growing fit used 28,429 available features across 672 cases
(42.31 per case) versus 43,008 for the full basis. Both final programs
used the same 10,445 nonzero terms in total. The adaptive search
visited 218,759 subsets across 13,645 witness searches, with memoization
local to each search, and required repeated elimination. A smaller
working vocabulary does not imply a speedup.

Each proposed table faced 128 independent restarts at each position,
with a floor of 72 matches per position and two thirds overall.
Quadratic control 67 had the correct formula but one site scored 71.
It was withheld. Every other full fit transferred correctly. No wrong
formula passed. On a separate 96 sealed controls the first 32 positions
gave no reliable fit. Every policy held before testing, at a cost of
786,432 fitting samples per policy across those controls.

The inherited wide Compass used a new switch mask and lag with
independent challenges. Full discovery spent 1,554,678 task readings
(3,888,507 units including toggles). Among the 664 deployed cases with
lag above one, forecasts of changes on fresh streams scored
61,543/84,992 (72.41%) at the chosen lag versus 42,499/84,992
(50.00%) one tick apart. Within each stream the forecast pairs overlap.

## Reproduction and proof scope

The [results](results.json) pin all source inputs and the [per-setup
journal](records.jsonl). Each program term is a mask selecting chart
bits to AND. The program XORs those terms with the old reading on the
chart. Each addition records a hexadecimal set of chart positions,
the new term mask and the count of restriction subsets visited.

The [independent audit](census.py) checks each witness against all
available terms and enumerates the shortest odd product. It computes
minimum order and freedom by column rank independently of the learner,
reconstructs all final programs by subset parity, and checks validation
and stopping decisions. Across shared panels the evaluator recorded
24,576 phase rows, 40,308,982 tape readings, 3,843,024 temporary
toggles and 21,434,614 borrowed packet bytes. Every loan was restored.

[Lean](Growth.lean) checks 11 results on parity, restriction, the
impossibility of fitting a witness, the missing face, balance and
completion counts. The [verifier](verify.py) separately replays the
Python measurement and census and checks the FormalGen receipts for
[witnesses](evidence_witness.json) and [ambiguity](evidence_ambiguity.json).
The proof applies given correct comparisons. Sensor behavior, software
execution and the broader interpretation remain experimental.

Run here with managed disk scratch, Python 3.14.4, NumPy 2.3.5, Lean
4.35.0 on PATH and Lab FormalGen.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_growth
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

For just the measurement use `python3 -B grow.py --check`. For the
independent audit use `python3 -B census.py`. Replays require byte equality.

## Next step

Can the Compass learn which predictions to trust when many equally
simple formulas fit? Train the choice of prior on separate sensors.
Then change the error distribution without announcing it. With 48
positions fixed, compare uncertainty, correct calls and abstentions
against leaving the unseen positions alone, minimizing degree, and
paying for the most disputed position. Score changed positions
separately so preserving the old table cannot hide missed discoveries.

carrier: catalytic_tape
geometry: odd parity witnesses, affine faces and balanced completions
tape-native loop: borrow, toggle, compare, synthesize, restore, verify and forecast
repro: python3 -B verify.py
hardware dependency: none
