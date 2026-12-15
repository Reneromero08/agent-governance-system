# Study 256. Predicting precision before measuring prime 61

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**The blind forecast failed.** The primary rule carried over from
[53](STUDY255.md) guaranteed 73 of 76 levels at the unfamiliar prime
61. The registered fallback passed **all 380 trials** but only
guaranteed 75 levels. One legal error on level 68 defeats it.
After grading, the Compass learned to move one extra bit per sample
from level 48 to 68. It then guaranteed all 76 levels at the exact
minimum for this pair of readers.

![Blind forecasts and calibrated costs](MENU256.png)

The [exact model](ATLAS256.md) tells us why 61 is recoverable in
principle. Both the prime and its mixed product with 5 are inside
the disk. The remaining problem at 61 is how much the readings
tell us at finite precision.

## What was blind

Same 76 numerical Picard levels, in the same order of 43 plus 33.
No additional spectral band. The target was the ordered pair at
$6+5i$ and $6-5i$ relative to the larger weight above 5. The
tolerance is .03 per weight, including the reference intervals.
The angular order was 64, disk radius 68, and gain unknown but
constant per packet. Each raw log sample can change by
$9.5\cdot10^{-6}2^{-b}$ before centering. This is a deterministic
error box on the stored numerical packet. It does not certify that a
physical wave or exact cusp form lies in the box.

The [protocol](PLAN256.md) and observer were committed at `12bd57520`.
The [pilot bank](render256.json) at `1cf2fe8a2` reproduced the earlier
wave disk. The [1,520 quotes](prices256.json) at `0c56d5590` used a
shuffled stream with method name and perturbed pilot only. The separate
observer blocked Lab data reads in the study folder. Its four policies
never received an ID, attack label, branch, clean packet or target.
The [paid outputs](sealed256.json) were committed at `9f29355bd` before
the independent even-sector fits. Their SHA-256 digests are

| Record | SHA-256 |
|---|---|
| Quotes | `b6a5deedd0a60c470311fad7f16ab5c88efde09ae7d6680d8c53aba350ec6d93` |
| Predictions | `88b8b9c21049743300b30fa8d8b1367d247fa700b1b45377753e9298a4137a3f` |

Two complementary batches of four OpenCode Go DeepSeek Flash workers
reviewed the schedule, bias, support and counterexamples. The
[receipts and local corrections](delegate256.json) distinguish
proposals from the computations. The four observation methods share
the same levels. The five perturbed pilots per level are challenges
to the same problem. Neither produces additional independent levels.

## Independent grading and its repair

[Two interleaved fits](cosine256.py) used the even modes $(2,1)$,
$(4,3)$, $(6,5)$, $(16,7)$ and $(17,4)$, including both ways of
forming norm 305. The original [even](cosine256_0.json) and
[odd ID](cosine256_1.json) groups were retained at `5efb8bb71`.
The first [grade](grades256.json) at `0ef930387` left levels 0 to 3
open on the short fallback. We registered the [lower-height
check](lower256.py) after seeing the broad reference widths and
before the first score. It used .367 or .410 together with .674
on the first sixteen levels. The upper transformed height is below
3 and the Bessel envelope in the script preserves the tail estimate.

Intersecting both 192-bit Arb calculations gave the
[second grade](regrade256.json) at `f9d973056`. Every original price,
answer, decisive safety result and level after the first sixteen
was preserved. The numerical enclosure is conditional on the frozen
parameters and the specified inversion and coefficient bounds. It
does not establish the existence of the corresponding eigenforms.

Each guarantee covers all quotes allowed by an outward pilot enclosure
and all final errors at those quotes. The grade intersects two output
bounds. Failure requires a concrete legal input. Every stored lower
witness was replayed through the point decoder after centering. For
pilot reuse the attack must also cause its own quote. For a fresh
packet the adversary can choose the new error after the quote.

## What transferred

Pruning fixed-prime mixed lines reduced the short sum row's absolute
coefficient sum from 1,046,452 to 5,678. The [formal support
argument](ATLAS256.md) reduces 154 lines through ratio 64 to 88.
On the [actual numerical waves](sector256.json) the largest discarded
formal coefficient was about $1.50\cdot10^{-11}$ and the largest
sum of discarded absolute damped coefficients about
$1.94\cdot10^{-13}$. The finite list leaves a further tail.

Each row below counts the guarantees across 76 levels. A zero with
76 refusals records abstention. The other deficits are witnessed
misses. The last three columns show **random-pilot** costs for the
primary rule, before calibration.

| Measurement | Primary | Raw | Gap fallback | Margin | Refused by primary | Sites | Extra precision bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short, 88 | 73 | 73 | 75 | 73 | 0 | 233,320 | 116,660 |
| Short, 154 | 0 | 1 | 1 | 1 | 76 | 116,660 | 0 |
| Long, 88 | 63 | 63 | 71 | 71 | 0 | 122,800 | 6,140 |
| Long, 154 | 62 | 52 | 52 | 52 | 0 | 233,320 | 583,300 |

Each packet has 1,535 sites. The primary sends two control bits per
level, with at most four for each registered alternative. Every
arm pays its full pilot and any positive-depth purchase. The second
grade lists costs for **all** arms and sign patterns, including
possible quote ranges. The primary on the short reduced grid
always bought one extra bit at real part 4. It identified neither
clean failure. Its random run scored 74/76.

## Three different needs

| ID | Worst clean error at 4 | Evidence that forces the change | Least safe purchase | Guaranteed upper error |
|---|---:|---|---|---:|
| 48 | .041143 | Clean miss at 4. Depth 3 at 5 has an attack above .04361 | 5, depth 4 | .025826 |
| 57 | .154874 | Clean miss at 4. Depth 4 at 5 has an attack above .03434 | 5, depth 5 | .026796 |
| 68 | .011913 | Depth 1 at 4 has an attack above .03109 | 4, depth 2 | .022005 |

The other 73 levels need just depth 1 at 4. Their worst bound is
below .01962. For 68, perturbing the new raw readings in the positive
first-output gradient sign direction gave the pair
$(1.978475529221, .661107355794)$. Even the nearest compatible truth
misses by .031094217116. The registered gap fallback had instead
bought depth 5 at 5 for both 48 and 57, leaving 68 at depth 1.

A [post-grade diagnostic](spill256.json) replaced only the final
mixed log coefficient $G$ by its clean formal value. Worst clean
error across the panel fell from .154874 to .005926. Replacing all
four lines gave .000433 or less. Subtracting all formal contributions
above 64 through $4624/5$ still missed both levels and raised the
worst error to .171892. This is an ablation with privileged inputs.

The largest two pilot log spans were 1.56391 and 1.46574 on levels
48 and 57. Next was 1.08062. A threshold of 1.2 separates these
on the archived grid even allowing a change of .000019 in the
span. Level 48 also has a sampled normalized departure from the
leading term of 1.08344, outside the unit disk of the naive log
expansion. Level 57 remains below .705 and still fails. Span is a
candidate for a prospective bias warning. It has no universal
certificate here.

## A calibrated reader with a matching lower bound

After grading we fixed [the menu contract](MENU256.md) at
`c53630194`. Real part 4 is the pilot. The output must come directly
from that packet or one fresh packet with a specified setting and
depth. The two short 88-line decoders, timing and window stay fixed.
The receiver sees the instruction and takes the specified measurement.
No mixing, reuse of a previous deployment, side channel or alternate
window. The [calibration](cool256.json) filled in 74 missing alternate
packets at a separate cost of 113,590 simulated sites and checked the
two existing ones exactly. It did not revise a blind quote.

The simplest repair buys depth 2 for a pilot gap between 1/3 and
1/2. It guarantees all 76 for 132,010 to 133,545 extra bits. The
[trained tree](menu256.py) uses the pilot gap $X$ and the magnitude
of the fitted contrast line $H$ at $61/5$. It searches small rational
thresholds and only accepts cuts that put each entire pilot interval
on one side. The resulting four actions are

| Condition on noisy pilot | Real part | Depth | Levels |
|---|---:|---:|---:|
| $X<1/3$, $\lvert H\rvert <1$ | 5 | 5 | 1 |
| $X<1/3$, $\lvert H\rvert \ge1$ | 5 | 4 | 1 |
| $1/3\le X<1/2$, $\lvert H\rvert \ge1$ | 4 | 2 | 1 |
| Otherwise on this panel | 4 | 1 | 73 |

Gap alone left overlapping intervals on 48 and 57, and on 2 and 68.
Their contrast-line strengths separate these cases. This is a
sufficient rule on the archived pilot boxes. Interval overlap alone
does not prove that every other gap-only policy must fail.

For the lower bound, every level has a legal pilot that defeats reuse.
Choose these pilots simultaneously. A fresh adversarial error can now
be chosen independently. An exact rational disturbance orthogonal
to the first three response rows moves both outputs through $G$ by
at least .030025 on the original setting or .234502 on the alternate
one at depth zero. The opposite signs give a diameter obstruction.
The alternate setting still fails at depth 2. Combine this with the
three witnesses above. The least fresh depths are 73 copies of 1 and
one each of 2, 4 and 5. Their sum is 84. Any dictionary of $m$ fixed
instructions can only round each price up to one of at most $m$
depths. Each such depth can be reduced to the largest floor it covers
in this relaxation. Enumerating the resulting subsets gives the
lower bounds below. The learned trees attain all four.

| Instructions | Minimum depth sum | Extra precision bits | Fixed-width control bits | Buffered control bits |
|---:|---:|---:|---:|---:|
| 1 | 380 | 583,300 | 0 | 0 |
| 2 | 88 | 135,080 | 76 | 17 |
| 3 | 85 | 130,475 | 152 | 18 |
| 4 | 84 | 128,940 | 152 | 19 |

All four use 233,320 sites per deployment. Precision counts additional
bits above the base representation. The base word width, fitted
dictionary and fixed-decoder implementation are shared. The buffered
code assumes one copy of every level in arbitrary order, known
action counts, a common order of slots and a receiver that can wait.
For four instructions the three distinct exceptions occupy
$76\cdot75\cdot74=421,800$ possible positions. Ranking and unranking
that sequence takes 19 bits. Real-time binding to unindexed, separately
shuffled waveforms would be an additional resource.

The [replay](menu256.json) passed 380/380 for each calibrated menu.
Swapping pair order or shifting the bindings by one scored zero
successes in all five patterns for the four-instruction rule.
The test is a fitted archive result. A different reader, even a
second choice of window on the same samples, changes the lower-bound
problem. The [53 result](STUDY255.md) already gives an example.

## Replay

Run from this directory with the Lab launcher and managed disk
Scratch. The ball calculations used `python-flint==0.9.0`. The observer
is a separate process. Run the lines in sequence with pipe failure
propagation. The JSON files retain the input digests.

```bash
set -eo pipefail
for task in thin256 render256; do bash ../compass_cpu.sh "$task.py" --check; done
bash ../compass_cpu.sh collect256.py --pilots |
  bash ../compass_cpu.sh observer256.py |
  bash ../compass_cpu.sh collect256.py --prices --check
bash ../compass_cpu.sh collect256.py --check
bash ../compass_cpu.sh cosine256.py --check
for task in lower256 grade256 regrade256 cool256 menu256 atlas256 phase256 bridge256 sector256 spill256 plot256 verify256; do
  bash ../compass_cpu.sh "$task.py" --check
done
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits256 --strict --verify-lean
```

The [proof boundary](ATLAS256.md#proof-boundary) lists the local
theorems and what remains analytical. The next test should ask
whether the measurement itself can bound the missing $G$ contribution
on an ungraded prime before a fresh purchase.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify256.py --check
hardware dependency: none
