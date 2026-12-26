# Can the Compass learn how close it is to trusting memory?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

**The fitted rule failed both tests of learned distance.** At three
unseen thresholds, it began challenging memory immediately, at activation,
and one match after activation. The simpler rule of starting after one
match had slightly lower weighted error at all three. The size of this
difference remains uncertain.

A rule we supplied did pass its separate test. Asking a challenging
question one match before activation beat starting at four in 62 of 64
fresh histories. **98.4% of the pooled advantage came from the threshold
of three**, where waiting for four lets memory take over first.

![Learned and supplied timing by threshold, with gains over waiting for four matches](distance.png)

## What the observer could learn

The [previous experiment](../timing_inquiry/README.md) held activation
at five consecutive matches. Here the observer knows how many matches
it needs, T, and has seen r uninterrupted matches before this forecast.
When r reaches T, the stored rule takes over from the live predictor.
A contradiction resets the streak. Each forecast covers all 16 sites
before the observer buys one answer. The answer can change its next
forecast. It cannot undo a forecast already issued.

We varied the cutoff k for **when to start trying to disprove memory**.
Once the stored rule is on standby, a reader with r at least k asks at
the site where the largest number of surviving alternatives disagree
with that rule. Before k it asks at a random site or tries to split
the alternatives evenly. The alternatives come from 96 signed translations
and the last five paid observations on standby. Before standby all
readers ask at the same uniform site.

We registered the [protocol](PROTOCOL.md) at `ceeb28f8`, then froze the
[fit](fit.json) at `cce593e3` before measuring the fresh histories.
The search included 697 rounded, clipped lines and the option of never
challenging. Both the one-match lead and fixed cutoffs were available.
We supplied the rules of the world, the actions and the form of the
search. The learner chose the coefficients.

| Matches to activate T | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Use | test | train | train | train | test | train | test |
| Fitted cutoff k | 0 | 1 | 3 | 5 | 7 | 9 | 10 |
| Lead T − k | 3 | 3 | 2 | 1 | 0 | −1 | −1 |
| Supplied cutoff T − 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

The winning slope was 2, the upper limit of the search. All four
minimizers give the same seven cutoffs. The tie break chose an intercept
of 13/4 at T = 5 before rounding. Weighted training error was 0.170265
for the line and 0.170504 for the best constant, k = 1. With ordinary
squared error, slope 7/4 won and gave the same three test cutoffs.
The best ordinary constant was k = 3. Test comparisons below use the
registered weighted fit.

## Testing on fresh histories

Each of 64 training streams (1700–1763) supplied 80 scored panels per
world. Training scored the logged uniform site, including common
prefixes. The reader could only use that answer if it bought that site.
Each of 64 fresh streams (1900–1963) starts with 16 warmup panels on A,
then B and a scrambled B. After that shared history, B returns, its
shift changes, its face changes, or the scramble continues. The test
scores all sites from the fork onward. All settings use the same world
templates. The thresholds were held out from this fit.

The Brier score averages squared probability errors. Weighted error
counts each error twice when memory issued the forecast, keeping the
same denominator. Lower is better. Each row sums over 45,192 forecasts
across the four worlds, three thresholds and both fallbacks. False uses
on stable replacements count memory forecasts after a shift or face change.
A prompt return requires B in memory and inactive at the fork, with
correct first use after one through T new purchases. There are 384
return conditions per row.

| Strategy | k at 3, 7, 9 | Brier | Weighted | False uses on stable replacements | Uses on shuffle | Prompt returns |
|---|---|---:|---:|---:|---:|---:|
| Learned line | 0, 7, 10 | 0.12747 | 0.13625 | 264 | 528 | 356 |
| Fitted constant | 1, 1, 1 | 0.12649 | 0.13476 | 198 | 570 | 362 |
| One before | 2, 6, 8 | 0.12661 | 0.13549 | 248 | 589 | 375 |
| Fixed four | 4, 4, 4 | 0.13249 | 0.14919 | 859 | 665 | 359 |
| Wait for activation | 3, 7, 9 | 0.13062 | 0.14527 | 719 | 607 | 354 |
| Always on standby | 0, 0, 0 | 0.13021 | 0.13846 | 224 | 520 | 354 |
| Never | 11, 11, 11 | 0.13398 | 0.15253 | 1031 | 638 | 354 |
| Learned with wrong T | 10, 0, 7 | 0.13495 | 0.15260 | 979 | 612 | 354 |
| One before with wrong T | 8, 2, 6 | 0.13404 | 0.15157 | 964 | 626 | 358 |

Only the planner received the wrong thresholds (9, 3, 7). Activation
still used the true T. At T = 3 the learned reader always challenges
on standby. At T = 7 it behaves exactly like waiting. Cutoff 0 ignores
the fallback. Code 11 always means never. We shared identical paths
and kept their scores in the balanced comparison.

### Registered comparisons

A negative change favors the first strategy. We resampled **whole stream
IDs** 20,000 times, holding all their worlds, thresholds, fallbacks and
policy variants together. These descriptive 95% intervals are conditional
on this fit and the generator. The independent unit is the history.
Neither the sites nor duplicate strategies give extra replicates.

| First versus second | Weighted change | Paired 95% interval | Stream wins / losses | Thresholds improved |
|---|---:|---:|---:|---:|
| Learned vs fitted constant | +0.001495 | [−0.000716, +0.003765] | 29 / 35 | 0 / 3 |
| Learned vs learned with wrong T | −0.016351 | [−0.018978, −0.013701] | 59 / 5 | 2 / 3 |
| One before vs fixed four | −0.013694 | [−0.015860, −0.011519] | 62 / 2 | 3 / 3 |
| One before vs one before with wrong T | −0.016072 | [−0.018410, −0.013785] | 63 / 1 | 3 / 3 |
| One before vs waiting | −0.009776 | [−0.011395, −0.008142] | 59 / 5 | 3 / 3 |

The line used information about T. Scrambling that information hurt it.
It still missed the registered requirement to beat the fitted constant.
The supplied one-match lead beat both of its registered controls. That
result alone leaves open whether knowing T helps more than starting
early every time.

## Where the advantage came from

On a stable replacement, each opportunity at r = T − 1 is a chance to
stop the old rule from taking over on the next panel. Strategies can
change how often they reach that point. The counts below describe
histories produced by the supplied one-before strategy. Each threshold
has 7,532 stable replacement panels across the two fallbacks. Errors in
this table cover all four worlds.

| T | Opportunities one before | False uses, one before | False uses, fixed four | Error, one before | Error, fixed four |
|---|---:|---:|---:|---:|---:|
| 3 | 1,023 | 224 | 827 | 0.152375 | 0.192800 |
| 7 | 57 | 14 | 22 | 0.126198 | 0.126421 |
| 9 | 17 | 10 | 10 | 0.127909 | 0.128343 |

In the [exploratory checks](diagnosis.json), restricting the comparison
to seven and nine gave a change of −0.000329 [−0.001772, +0.000988],
with 30 wins and 34 losses. Against the fitted constant across all
three thresholds, one before gave +0.000735 [−0.001414, +0.002912],
with 33 wins and 31 losses. Neither comparison settles which is better.
Using the training window and uniform scoring site on fresh histories
also left the learned line slightly behind the fitted constant
(0.17752 vs 0.17649).

<details>
<summary>All 48 scores by activation threshold, fallback and cutoff</summary>

Each row covers 7,532 panels. Shift, face and shuffle count uses of memory
in those worlds. Prompt counts returns out of 64. Challenges and occasions
with r = T − 1 cover all four worlds. The final column counts purchases
at the same site as fixed four with the same fallback, including cases
where different policies chose the same site.

| T | Fallback | k | Brier | Weighted | Shift | Face | Shuffle | Prompt | Challenges | r = T − 1 | Same site as four |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | random | 0 | 0.13026 | 0.15250 | 51 | 47 | 238 | 52 | 7532 | 398 | 1881 |
| 3 | split | 0 | 0.13026 | 0.15250 | 51 | 47 | 238 | 52 | 7532 | 398 | 1586 |
| 3 | random | 1 | 0.12658 | 0.14995 | 51 | 42 | 267 | 54 | 4248 | 500 | 4553 |
| 3 | split | 1 | 0.12693 | 0.15043 | 50 | 47 | 267 | 52 | 4249 | 454 | 2375 |
| 3 | random | 2 | 0.12988 | 0.15586 | 54 | 66 | 289 | 58 | 2972 | 812 | 5487 |
| 3 | split | 2 | 0.12654 | 0.14889 | 58 | 46 | 244 | 61 | 2915 | 823 | 2837 |
| 3 | random | 3 | 0.14043 | 0.18041 | 162 | 172 | 273 | 50 | 2378 | 761 | 5986 |
| 3 | split | 3 | 0.13923 | 0.17918 | 156 | 163 | 282 | 52 | 2365 | 770 | 3445 |
| 3 | random | 4 | 0.14659 | 0.19376 | 210 | 215 | 285 | 52 | 2033 | 758 | 7532 |
| 3 | split | 4 | 0.14476 | 0.19184 | 184 | 218 | 322 | 54 | 2051 | 742 | 7532 |
| 3 | random | 8 | 0.15095 | 0.20310 | 247 | 261 | 277 | 50 | 1502 | 741 | 6143 |
| 3 | split | 8 | 0.14704 | 0.19578 | 213 | 231 | 292 | 52 | 1475 | 731 | 4488 |
| 3 | random | 10 | 0.15143 | 0.20433 | 249 | 265 | 280 | 50 | 1349 | 740 | 6243 |
| 3 | split | 10 | 0.14685 | 0.19543 | 214 | 223 | 296 | 52 | 1334 | 733 | 4515 |
| 3 | random | 11 | 0.15160 | 0.20474 | 251 | 265 | 281 | 50 | 0 | 740 | 6409 |
| 3 | split | 11 | 0.14673 | 0.19502 | 212 | 223 | 293 | 52 | 0 | 734 | 4560 |
| 7 | random | 0 | 0.12842 | 0.13011 | 7 | 2 | 15 | 62 | 7532 | 79 | 1881 |
| 7 | split | 0 | 0.12842 | 0.13011 | 7 | 2 | 15 | 62 | 7532 | 79 | 1586 |
| 7 | random | 1 | 0.12412 | 0.12475 | 0 | 1 | 10 | 64 | 4248 | 87 | 4553 |
| 7 | split | 1 | 0.12490 | 0.12668 | 2 | 5 | 20 | 64 | 4249 | 89 | 2375 |
| 7 | random | 2 | 0.12615 | 0.12837 | 1 | 4 | 31 | 64 | 2972 | 93 | 5487 |
| 7 | split | 2 | 0.12458 | 0.12572 | 3 | 0 | 16 | 64 | 2915 | 79 | 2837 |
| 7 | random | 4 | 0.12489 | 0.12718 | 9 | 5 | 21 | 63 | 2033 | 87 | 7532 |
| 7 | split | 4 | 0.12345 | 0.12566 | 6 | 2 | 26 | 63 | 2051 | 104 | 7532 |
| 7 | random | 6 | 0.12488 | 0.12634 | 0 | 5 | 18 | 64 | 1652 | 115 | 6201 |
| 7 | split | 6 | 0.12364 | 0.12605 | 5 | 4 | 30 | 64 | 1667 | 109 | 4575 |
| 7 | random | 7 | 0.12591 | 0.12942 | 16 | 17 | 16 | 61 | 1584 | 111 | 6206 |
| 7 | split | 7 | 0.12333 | 0.12625 | 9 | 13 | 24 | 63 | 1573 | 109 | 4546 |
| 7 | random | 11 | 0.12670 | 0.13200 | 24 | 26 | 27 | 61 | 0 | 111 | 6409 |
| 7 | split | 11 | 0.12355 | 0.12613 | 8 | 7 | 24 | 63 | 0 | 105 | 4560 |
| 9 | random | 0 | 0.13195 | 0.13276 | 4 | 1 | 7 | 63 | 7532 | 69 | 1881 |
| 9 | split | 0 | 0.13195 | 0.13276 | 4 | 1 | 7 | 63 | 7532 | 69 | 1586 |
| 9 | random | 1 | 0.12805 | 0.12812 | 0 | 0 | 1 | 64 | 4248 | 66 | 4553 |
| 9 | split | 1 | 0.12835 | 0.12863 | 0 | 0 | 5 | 64 | 4249 | 68 | 2375 |
| 9 | random | 4 | 0.12824 | 0.12870 | 3 | 1 | 3 | 64 | 2033 | 73 | 7532 |
| 9 | split | 4 | 0.12702 | 0.12798 | 4 | 2 | 8 | 63 | 2051 | 69 | 7532 |
| 9 | random | 6 | 0.12840 | 0.12855 | 0 | 0 | 2 | 64 | 1652 | 70 | 6201 |
| 9 | split | 6 | 0.12711 | 0.12788 | 2 | 2 | 8 | 64 | 1667 | 73 | 4575 |
| 9 | random | 7 | 0.12813 | 0.12847 | 2 | 1 | 1 | 64 | 1584 | 74 | 6206 |
| 9 | split | 7 | 0.12646 | 0.12717 | 2 | 5 | 5 | 64 | 1573 | 74 | 4546 |
| 9 | random | 8 | 0.12787 | 0.12846 | 4 | 2 | 4 | 64 | 1502 | 85 | 6143 |
| 9 | split | 8 | 0.12684 | 0.12735 | 2 | 2 | 4 | 64 | 1475 | 72 | 4488 |
| 9 | random | 9 | 0.12813 | 0.12926 | 5 | 4 | 8 | 64 | 1424 | 85 | 6204 |
| 9 | split | 9 | 0.12670 | 0.12709 | 2 | 0 | 4 | 64 | 1401 | 72 | 4549 |
| 9 | random | 10 | 0.12832 | 0.12961 | 6 | 5 | 7 | 64 | 1349 | 85 | 6243 |
| 9 | split | 10 | 0.12675 | 0.12723 | 2 | 0 | 5 | 64 | 1334 | 72 | 4515 |
| 9 | random | 11 | 0.12850 | 0.13003 | 8 | 5 | 8 | 64 | 0 | 85 | 6409 |
| 9 | split | 11 | 0.12678 | 0.12726 | 2 | 0 | 5 | 64 | 0 | 72 | 4560 |

</details>

## Verification and reproduction

The [measurement bank](tape.json) contains 6,144 panels and 201,326,592
shared reads, with zero ambiguous or wrong readings and byte-for-byte
restoration. Every reader gets 48 public signs and one hidden sign per
panel, each at 256 conditional restarts. That costs 1,204,224 restarts
per 96-panel path. Offline fitting and scoring are separate.

The [blind replay](blind.json) reconstructs decisions from public words,
uniform starting sites and [paid pairs](observations.jsonl). Within each
panel the order is world first, then path as listed in the replay.
[Actions](actions.jsonl) record stored rule, prior matches, remaining
alternatives, challenge site, split site and purchase. The [independent
audit](audit.json) reconstructed 491,520 training decisions and 430,080
test decisions, then checked the [scores](results.json) and paired
comparisons against [stream totals](streams.jsonl).

[Lean](Distance.lean) checks the exact search given the 48 measured
integer training losses. All four winning fits have zero lead at seven,
which excludes every strictly positive common lead for this search.
The [search receipt](evidence_search.json) and [lead receipt](evidence_lead.json)
link the six Lean statements to the replay through FormalGen. The
transfer scores and intervals remain empirical.

Run from this folder with managed disk scratch, Python, NumPy, Lean 4.35.0
and Matplotlib for the optional plot.

```sh
python3 -B fit_distance.py
python3 -B measure_distance.py
python3 -B buy_paths.py
python3 -B transfer.py --check
python3 -B diagnose.py
python3 -B audit_distance.py
python3 -B -m unittest -v test_distance
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
MPLCONFIGDIR="$TMPDIR/matplotlib" python3 -B plot_distance.py
```

## Next step

Balance the number of opportunities to intervene across thresholds.
Collect histories under a common policy, freeze each one a known distance
from activation, and branch from the same state to try a challenge or a
fallback. Give each branch one answer. Measure both prevented false uses
and delayed genuine returns. Can the reader learn the value of a challenge
from that comparison and predict it at a new threshold?

carrier: catalytic_tape
geometry: timing of a question relative to a threshold for trusting memory
tape-native loop: borrow, compare, restore, forecast, choose one question and revise
repro: python3 -B verify.py
hardware dependency: none
