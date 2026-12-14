# From deciding which bits matter to generating equivalent questions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language

Reader 34 needed every bit to represent ten-bit parity.
Reader 35 found one row, 1023. Flipping **any two bits together**
leaves parity unchanged. Nine independent changes now generate the
512 members of either class. The [regression](rule35.holo) checked
all 9,216 single-generator loans and restorations. This was a known
failure, excluded from training.

## What the Compass chose

The [plan](JOINT_PLAN.md) supplies binary linear projection, elimination,
a checker that returns a mistaken merge, a coordinate fallback and an
objective. Reader 34 establishes which coordinates can affect the future.
Given a counterexample x,y the learner takes one differing response bit.
Its [choice](discover35.holo) of 128 programs was unique. Use XOR, compare
to x, perturb all active positions. A 1 in the proposed row records a
change of that response bit. Keep the row if it distinguishes x,y.
Otherwise retain the lowest changed coordinate. Retry until all remaining
generators preserve both observations and projected successors.

On 48 static practice banks made with earlier recovered sensors, the
program kept 219 bits across the banks versus 263 with the rule disabled.
It fell back 74 times versus 263, using 2,274 point and shift requests
versus 789 after the shared support step. These are scores for one
execution of each rule. Training evaluated the entire small grammar.
The checker is an important supplied capability. In particular it can
check whole sets of inputs in one request. The sensor planner did not
enumerate the space of possible masks.

## Tests frozen in f6194d73c

[Transfer protocol](JOINT_TRANSFER.md) and [48 finite systems](dynamics35.holo).
Independent exhaustive partition refinement checked future behavior.
Each row reports bits summed across 16 systems. The direct rule keeps
the old coordinates if linearization at zero fails certification.

| System | Coordinates | Learned | Direct | Smallest linear model reached | Fewest behavior classes reached |
|---|---:|---:|---:|---:|---:|
| Hidden cycle with affine readout | 115 | 59 | 59 | 16 | 16 |
| Hidden cycle with nonlinear readout | 120 | 110 | 109 | 4 | 0 |
| Static mixture | 112 | 112 | 112 | 16 | 0 |

All learned models preserved the observations. The nonlinear six-bit
case at index 4 kept 64 states. Four suffice using translations, and
there are only two distinct futures. Improving the search and expanding
the representation are separate problems.

## Five distinct questions with up to two false replies

Use shifts that preserve the public column of the requested question.
After learning the rows, at most six additional nonzero generator
combinations suffice to seek four legal alternatives, accounting for
two forbidden endpoints. The goal is one noiseless binary answer.
Each cell counts certified schedules among 32 [banks](cuts35.holo)
of widths 16, 32, 64 and 128.

| Public sensors | Learned | Coordinates | Random list | Sample matching columns | Direct elimination |
|---|---:|---:|---:|---:|---:|
| Parity | 32 | 0 | 0 | 19 | 32 |
| Mixed | 27 | 15 | 0 | 26 | 32 |
| Singleton control | 0 | 0 | 0 | 0 | 0 |

All 59 learned certificates passed all eight hidden choices and all
16 sets of at most two corruptions against the separate sensor code.
That is 7,552 correct trials, 37,760 paid readings and zero restoration
failures. All 32 impossible controls were refused. The singleton bank
permits just the target and its complement, too few distinct questions.

| Public sensors | Group requests | Shift requests | Point requests |
|---|---:|---:|---:|
| Parity | 1,994 | 2,006 | 16,064 |
| Mixed | 2,374 | 22,613 | 114,455 |
| Singleton | 1,952 | 1,920 | 179,840 |

Sampling got the same cap in total logical requests, with early stopping.
A shift test can evaluate several sensors and produce a witness. The
comparison does not equalize CPU cost. Direct elimination sees public
sensor formulas and solves all 64 feasible banks. All five learned misses
were refusals at width 16, mixed indices 0, 3, 5, 6 and 7. In the first,
65535 XOR 65492 = 43. The fallback protects bit 0 although the failed
AND sensor uses bits 1, 3 and 8. Preserve these cases as regressions.
Can a new program isolate relevant changes from the witness alone?

## Verification and inheritance

The [weight receipt](reader35.holo) uses 896 permitted parameters.
Demanding 792 responses gave rank 712. Selecting the 688 protected and
24 newly read positions gave rank 712 of 712. All old instructions
survived. Maximum drift on protected responses was below 1.73e-14.
The 80 unpromised earlier padding positions changed. Cold checks rejected
520 instruction mutations, accepted 104 silent changes and recovered
the parent by rollback. The 1,408 retained checks matched exactly and
the [1,325 historical cases](first35.holo) differed by at most 6.67e-16.

[JointMoves.lean](JointMoves.lean) checks conditional properties of moves and
separation. After scoring, [FiveReadings.lean](FiveReadings.lean) checks
that two binary reply words can produce a common transcript exactly when
their distance is at most the sum of their corruption allowances. At five
readings with two errors on either side the required distance is five.
The [independent audit](distance35.holo) explicitly intersected error balls
on submitted lists and checked all 1,024 pairs of five-bit words. The
FormalGen checks cover these statements. Empirical replay covers the
Python programs and the weight edit.

Run in the Lab Python environment with the locked Lean toolchain.

```sh
python -B run_joint_moves.py check
python -B joint_threshold.py check e02ec2cf49151a332f63147aeaf889ddf231b14a2a6ff6bcf1d7118f6ca8ebcf
```

carrier: catalytic_tape
geometry: families of states related by translations that preserve every future reading
tape-native loop: flip a generated direction on a borrowed record, compare observations, unflip and verify SHA-256
repro: python -B run_joint_moves.py check
hardware dependency: none
