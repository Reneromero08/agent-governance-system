# Study 264. Which times and directions make a complex midpoint knowable?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Previous result](STUDY263.md) / [Proof and assumptions](BASIS264.md) /
[Registered plan](PLAN264.md) / [Formal receipts](../precision_limits264/)

## The result

For the known double-zero family, **six distinct times are
necessary on at least one path and 103 suffice** for the
specified worst-case diameter. A single complex projection
chosen before measurement dropped the best passing count
from 113 to 103 along this search. Reusing discarded pairs
raised the proved floor from five to six. The exact minimum
is open. These are two different kinds of progress.

We want to locate the midpoint of two zeros of the finite
order-64 Primon wave near .75 + 10i. There are 139 unknown
real prime perturbations and an unknown constant log gain.
Only log magnitudes at selected times on the real-part-seven
line are observed. Each time means one sample at imaginary
part .87 times its integer index, chosen from 0 through
10,239. The cap per log reading is 9.5e-6 divided by 2^27,
including quantization. The requirement is a diameter of at
most **62.025793 millionths** among all compatible midpoints
in the complex plane. One must count the pair in the .2 disk.
The model, signs, priors and charges are specified in the
[derivation](BASIS264.md).

This is an analytic stress test within the same finite model.
The 76 numerical Picard levels and .03 per-weight tolerance
remain frozen. No new band, archive sample, or physical
singularity enters. This test by itself certifies neither new
prime identities nor the existence of a physical wave. Individual
root resolution remains a separate problem near a double zero.

![Where time placement matters](TIMES264.png)

## 103 carefully placed samples beat the first 128

An actual pair of opposite perturbations agrees with the same
rounded observations on the whole first 128 times. Direct
root disks force the midpoints at least **72.110434 millionths**
apart. Even a perfect inverse algorithm cannot certify the
target there. On the passing schedule just 21 sites lie in
the first 128. The remaining 82 are spread out to time 9442.
The observer has random access. Sensing fewer times may
require waiting longer if times are available only in sequence.

The original prediction of a sub-128 solution from the early
pool failed. So did all six naive cuts by prior price mass.
The first path with common support tried 127 sizes. The old
308-site control was the only passing arm. The field
`beats_prefix` in [the initial record](pool264.json) has
a vacuous true value because the missing prefix is assigned
309. Neither early arm passed. [The follow-up](REFIT264.md)
corrects the interpretation. One numerical solver fallback
is retained in the initial record.

| Design | Sites | Upper diameter in millionths |
| --- | ---: | ---: |
| Prior joint schedule | 308 | 61.192095 |
| First 128, refitted | 128 | 72.874596 |
| Equal weighting of five prices | 136 | 61.999304 |
| First refusal on that path | 135 | 62.062858 |
| Same 135, new direction | 135 | 61.757949 |
| Prioritize near-horizontal strips, first budget stop | 120 | 61.657605 |
| Compare six candidate deletions, original lines | 113 | 61.940491 |
| Selected times before the new projection | 103 | 62.359260 |
| Selected times with the new projection | **103** | **62.025141** |
| Next rejected support after three more lines | 102 | 62.073276 |

The 135-site refusal is instructive. A search over 16 projected
extrema found no obstruction, which by itself would have been
inconclusive. Adding one valid strip gave a positive certificate
on that exact schedule. The second refit was stopped at 120.
The next attempt to reach 110 with the old normals got to 114
with one candidate and 113 with six. It missed its forecast.
All schedules are proposals. Only the interval checks count.

## Where the complex plane decided the result

![Projected bounds near the real axis](TILT264.png)

The reader projects the first variation of the complex midpoint
onto lines. Start with three lines, at 22.5, 90 and 157.5 degrees,
and two amplitude bounds. Every line costs a signed combination
of the same observations with exactly zero total weight, plus a
debit for any coefficient mismatch. Their intersection gives a
polygon. Its loosest vertex suggests which direction to price
next. This needs neither a new time nor an extra wave value.

The sealed algorithm chose $3\pi/256$ on the 103 sites.
The resulting bound cleared the target by just **652 ticks
of 1e-12**. This includes the nonlinear log cost and the analytic
tail of the midpoint series. A horizontal row would give
62.063364 millionths and leave the reader unable to certify.
The [later angle sweep](ablation264.json), registered after
the point grades, compared adding each of 256 lines separately.
Only indices 3 and 4 passed, at 62.025141 and 62.025623.
The other 254 refused. On the next 102-site schedule all 256
refused. This concerns one grid, one extra line and these
particular designs. It supplies no impossibility at 102.

## How the lower bound went from three to six

Imagine asking for readings and always receiving the rounded
baseline column. At some times two different waves can give
exactly this reply within the sensor error. For every pair
we construct a set of **exceptions**. Everywhere outside the
set both waves can still be true. If the two midpoints are
too far apart, the observer must visit the set at least once.
Inside the set, separation might still fail.

1. [Three disjoint sets](wall264.json) of 17, 25 and 2,034
   sites forced three distinct hits. The forecast of five
   disjoint sets failed.
2. The [conditional proof](cover264.json) grants the observer
   whole blocks of sites for the price of a single hit.
   Even with that advantage 39 pairs across 24 branches
   forced five distinct hits. A depth-six tree exhausted
   the 384-node budget. No depth-seven search ran.
3. [Reusing 243 proposals](reuse264.json) from both successful
   and abandoned branches, plus the first three pairs,
   gave **160 distinct sets** on one baseline. All 246 passed
   the log and midpoint checks. The forecast that five sites
   would suffice for this bank failed. A search with dominance
   pruning and another with only duplicate removal and caching
   eliminated five hits in 29,052 and 57,662 states respectively.
4. The [independent check](six264.json) recomputed the site
   sums column by column, rebuilt the sets, and directly
   enclosed both displaced zeros of both waves for all 246
   pairs. The smallest verified direct separation was
   **62.093909 millionths**. A third calculation tried every
   next time in the smallest remaining set, using literal set
   intersection for the last hit. It excluded five again,
   with 57,440 failed states. All three searches terminate
   at the stated depths. No sampling probability enters.

This binds an adaptive reader too. It has a deterministic
path on the same valid baseline. If that path misses one
pair's set, either world can give every answer on the path.
The reader cannot know which world it is in. There is no need
for a single pair to defeat every policy, or for a policy to
choose its times in the order of the proof.

### What a short list really buys

Times **16, 0, 72, 35, 130 and 206** hit every original set.
Thus six is the exact hitting number of those 160 sets.
It is a lower bound for the full recovery task. We froze
the list and constructed [one more pair](counter264.json).
It agrees at all six sites but has a directly verified
midpoint separation of at least **1,081.127290 millionths**.
This is over 17 times the target. It even forces a worst
point error of at least half that separation on this list.

This new pair was held out of the six-hit proof. Its
exception set contains 10,232 sites, leaving just eight
where we certify agreement with the baseline. The large
separation makes this a good refutation of one list. The
large exception set makes it easy for many other lists to
hit. Defeating one six-site schedule cannot establish seven.

## Sparse reader and transmission

The [design](angle264.json) was sealed before the three
[challenge columns](off264.json). The [reader](pick264.py)
receives only ordered integers and the known family and
design. It centers the integers before converting differences,
fits a box vector with a free offset, checks its residuals
with intervals, bounds the residue series through order ten,
and restores the borrowed column. Its [answers](pick264.json)
were committed before [direct grading](direct264.json).
All three passed, with no abstentions in the registered calls.

| Control | Log gain | Point error at most, millionths |
| --- | ---: | ---: |
| First constructed wave | -1/4 | 14.375868 |
| Same wave translated | 1/4 | 14.375868 |
| Second constructed wave | 3/4 | 14.485472 |

The fitted vector, residual bound and reply were identical
under translation. The uniform point allowance is 62.025143
millionths after paying two ticks for the surrogate. The
diameter proof uses all signs of the 139 free directions.
The two hidden vectors are controls within that box. They
are neither 76 new archive tests nor a frequency estimate
for successful fitting. The numerical solver may refuse.

| Field | Raw bits | Stored bits |
| --- | ---: | ---: |
| Count and 103 time indices | 1,451 | 1,456 |
| Six signed price vectors, masks and direction header | 23,350 | 23,352 |
| 103 signed log integers | 6,489 | 6,496 |
| Status and two local coordinates | 81 | 88 |
| First exchange | **31,371** | **31,392** |
| Repeat with shared design | **6,570** | **6,584** |

Each call costs 2,781 depth increments. Observations fell by
205 of 308 (66.6 percent). Before the reply, the stored cost
fell from 58,744 to 31,304 bits. The codec checks all fields.
For all three tests with design reuse the total is 44,560
padded bits including replies. We count 309 transmitted
readings, 206 distinct underlying sensor values and 8,343
increments if all three are charged. The translated copy
can be formed without a third physical observation.
Ordered sites and intact channel identities are assumed.
Audit digests, software and the common physical model are
outside this wire format. These prices apply to this fixed
representation. The proof does not minimize communication.

Offline design costs include the full model bank, 140
initial price tests, 276 refit steps with 802 new LP fits
and 578 unchanged rows reused, 69 follow-up deletion trials,
78 deletion comparisons and 23 extra line fits in the
angular search, 512 line comparisons in the later ablation,
and the adversarial search described above. The old 308
support is prior design information. None of these choices
uses a hidden trial wave, gain or realized clean reading.
The pair-generating and direct grading passes have access
to the analytic control data. The reader has no such access.

## Verification boundary and failures

The [ten Lean lemmas](CompassCover.lean) cover the common
adaptive path, the distinct-hit induction, gain cancellation,
relaxed pair inequalities, and charge arithmetic. The
[paired FormalGen replay](verify264.py) certifies two linked
equation witnesses for the fixed-width exchange. It uses
the five-hit conditional proof, the 103-site design and
the old 308-site design. The later six-hit result is an
independent finite verification using the same hit principle.
The analytic estimates, bank construction and finite search
are outside the Lean kernel. No fully formal proof of those
parts is claimed.

The initial FormalGen mechanism records used quoted integers.
The audit rejected them and passed with numeric witnesses.
A second error was operationally important. The original
combined verifier at 9fee8dc5e ran a default HiGHS solve and
then the reader's single-threaded solver in the same process.
All three reader proposals failed there. The standalone reader
reproduced all sealed bytes. [One variable](isolate264.py)
reproduced the process-order failure without any wave data.
On this installation default followed by one thread gave
statuses 0 and 4. Starting single-threaded gave 0 and 0.
The [fixed verifier](verify264.py) launches each numerical
stage in a fresh process and checks the entire original
record byte for byte. Neither reply nor sensor budget changed.

The [nine review jobs](delegate264.json) used OpenCode Go
DeepSeek Flash in Complementary mode. They supplied proposals
and objections only. We used the joint support and tilted
projection suggestions. The review also challenged the use
of a relaxed surrogate. Its nonlinear feasibility is unknown.
The diameter over the enlarged set is sufficient for the
reported point bound, as shown in [the derivation](BASIS264.md).
All claims here rely on local verification.

### Local record

| Step | Local commits |
| --- | --- |
| Initial design, failure and refit | f33568c74, bda5393d7, 05e9818e2, 901fbc399 |
| New directions and sealed schedule | 7c34036e1, cbe32f2ba |
| Reader, columns, answers and grade | f5ae53691, c3c3051a4, 1d8cb4c6d, 5495b901d |
| Angle control and results | bf56ad6b1, 77eba1310 |
| Initial three and conditional five | d31243c58, 9958bab20, 456722688 |
| Lean, isolation and linked receipts | 3cbee8cfc, a4ea8adbd, a8f0e2134, 3386bba58 |
| Reuse, challenge and direct six-hit check | 994f1a775, 26845c527, f6e253af8, 281e65cac, 5f909847a |
| Figures | 705032816 |

From this directory with a managed disk-backed TMPDIR,
Python 3.14.4, python-flint 0.9.0, NumPy 2.3.5, SciPy
1.16.3, Matplotlib 3.11.2, the Lab FormalGen installation
and Lean 4.35.0, run the following. The first command
regenerates the rounded baseline in Scratch, checks the
sealed schedule, the coupled proof, the angle sweep, the
reader, both receipts and the plots. The remaining commands
verify the later set system and counterexample. The direct
checker independently reconstructs the masks and excludes
five hits without rerunning the slower proposer.

~~~bash
set -e
bash ../compass_cpu.sh replay264.py --check
bash ../compass_cpu.sh counter264.py --check
bash ../compass_cpu.sh six264.py --check
~~~

To repeat the slower mask comparison use
`bash ../compass_cpu.sh reuse264.py --check`. The optional
`bash ../compass_cpu.sh search264.py --check` repeats all
proposal searches, including the expensive 384-node tree.
Verification of the stored proof needs no agreement about
which unused proposals a solver should choose. The
installation-specific solver diagnostic has its own command
`bash ../compass_cpu.sh isolate264.py --check`.

## What comes next

The next gap is between hitting a finite list of known
obstructions and controlling all possible waves. Alternate
between a short hitting list and an adversarial search on
that list. Give priority to pairs whose certified exception
sets are small or cut across many remaining candidate lists.
Record any list that passes the finite test and fails
the analytic one. A large gap alone is a poor selection
criterion. The new pair that beat the six-site list is the
first control for this distinction.

Preserve the same family and levels. A sufficient schedule
still needs a whole-set diameter proof. A stronger necessary
count needs a proof that **all** smaller lists fail. The
other open problems include generalizing to unknown baselines
and the full finite product, giving calibrated outside-family
refusals, and obtaining joint limits on measurement and
communication. This is progress on Primon knowability.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay264.py --check
hardware dependency: none
