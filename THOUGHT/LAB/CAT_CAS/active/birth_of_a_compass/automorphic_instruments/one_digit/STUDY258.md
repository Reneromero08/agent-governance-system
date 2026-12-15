# Study 258. The same prime guarantees with 10,240 readings

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**The Compass can use 10,240 readings in place of 49,152.** That
saves 38,912 readings per packet, or 79.17%. The [fixed-channel
precision thresholds](STABILITY257.md) survive. The minimum number
of readings remains open.

![How the neighbor of norm 3665 is reconstructed](SAMPLE258.png)

The important example is prime 733. Its ordered weights require
the mixed line at norm 3665. At 3664, one norm away, the response
is already determined by the lines at 229 and 80. Each step of
the decoder reconstructs it as a product. The same step removes
3700 as a free neighbor of 3701. This uses the recurrence for the
ramified Gaussian prime above 2. A window selected separately for
each reported coefficient then uses the **same** raw observations
to suppress leakage. The size of the fit drops from 1,267 to 620.
The observer still accounts for all 1,267 frequencies.

## What is recoverable

Use the [finite product class and proof](SAMPLING258.md) on the
radius-68 disk. Fix sine order 64, real part 7, times .87 times
the integers 0 through 10,239, arbitrary common log gain and
raw errors at most 9.5e-6 divided by 2 to the stated depth.
Orient by a difference of at least .2 above norm five. Keys
are the public Gaussian prime representatives and fixed clock
indices. No pilot or extra calibration sites enter the solve.

| Requested answer | Depth per site | Total extra precision bits | Extra message | Worst proven error | Worst simulated error |
|---|---:|---:|---:|---:|---:|
| 74 inner ordered pairs including the anchor | 27 | 276,480 | 0 | .02849 | .02439 |
| Inner pairs and 233 outer differences | 31 | 317,440 | 0 | .02241 | .01972 |
| All 307 ordered pairs | 33 | 337,920 | 1,414 bits | .03000 | .02949 |

Errors rounded upward. The middle row uses .03 on each signed
difference. Other rows use .03 per weight. Depth counts extra
precision relative to the base error and excludes the unspecified
base representation. Each row is a separate packet choice. The
numerical test stores fixed-point integers for replay. Their
file size is separate from the precision model.

[The two opposing-world tests](audit257.py) still exclude depth 26
for inner recovery and 30 for differences even at arbitrary times.
The odd data cannot recover the outer means. A separate encoder
that knows them uses 1,417, 1,415, 1,414 and 1,414 bits at depths
31, 32, 33 and 34 with this equal-cell construction. The exact
message floor is 1,414. The minimum compatible depth is still open.
The archive calibration bill for only three primes in
[Study 257](STUDY257.md) has a narrower target and different units
of aggregation.

## What no observer on this channel can do

| Task and noise depth | Necessary sites, adaptive | Necessary sites, fixed | Sufficient sites |
|---|---:|---:|---:|
| Inner ordered pairs at 27 | 128 | 149 | 10,240 |
| Outer differences alone at 31 | 234 | 234 | 10,240 |
| Both together at 31 | 349 | 382 | 10,240 |
| All ordered at 33 with outer mean information only | 342 | 382 | 10,240 |

With 348 readings at depth 31, even an adaptive observer faces a
specific obstruction. Freeze all primes through 68 and vary the
higher ones. Their mutual products cannot fit on this disk. Their
effects are therefore exactly linear before taking log magnitude.
The [lower certificate](lower258.json) supplies 348 real directions
whose combined response is small enough. Follow the observer on
the central replies. The 347 differences from the first reading
leave a nonzero direction free. Changing the gain and using the
allowed errors makes two opposite worlds follow that very path.
A requested coordinate differs by .060002 or more. See the
[argument and its scope](SAMPLING258.md#a-site-obstruction-that-survives-adaptive-queries).

The first two columns are lower bounds. Their difference by
itself says nothing about whether adaptation can save a reading.
The construction does not assume continuity of the adaptive rule.

## What we actually tested

* [Registration](PLAN258.md) at `2792e99fb` records the preliminary
  length and spacing search. The first proposed certified length
  passed. The shorter estimates are diagnostic failures of that
  design calculation. They cannot establish impossibility.
* [Forecast](thin258.json) at `e1aaa4a14` pins the lengths,
  amplification vector, depth and side codes. The [observer](observer258.py)
  at `5bdd53810` sees only its packet and public design. [Outputs](sealed258.json)
  at `1cf94221a` precede the [grader](grade258.py) at `23231600c`.
* Nine product cases include the two deliberate adversaries at
  both signs, an anchor at the floor, a conjugate control and
  both ramified endpoints. Each is tested clean and at two
  opposite raw sign attacks. At depth 27, 1,998 of 1,998 inner
  pairs passed. At depth 31, 6,291 of 6,291 differences passed.
  At depth 33 all 8,289 ordered pairs passed with the side code.
  There were no abstentions. The opposing-world examples were
  known, and the tests deliberately target the limiting lines.
  Finite floating tests also passed for outer differences at 27.
  This does **not** exclude the lower-depth midpoint transcript.
  A finite set of signed perturbations leaves many errors untried.
* The synthetic source expands every Gaussian product independently,
  using extended precision for the phasors. The decoder uses double
  precision and clips to the analytic coefficient bounds. The
  theorem concerns exact arithmetic. Neither implementation's
  floating error has a uniform certified bound.
* The separate **retrospective** replay regenerates the original
  odd waves at the same 76 spectral levels and first reproduces
  their historical packets. On one depth-27 sign attack aligned
  to norm 3665, all 228 ordered pairs at primes 73, 89 and 97
  agreed with the archived independent even-sector intervals to
  .03. Maximum distances to the farther endpoint were .000080,
  .000199 and .001188. Swapping the two outputs passed 3/228.
  Cyclically shifting the level keys passed 0/228. These checks
  use known numerical levels and conditional references. They
  cannot prove existence of a cusp form or certify all 307
  directions on those levels.
* The tested workload was 81 synthetic packets and 76 numerical
  archive packets, or 1,607,680 scalar positions when each test
  is charged afresh. The 11 batched buffer loans include one
  same-data gain replay. The observer restored the borrowed
  integer arrays exactly. No optimal working-memory claim is made.

## When a clean score hides a collision

After the frozen grade I added two negative controls and a preflight
rule. These are follow-up diagnostics. They change none of the
earlier predictions or scores.

[The midpoint construction](midpoint258.py) rounds each midpoint
to a tick of $10^{-18}$. It uses Arb to check every raw reading
against **both** exact products and saves the complete
[tapes](midpoint258.json). Each has 10,240 sites. The table
counts raw errors in those ticks.

| Prime | Depth | Allowed error, rounded down | Largest error, rounded up | Answer forced from the common tape |
|---|---:|---:|---:|---:|
| 733 | 26 | 141,561 | 111,768 | .000000065041 |
| 3701 | 30 | 8,847 | 8,639 | .000001054229 |

The true targets are +.030001 and −.030001 for an inner weight at
733 and for the outer difference at 3701. Even 43 refinement
steps cannot make one answer safe in both worlds. The depth-30
tape is allowed at depth 27 too. This directly falsifies any
generalization from the clean score at 27 to universal recovery.

[The preflight rule](guard258.py) receives only public price
intervals and query keys. The lower endpoint comes from an
opposing-world certificate and the upper endpoint comes from
the thinned decoder. It distinguishes three cases before sampling.

* **Covered** means the decoder proves the requested tolerance.
* **Obstructed** means some allowed transcript necessarily defeats
  any universal guarantee on this channel.
* **Open** means neither direction has been proved for this price.

Across 306 non-anchor targets, 110 depth intervals are exact, 195
differ by one bit and only prime 101 differs by two (11 through
13). The anchor has a separately priced upper guarantee only.
At depth 27, the [guarded replay](guard258.json) released all
74 pairs and 229 outer differences on one shared packet.
It refused 3701 and 3853 as obstructed, and 4001 and 4481 as
open. All 303 released answers passed on the known challenge.
This additional replay reused the depth-27 experiment design.
An isolated refusal purchased zero readings. At depth 31 every
target was covered. These statuses describe the uniform
mathematical contract. The sample implementation assumes a
correctly calibrated packet, clock and orientation. It has no
oracle for detecting a violation of those assumptions.

## Independent checks

[Eight OpenCode Go DeepSeek Flash reports](delegate258.json)
cover exploration and review. The retained proof fixes two
problems in the suggestions. A single Dirichlet factor need
not have squared decay, so the proof uses ranked distances.
The obstruction has to hide both signs, so its denominator
uses the less favorable gain.

The [second interval calculation](audit258.json) uses a separate
arc traversal and direct Arb trigonometry. It verifies every one
of the 620 comparison rows, including 14,131,159 near contributions.
The largest weighted propagation factor is below .342. The
[Lean development](CompassSample.lean) checks 15 lemmas. Two
[linked FormalGen equations](../precision_limits258/) check the
squared leakage and its log charge on four exact rational
transfers. The remaining analysis is given in the
[proof note](SAMPLING258.md).

## Next obstruction

The window still treats many weak directions as independent and
charges their worst errors together. The next test should exploit
the full multiplicative structure in the inverse, including
direction-specific cancellations. A credible improvement must
quote a smaller packet before grading and still pass both
adversaries. Keep the 349 lower bound separate from any
optimization over a preferred family of clocks.

## Replay

Use the Lab disk Scratch launcher environment, python-flint 0.9.0
and Lean 4.35.0. All commands run sequentially from this folder.
The compact verification replays the prices, grading, lower
witnesses, source pins and linked certificates. The full checks
also regenerate the direct sums and numerical packets.

~~~bash
set -eo pipefail
bash ../compass_cpu.sh verify258.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits258 --strict --verify-lean
for task in thin258 lower258 audit258 run258 grade258 midpoint258 guard258 plot258; do
    bash ../compass_cpu.sh "$task.py" --check
done
~~~

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify258.py --check
hardware dependency: none
