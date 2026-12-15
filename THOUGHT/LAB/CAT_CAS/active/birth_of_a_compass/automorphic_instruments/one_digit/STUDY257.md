# Study 257. Pricing three unfamiliar primes before their answers

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**One shared packet recovered all six ordered weights on all 76
levels.** The frozen main rule requested 881,090 extra precision
bits. A simpler rule, registered alongside it, got the same
worst-case coverage for **721,450**. It reads the range of one
noisy pilot. If that range exceeds 1.2 it orders real part 6 at
13 extra bits per site. Otherwise it orders real part 4 at six.
Only levels 48 and 57 needed the upgrade. Extra digits alone
cannot fix their bias at 97 on real parts 4 and 5.

![Precision bills on the stored Picard panel](TRIAL257.png)

This comparison is conditional on the stored numerical waves and
the independent reference assumptions. A separate
[proof for one fixed channel](STABILITY257.md) gives matching
worst-case precision thresholds for the **whole finite model**.
The two experiments answer different questions.

## What was blind

The [protocol](PLAN257.md) at `591bb0245` fixed the three unseen
targets, decision rules, perturbations and grades before extracting
any of their new odd packets. The 76 spectral levels were already
familiar from [Study 256](STUDY256.md). No new band. The two weights
at each prime are ordered relative to the larger weight above 5.
Pass requires error at most .03 on **every** ordered weight.

* `353e6c439` bound the gain-shifted pilots. The observer saw anonymous
  centered integer vectors only. One random and four signed perturbations
  per level were shuffled, making 380 pilot inputs.
* `52ce463e2` fixed the action prices. `73f8569a3` sealed all purchased
  outputs before the independent even inversion. Each policy pays for
  a fresh measurement at the depth it orders. Different policies
  share simulation work but never use another policy's answer.
* `a2f5ff353` kept all first companion intervals. `85921533a` recorded
  **73 safe, 3 open** on the main joint policy. There were 365
  definite trial passes and 15 open. All three open cases came
  from prime 97 on IDs 48, 57 and 68.
* The second grid was fixed at `e2fc501fa` before the first score.
  It selected the 50 levels with any reference width over .003.
  Intersecting both grids at `66a7a2b27` settled the original
  predictions with no change to any decisive verdict. We separately
  repeated both inversions on the three original open cases.
* `45826b626` records a further, retrospective refinement on 28
  levels with price or clean-threshold disputes. It settled all 27
  remaining joint depth intervals and the clean result at 73 on 48.
  The earlier grades and predictions remain available.

All three stages re-evaluate the same observer, gains, restoration
and prices. The grader reads the spectral seeds, inverse symmetry
and normalized even sector, including both mixed products above
$5p$. The odd observations never enter the even fit. Its reference
boxes require the stated spectral window, coefficient bounds,
normalization and pairing of both sectors. This tests recovery given
those premises. The calculation neither establishes existence of the
levels nor licenses inference about a physical singularity.

## The measurements and their cost

There are 1,535 shared sites $t_j=j\pi/\log73$ per packet. Every
listed policy takes one pilot and one fresh packet per level.
That is 233,320 raw readings per full pass. Noise can choose each
raw log independently within $9.5\cdot10^{-6}2^{-b}$ at additional
depth $b$, before centering. The observer has no seed, level ID,
noise pattern, clean tape or truth. An unknown constant gain
cancels. The reader returns the original borrowed vector intact.

The order-64 fit estimates lines at $5,25,p/5,p$ with the same
dictionary through 128. The last response row, divided by twice
the absolute angular cosine, sets the price by targeting radius
.018. Forecast depths at real parts 4, 5, 6 were respectively
2/5/9 at 73, 4/7/10 at 89 and 6/10/13 at 97. The joint policy
chooses one setting and reprices all three at the maximum depth.

| Frozen policy | Levels guaranteed | Joint trial passes | Extra precision bits | Online setting bits |
|---|---:|---:|---:|---:|
| Real part 4 | 74 | 370 / 380 | 699,960 | 0 |
| Real part 5 | 74 | 370 / 380 | 1,166,600 | 0 |
| Real part 6 | 76 | 380 / 380 | 1,516,580 | 0 |
| Anchor gap below 1/3 | 76 | 380 / 380 | 721,450 | 76 |
| Range above 1.2 | 76 | 380 / 380 | 721,450 | 76 |
| Main, range plus angular adjustment | 76 | 380 / 380 | 881,090 | 152 |

These are per-pass costs. The five disturbance runs repeat them.
Two bits per adaptive request were reserved in the protocol, including
a refusal symbol. The binary controls need one when refusals are
excluded. No policy refused. Fixed schedules, clock, binding and
price tables are shared. Three separately charged main policies used
254,810, 494,270 and 881,090 extra bits for 73, 89 and 97, totaling
1,630,170. They all passed. No joint reversal or one-level identity
shift passed any of the 380 main trials. Reversals on single primes
occasionally pass when the true pair is very close.

The main rule moved 26 levels to setting 5 because of its angular
guard. Every one could have stayed at 4. Its extra charge was exactly
$26(10-6)1535=159640$. The simpler warning had room to spare.
Below it the maximum clean range was 1.081462 (rounded up), and
the two high ranges exceeded 1.476. The range can move by at
most .000019. This supports the cheaper control on these targets.

**The clean-failure prediction was false.** At setting 4, the rule
flagged 48 and 57 for each prime. It matched both clean misses at
89 and 97. At 73 on 48 the clean error is between .029973035573
and .029973120120, just inside tolerance. A legal noise realization
at setting 4 and depth 6 raises it to at least .030008159731.
A good warning for robust recovery can be a false alarm for clean bias.

## Knowing the prices and learning when to use them

The following calibration used the grades. Keep the same three
settings, grid, four-line decoder, one depth-zero pilot and at most
one fresh packet per level. Charge the worst permitted errors
independently on each level. For a positive price the grader
intersects a square-root remainder bound and a secant bound on
the entire error cube. It also renders adverse raw vectors, then
centers and decodes them again. An open enclosure is insufficient
to prove either failure or success. Each lower bound has a clean
failure or an actual perturbation at the cheaper depth. An attack
at a given depth is legal at every coarser depth.

Even when the observer may reuse its pilot, on each level some
legal pilot would fail if reused. Give that pilot to the observer.
Any cheaper fresh action then has its own independent adversary.
This proves the worst-case floor for the given action dictionary.
For a fixed setting, a depth between two attained level thresholds
can be rounded down to the lower breakpoint without losing coverage.
[The menu search](menu257.py) checks those breakpoints and fits
cuts that keep entire pilot uncertainty boxes on one side.

| Joint choices available | Optimal settings and extra depths | Minimum bits | Batch instruction bits |
|---|---|---:|---:|
| One | 76 at (6,13) | 1,516,580 | 0 |
| Two | 74 at (4,6), 2 at (6,13) | 721,450 | 12 |
| Three | 44 at (4,5), 30 at (4,6), 2 at (6,13) | 653,910 | 81 |

Three actions attain the per-level minimum with unrestricted
dictionary size for these readers. The batch code is the rank of a
sequence with pre-agreed multiplicities in shared level order.
Unbatched requests cost zero, one or two bits per level respectively.
The fitted tree and multiplicities are side knowledge. The prices
exclude their acquisition or distribution. These lower bounds do
not cover other decoders, grids, more queries or different channels.

Remove each level's price label before relearning the cuts, keeping
the fitted action book fixed. The two-action tree learned the
range threshold $4/3$ with all labels. With one of the two hard
levels absent it instead used a different prime line. It failed on
both held cases. The 17-cut three-action tree guaranteed only 67/76
and assigned the optimum on 52/76. [Actual attacks](hold257.json)
show all nine losses. This is a sensitivity test on a familiar
population with a shared book. It is not independent validation
of the selected book.

The repair retains every single rational cut in the search that
fits the other 75 levels and buys the stronger action if **any**
surviving cut demands it. The more expensive action is safe on all
levels, as independently checked. The guard protects 76/76 for
732,195 precision bits. It spends one extra upgrade on 67. The
registered range rule remains cheaper. The next question is when
the geometry alone can justify trusting the cheaper action on a
new target before any grader is available.

### How the reference contraction works

[The last check](resolve257.py) treats the spectral shift $\delta$
as another unknown shared by the even equations. Write
$A x+\delta D x+r=0$, with first coefficient fixed at one.
A floating solve suggests rows $L$ on the augmented design.
The checker evaluates $B=LA$ and $J=LD$ with Arb. For each
selected coefficient or the shift itself, bound it by

$$
 -B_{j0}+\sum_{k>0}({\bf1}_{j\to k}-B_{jk})x_k+
 ({\bf1}_{j\to\delta}-J_j x)\delta\ \pm\ |L_j|\,|r|.
$$

The indicators refer to the target of the row. The tail stays
fixed and the second-order allowance shrinks with an upper bound on
$|\delta|^2$. Intersect all boxes simultaneously for six rounds.
The true solution, if present, remains inside by induction. A pilot
implementation that exponentiated an interval straddling zero
produced nonfinite radii. The retained solver explicitly takes its
absolute upper endpoint and checks finiteness. The [initial](grades257.json),
[second](regrade257.json) and [targeted](settle257.json) records
remain separate. All previously decisive statuses persisted.

## The larger boundary

[The fixed-channel result](STABILITY257.md) answers a separate
question about worst-case recovery. One channel suffices at finite
precision for every observable difference. Some means remain hidden
even at infinite precision. The instrument can name the missing
information and price it. Forcing the same three pilot targets to
pass is insufficient evidence for that general statement.

[Exploration](delegate257.json) and [adversarial review](referee257.json)
record eight plus four OpenCode Go DeepSeek Flash jobs, with
session identifiers, content digests and local dispositions.
The [Lean file](CompassSlice.lean) and
[paired FormalGen evidence](../precision_limits257/) cover local
lemmas and an exact two-step price calculation. See the separate
[proof boundary](STABILITY257.md#audit-boundary).

## Replay

Run in this folder with Lab-managed disk Scratch and the pinned
Lean 4.35 toolchain. The enclosure runs used `python-flint==0.9.0`.
The compact check reads the committed grades, checks their bindings,
replays the adversarial worlds and compares the paired receipts.

~~~bash
set -eo pipefail
bash ../compass_cpu.sh verify257.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits257 --strict --verify-lean
~~~

For a full numerical rebuild use the following sequential checks.
The three even inversions are the most expensive. Each accepts
`--group 0`, `--group 1` or `--group 2` for partial replay.

~~~bash
set -eo pipefail
bash ../compass_cpu.sh bank257.py --check
bash ../compass_cpu.sh collect257.py --render --check
bash ../compass_cpu.sh collect257.py --pilots |
  bash ../compass_cpu.sh observer257.py |
  bash ../compass_cpu.sh collect257.py --prices --check
bash ../compass_cpu.sh collect257.py --check
for task in cosine257 grade257 narrow257 regrade257 resolve257 settle257 menu257 hold257; do
  bash ../compass_cpu.sh "$task.py" --check
done
for task in frame257 limits257 residual257 instrument257 outer257 joint257 audit257 plot257; do
  bash ../compass_cpu.sh "$task.py" --check
done
~~~

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify257.py --check
hardware dependency: none
