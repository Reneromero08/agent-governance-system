# Study 255. When should the Compass change the measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**At prime 53 the blind forecast failed on two of 76 levels.** Both
failures survived perfect precision. After grading we found two
repairs. Stronger damping on the two hard levels gives 76 guarantees
at 128,940 added precision bits. A second window suggested by Neon
lets 68 levels reuse the noisy pilot. This cuts the bill to **24,560
added bits** and the number of readings from 233,320 to 128,940.
Both costs meet lower bounds for their respective sets of readers.

![Three actions and their costs under both contracts](MENU255.png)

The [last section on the new window](#when-the-first-packet-is-enough)
explains why the Compass can distinguish the three actions with
just the first packet. All three decisions were learned on 53.
Transfer to the next unseen target is open.

The [finite-model analysis](PEAKS255.md) solves a separate problem.
It grants three exact lower-frequency measurements. In that model
five angular channels suffice for all 73 matched directions at each
target's own minimum bit depth. Here we measure all four quantities
from the noisy wave itself. That difference matters at 53.

## What one forecast costs

Use the 76 frozen numerical Picard levels and the same radius-68
odd sum. No new spectral band. A target is the pair of weights at
7+2i and its conjugate, ordered relative to the larger member of
the norm-five pair. Both estimates must be within .03 of both ends
of their independent intervals. Angular order is 64. One packet
contains 1,535 log magnitudes. An arbitrary common offset disappears
after bounded pre-centering perturbations. Each error is at most
9.5 ppm at depth zero and halves per additional bit. The cap is
absolute in log units. Simulation rounds down to a whole error tick.
Bounds and adversarial challenges allow the entire continuous cube
around the stored clean tape.

Each observer starts with a pilot. Depth zero reuses it. A positive
depth $b$ costs one fresh packet and $1535b$ extra precision bits.
A refusal pays for the pilot and cannot pass. The primary rule charges
the least depth with a coupled perturbation radius at most .026 around
the pilot. The .004 model reserve came from [41](STUDY254.md).
This was a prediction. No series estimate justified that reserve.

## What happened blind

The [protocol](PLAN255.md) chose the sampling interval using no
observed weights at 53. Across seven spacings and four tapers it
scored interference inside and outside the fitted set and the
worst-case noise response. The [initial survey](spacing255.json)
counted the peak grid's fixed point as an outside image. The
[correction](selector255.py) changed its taper from 8 to 16 and left
the winner unchanged. At 53 the old unrestricted diagnostic also
overflowed an int64 display. Its replay uses Python integers.

| Independent arm | End time | Realized | All errors | Extra bits on random pilot |
|---|---:|---:|---:|---:|
| Study 254 filter at step .5 | 767.00 | 62 | 41 | 127,405 |
| Peak spacing $2π/\log 53$ | 2,427.63 | 62 | 57 | 116,660 |
| Selected spacing $π/\log 53$ | 1,213.82 | 74 | 74 | 124,335 |

Each number of successes is out of 76, using 233,320 readings per
arm. The larger spans are a real instrument change. The controls
share no observations with the chosen reader. [All 1,140 prices](prices255.json)
preceded the [ordered predictions](sealed255.json). Each pricing
decision used one anonymous noisy tape and the instrument code.
The observer has a file-access audit guard. It is an experimental
separation of inputs, without a claim of process security.
The acquisition process knows the seed and supplies readings only.
Adding and subtracting a constant gain preserved every borrowed
tape's SHA-256 digest and both outputs.

[Independent grading](grade255.py) used 192-bit Arb, two even-sector
product equations, the sum identity and anchor checks against the
previous run. The proposed .480 minimum inversion height failed the
geometric range test in both groups before the first coefficient.
The .505 floor previously used at 41 passed. The first grader also
needed an integral representation of the zero-depth witness to hash
it. Neither fix changed the prices or predictions. The two sectors
share the numerical seeds and mathematical assumptions.

The first 43 all passed and 31 of the next 33 passed. Each of four
signed stress pilots reproduced 74 successes without a refusal.
The zero-noise errors on 48 and 57 were at least .08245 and .11678.
No additional bits can remove either error from this fixed reader.
A third level, 2, exceeded the reserve but stayed inside .03. Level
68 was the tightest of the 74 depth-one certificates at .029388
rounded up. The .030 raw and .018 transported controls both retained
the two failures, even though their random-pilot bills differed by
66,005 bits. None of these observations proves that a frequency
outside the fitted support has any particular amplitude.

![The two exceptions and the price of guaranteed recovery](SWITCH255.png)

## Two attempts to resolve the failures

**Separate peak-grid control.** The [additional test](FOLD_PLAN255.md)
was fixed after the reference runs reported widths and before scoring.
On this grid a line $r$ has the same cosine samples as $53^2/r$.
Write $c=\cos(64\arg(2+i))$, $S=a+b$, $Q=a^2+b^2$, $H=L_{53/5}$
and $G=L_{53}$. The first reflected log coefficients satisfy

$$L_{2809/25}=-H^2/2,\quad L_{265}=H(ab+4c^2-1),\quad
L_{2809/5}=H(G+2cSH).$$

[Multiplicative support and 500 synthetic tuples](fold255.json)
check the identities. In each case expand the finite odd local
coefficients and combine the listed partitions with log multiplicity
$(-1)^{k+1}(k-1)!/\prod_j m_j!$. These first images are only part
of the waveform. [Six simultaneous corrections](judgefold255.json)
improved the random realized score from 62 to 69, with six misses
and one abstention. Among the 76 paid final cubes, 60 passed, 12
had counterexamples and four remained open. One update scored 68.
The worst defined clean error was still above 10. The three
identities alone do not repair this instrument.

**Selected grid.** After grading we formed the formal exponential
of the measured log series through ratio 64 and summed the estimated
absolute damped amplitudes on nonconstant atom lines. In the
[diagnostic](tail255.json), levels 48 and 57 ranked first and second
at 1.326 and .948. Their norm-five gaps are about .270 and .252.
Small errors in the second moment move the recovered gap sharply
there. Changing tapers failed to rescue both. Truncating an estimated
wave at 54 gave a clean worst error near .0273, but moving to 58
pushed it above .067. This sensitive retrospective fit was excluded.
The estimated masses helped choose a repair and do not enter the
deployed rule.

## Dampen first, then buy precision

[Raising the real part](COOL_PLAN255.md) from 4 to 5 attenuates
a term at ratio $r$ by $1/\sqrt r$. This suppresses high ratios
and weakens the desired signal as well. We kept the same pilot and
precommitted a new fresh measurement when its price exceeded one.
The extra three bits cover the largest individual scaling factor
$\sqrt{53}<8$. The perturbation on the joint estimates still needs
its own check. We evaluated the following [four prices](gradecool255.json)
without altering which levels were redirected.

| Added bits on redirected packets | Random realized | All pilots and final errors | Random extra bits |
|---|---:|---:|---:|
| 0 | 76 | 73 | 124,335 |
| 1 | 76 | 73 | 128,940 |
| 2 | 76 | 76 | 133,545 |
| 3, proposed | 76 | 76 | 138,150 |

On the random pilot 48, 57 and 68 were redirected. At real part
five their exact minimum depths were 5, 5 and 4. Level 68 can
already pass at depth one with the original setting.

## What the Compass learned

For each possible pilot quote, intersect the safe actions over all
levels compatible with the quote bounds, then choose the cheapest
one. [The learned table](optimum255.py) uses no level ID. Quotes
1 and 2 choose real part four and depth one. Quotes 3 and 4 choose
real part five and depth five. All other quotes abstain. The
compatibility sets can overlap. Level 68 can produce 1 or 2, and
48 can produce 3 or 4. Neither can cross the action boundary.
All 380 replays passed. Reversing the two weights still passed on
two random trials. A cyclic shift passed on none. The tolerance
does not always identify an orientation uniquely.

**Exact cost for these two fixed readers.** Consider an observer
that takes the stated pilot on each level and can reuse it or buy
one uniform-depth fresh packet at either setting. It must report
the corresponding reader's two outputs. It cannot mix estimates
from two tapes. It must succeed for every permitted disturbance.

* On either grid, take the sign vector of the sum row, project off
  the three supporting rows using rational arithmetic and divide by
  its maximum absolute entry. Either sign leaves the supporting
  values unchanged. At depth zero it moves each weight by more
  than .03233 at real part four or .23537 at five, even after
  display rounding. One sign must defeat .03. A hostile pilot
  forces a fresh reading on each of the 74 ordinary levels. No
  depth-zero fresh choice can guarantee a pass.
* On 48 and 57 choose a clean pilot. It fails, and the same clean
  tape defeats every fresh depth at real part four. At five,
  signed attacks at depth four force errors above .05418 and
  .04773. They remain legal at every coarser depth. At depth five,
  the joint upper bounds are below .02772 and .02575.
* These adversaries may act together because the noise constraints
  are independent boxes across levels. The [matching policy](optimum255.json)
  spends $(74+2\cdot5)\cdot1535=128940$ extra bits and $2\cdot76\cdot
  1535=233320$ readings. It has no refusals. The cheaper +1 repair
  in the table spent this same total on the random pilot and still
  lacked three guarantees. Allocation matters even at fixed cost.

The original depth menu needs 304 bits if communicated at fixed
width across 76 levels. The two known actions require only 76 bits
on this archive with a shared table. A separate refusal code would
need two bits per decision at fixed width. Computation, storage,
baseline precision, schedule description and grade computation
are separate resources. The minimum above is conditional on a
specific measurement contract. The pricing and decoder were fit
after grading 53. A new blind test remains necessary.

## When the first packet is enough

After the primary grade and the two-reader repair, Neon proposed
adding the Kaiser parameter 6 to the window search in board card
NEON-20261215035634. We kept the committed selector untouched.
The [retrospective test](window255.py) uses our local decoder and
rounding. It adds three candidates to the original half-step
search and separately refits all four projections on the 154 ratios
with the proposed window and relative cutoff $10^{-10}$.

| Grid and filter at real part 4 | Clean passes | Random passes | Pass on all six spot tests |
|---|---:|---:|---:|
| Half step, previous | 62 | 62 | 0 |
| Half step, best added guarded sum row | 63 | 63 | 0 |
| Half step, all four rows at 6 | 0 | 0 | 0 |
| Selected spacing, 12 | 74 | 74 | 0 |
| Selected spacing, 6 | 74 | 74 | 72 |

All these tests use the base depth. The six inputs are clean,
random and four signed perturbations along the second moment
and target sum. Each filter supplies its own sign directions.
The best added guard scores .686 against .593 for the old choice,
so the old selector would keep its original row. At the half step,
the full sum filter at 6 has absolute coefficient sum above 944
million. At the selected spacing it falls to 2,923, below even
the original 3,494. Changing the window without checking the
sampling times would have failed badly.

[Full-cube tests](six255.json) break four of the 72 apparent
successes, levels 23, 26, 66 and 71. The attacks follow the
joint derivative of a final weight. Testing the intermediate
coordinates separately had missed them. The clean failures remain
48 and 57. Levels 2 and 68 had already lacked a spot-test pass.

### A decision from the noisy pilot alone

Evaluate the original coupled radius on the new window at real
part four. Quote the least depth where it is at most .030, with
no empirical reserve. The [pilot envelopes](six255.py) enclose
the quote at every point of each level's disturbance cube.
For all 76 their lower and upper quotes agree. The quote tells the
[policy](menu255.py) what to do without using a level ID.

| Quote | Action with window 6 | Levels | Worst error bound per weight |
|---:|---|---:|---:|
| 0 | Keep the pilot | 68 | .029961 |
| 1 | Fresh packet at real part 4, depth 1 | 6 | .027344 |
| 2 or 3 | Fresh packet at real part 5, depth 5 | 2 | .026398 |
| Other | Refuse | 0 | — |

The table uses the radius as a signal of difficulty. A quote
of 2 or 3 would be insufficient if treated literally. On those
two levels the original measurement fails even with no noise.
Each group has a separate upper bound against the independent
reference intervals. The [380 replays](menu255.json) verify the
choice, both outputs, common gain cancellation and exact packet
restoration. Their largest realized error was below .029293.

### Why eight new packets are unavoidable here

Allow the observer to choose **either** window, 6 or 12, after
seeing the acquired packet. It must return a single decoder's
pair from that packet. The only acquisition choices are the same
pilot and at most one fresh packet at real part 4 or 5 on the
selected spacing, with uniform depth and independent errors.
No interpolated output, archive lookup or joint fit is allowed.

* On each of levels 2, 23, 26, 66, 68 and 71 there is one legal
  depth-zero perturbation at real part four that defeats both
  windows simultaneously. It can be repeated on a fresh packet.
  At 71 both errors exceed .0301607 in the worse coordinate.
* A fresh depth-zero packet at real part five cannot guarantee
  success on any of those six levels either. Project one sum
  sign vector off the six supporting rows from the two readers.
  Scale by its largest entry. Steps $-1,0,+1$ along this mask
  are legal and keep all supporting quantities fixed. For each
  reader the first output moves by more than .193 or .230 per
  step respectively, allowing for rounding. At most one step
  per reader can be within .03 of its reference. An undefined
  reader passes no steps. Among the three there is therefore a
  common failure. This argument needs no extra clean waves.
* On 48 and 57 a noiseless pilot defeats both readers, as does a
  clean fresh packet at real part four at any depth. At real part
  five, common attacks on both windows at depth four force errors
  above .05027 and .04629 respectively. They remain admissible
  at coarser precisions.

All eight attacks can occur together. The resulting lower bounds
are $1535(76+6+2)=128940$ readings and $1535(6+2\cdot5)=24560$
extra bits. The policy attains both with no refusal. Even choosing
a window after seeing the data cannot improve either worst-case
bill under this contract. The [replay](receipt255.py) independently
checks the rational mask. [Three more Lean theorems](WindowMenu.lean)
cover uniqueness at a step spacing above .06, the shared failure
and the bill conditional on the lower bounds. This addendum has
its own [receipt](receipt255.json), separate from the earlier
[FormalGen chain](../precision_limits255/).

### What it costs to communicate the plan

With one fixed-width message per level, three actions take two
bits each, 152 total. A refusal fits the fourth code. If all
pilots can be read first and both sides know the histogram,
a [block encoder](signal255.py) sends the entire action plan for
arbitrarily permuted levels. With the positions agreed in advance
and a recipient with no other information about the arrangement,
there are $\binom{76}{2}\binom{74}{6}=527964740100$ possible plans.
A fixed 39-bit message is necessary and sufficient. The old
two-action plan needs 12 bits for $\binom{76}{2}=2850$ arrangements.
Lexicographic ranking partitions plans by their next action.
The decoder follows the corresponding blocks in reverse, using
the remaining multinomial counts. [Round trips](signal255.json)
include the observed sequences, endpoints and 512 additional ranks
per case. This comparison excludes transmitting a new histogram,
the protocol itself, and the cost of buffering the complete batch.

## Provenance and replay

| Stage | Local Git revision |
|---|---|
| Original survey and correction source | `9f0e952f9` |
| Protocol, choice, observer | `29fc77c89` |
| Two rendered grids | `6e6f0a674` |
| Anonymous price book | `48f477f6e` |
| Ordered forecasts | `70af08871` |
| Separate peak correction | `9dfc21bd8` |
| Both even references | `746d7b518` |
| Original grade and sparse rules | `a5207bba7` |
| New measurement tickets and outputs | `7762d08f2`, `500ab8fe7` |
| Rerouting grades and least-cost action table | `582a1bd47`, `2ddf49460` |
| Original FormalGen and Lean checks | `8bb93411f` |
| Window addendum and full-cube tests | `b6e3bc967`, `07fe7b702` |
| Three-action rule, shared attacks and proof | `d8666a8cc`, `1f9167e9a` |

Another concurrent Lab commit included the staged price book before
its own commit could finish. We verified the entire blob against
the original SHA-256
`bbf9bf93881fb6854ec944477cb01b0f3cf9164cafe20c4a38252a42c07d3ef6`
before drawing any fresh readings. The forecast seal was
`b3070f9597795e51238ed5e376e7a8acd483ff10c44896be0c9ac616342788ef`.

[Six independent Flash reviews](delegate255.json) used OpenCode Go.
We retained the exact alias and finite convex-support arguments.
We corrected an additive recurrence for multiplicative frequencies,
a stochastic noise metric, an unsafe square interval, a target
identification mismatch and a confusion between finite weighted
summation and sampling from a distribution.

From this directory use disk-backed managed Scratch as TMPDIR,
NumPy, SciPy, matplotlib, python-flint 0.9.0 and Lean 4.35.0.
Keep the low-priority launcher. The even inversion is the slow step.

~~~sh
set -eo pipefail
for s in spacing selector render
do
    bash ../compass_cpu.sh "${s}255.py" --check
done
bash ../compass_cpu.sh collect255.py --pilots | bash ../compass_cpu.sh observer255.py | bash ../compass_cpu.sh collect255.py --prices --check
for s in collect cosine grade frontier cover peaks fold judgefold tail route cool gradecool optimum verify window six menu receipt signal plot
do
    bash ../compass_cpu.sh "${s}255.py" --check
done
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits255 --strict --verify-lean
~~~

Next use 61 to test a forecast made before inspecting any new
answer. Its longer peak support makes the sampling span a separate
constraint. Keep the 76 frozen levels and the same .03 test.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify255.py --check
hardware dependency: none
