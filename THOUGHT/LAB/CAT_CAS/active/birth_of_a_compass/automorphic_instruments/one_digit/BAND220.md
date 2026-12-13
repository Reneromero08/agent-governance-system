# Which part of the wave did eleven prime weights recover on 220–222?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score220.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The [registered search](TRANSFER220.md) earned full credit
on 28 of 34 admissions.** It matched 30 correctly. Both direct
meshes confirmed every matched fourth zero. Two of those 30
violated the input rounding rule. The other four states comprise
two abstentions and two failed fits. The predicted sweep failed.

A [separately registered search](PROFILE220.md) found the missing
four by fitting the effect of prime 37 during the global search.
Its combined forecasts passed all 34 matches, zero counts, fourth
zeros and dense gas tests. With the same rounding penalties the
score is **32 of 34**. The change cost more global arithmetic.

Two other tests speak directly to what the observer can know.

* [Withholding wave readings](DISCLOSURE220.md) gave no open
  questions in the original protocol. With deliberately wider
  uncertainty the reader resolved 48 of 59 eligible questions
  against 29 for the equal-request control.
* [Fitting bounded prime weights](BOUNDED220.md) distinguished
  every one of 203 earlier locations from two neighbors while
  leaving prime 41 completely free in 39 cases. The
  [figure](BAND220.png), [strict witnesses](t220_free.json)
  and [one-column control](t220_ablation.json) separate
  location from coefficient accuracy.

### What the reader received

The panel consists of numerical odd level-one Maass states.
Within the conformal primon gas model the state-specific weights
enter local Euler factors. The global comparison involves the
associated wave, via the completed L-function. The observer has
the model and eleven rounded weights through 31 in shuffled
[packets](t220_eleven.json). It searches 8–222 without the
lower bound of the new band, other packets' fits or a list of
answers. The test uses modular reflection to reconstruct the
wave. A short Euler product supplies a separate ratio comparison.
None of this measures an astrophysical singularity.

[Two matrix projections](t220_survey.json) made 78 and 76
proposals. Each accepted 34 states. All paired, without flags.
The 809-point scalar search accepted 33 of 33 minima. All 33
were in the paired set. The registered coverage criterion passed.
Set equality failed. The two projections had no unpaired state
requiring a transfer check. These finite searches do not prove
spectral completeness.

### Searching and identifying a state

The endpoints of the queue left no path eligible for the
registered midpoint or vertex extension. Neither additional
method was exercised. The table uses the cumulative
[search bills](t220_strategy.json). The three zeros for a
reciprocal assignment have tolerance .03 in maximum distance.
After committing those matches we generated and committed fourth
predictions. The fourth must be within .001 against both
[direct integration meshes](t220_direct.json), with a resolved
count. The dense gas test requires all seven ratios to pass
strictly below 10 ppm on both meshes.

| Measurement | Initial plus edges | Queue | Midpoint, primary | Vertex |
|---|---:|---:|---:|---:|
| Local fits | 271 | 508 | 508 | 508 |
| Local evaluations | 9,437 | 18,063 | 18,063 | 18,063 |
| Emissions | 23 | 32 | 32 | 32 |
| Correct assignments | 23 | 30 | 30 | 30 |
| Resolved counts on emissions | 23 | 32 | 32 | 32 |
| Correct assignments with both fourth tests and dense gas | 23 | 30 | 30 | 30 |
| Also valid fit and all hidden weights through 157 within .03 | 22 | 28 | 28 | 28 |

Of 1,088 primary distances, 30 were inside the threshold and
all 30 reciprocal. The largest matched distance was .000073460
and the nearest excluded was .037083276. Maximum fourth error
on those 30 was .00016711. The dense gas error reached 5.095 ppm.
All 728 hidden estimates through 157 on the 28 eligible packets
met .03. The maximum error was .017243 rounded up. At 163, 24
of the 28 missed. See the [comparison](t220_results.json) and
[full-denominator policy ledger](t220_judgment.json).

The original policy raised an exception while forecasting.
[Two flagged fits](FAILURES220.md), packets 24 and 25, had
local defects around .414 and .205 and broke the correction
envelope. Their diagnostic values are retained without
certification. Packets 21 and 31 had no emission at all.
The [reply reader](reply220.py) also needed the band prefix
on four input paths. The [replay](REPLAY220.md) records both
incidents. Neither changed a threshold or a committed forecast.

### Letting 37 vary during the search

The original search allowed a fitted contribution at 37 during
local refinement. The new method projects that direction out
of the reflection error at **each trial location**, before
selecting minima. The [control](t220_profile.json) held it out
until the local step. Both used the same fixed bandwidth, .02
spacing, 8–222 domain and acceptance test. I selected the
four packets after seeing the original failures and before
generating comparison waves. These are conditional rescues.

| Packet | Accepted rank | Maximum error in initial recovered location |
|---:|---:|---:|
| 21 | 4 | .0013261 |
| 24 | 2 | .0000477 |
| 25 | 3 | .0000251 |
| 31 | 2 | .0000024 |

The control accepted none in 64 attempts with 2,315 local
evaluations. The new method took 11 attempts with 433 local
evaluations. Its global sweep used 13,355 evaluations and
969,492,870 recorded products against 9,565 and 347,180,805
for the control. These costs measure different parts of the algorithm.

The [supplementary results](t220_rescue.json) lost no earlier
correct match. The largest matched distance was .000213668.
The worst fourth error was .00024764 rounded up. The corrected
gas ratio reached .03265 ppm. All 34 fitted tails passed through
157 before input checks, 32 after. At 163 there were 29 raw
misses. This finding concerns the reconstructed wave and
coefficients. Separate product policies keep their original
forecasts.

### Two small rounding disagreements

The [rounding study](CELL220.md) kept all four original cell
faults. Moving each offending input just inside its transmitted
cell restored the two small cases and left the hidden estimates
unchanged. A constrained three-step refit reduced maximum error
through 157 on packet 20 from .00023639 to .00021201. It raised
that error on packet 2 from .0043714 to .36005, even as its gas
error fell slightly. Both interventions retained location faults
on 24 and 25. Each prediction of universal improvement failed.

The two small faults coincide exactly with **both catalogue
rounding disagreements** in the 34 packets. Packet 2 uses prime
11, and packet 20 uses prime 17. Here are the offsets of the
observations in millionths from the transmitted integer. The
permitted cell is $[-0.5,0.5)$.

| Packet | Grid used to send | Second grid | First extra solve | Second extra solve | Original fit |
|---|---:|---:|---:|---:|---:|
| 2 | −.478422 | −.508262 | −.508202 | −.508202 | −.508202 |
| 20 | −.498070 | −.501687 | −.500899 | −.500899 | −.500899 |

I ran the [higher precision checks](t220_digits.json) after
seeing the discrepancy. The [two modular solves](digits220.py)
requested 160 and 192 bits with 50 and 54 terms, using the
second grid as a starting guess. They agreed within
$7.1\times10^{-19}$ in the original coefficient units. Both
solves, the second grid and the original fit round to 56,847
and −883,167 respectively. The first grid sent 56,848 and
−883,166. This evidence favors a last-digit error in the
transmitted values. Agreement between numerical methods
does not prove exact rounding. Both original failures stand.

The secondary identity check reports these two cell misses.
On all 32 emissions the exact first-grid match agreed with
the unique nearest second-grid vector in maximum absolute
distance. On the two disputed packets the winning second
vectors were within .51 millionths and the next candidates
were more than 1.38 units away. This is a separate check
of state identity. It never changes a cell or awards credit.

### Correction and short product controls

For the 28 eligible packets the corrected reconstruction passed
.25 ppm in all 28. So did the conditional budget at its chosen
cutoffs from 47 to 107. Its largest measured corrected error
was .04180 ppm and the largest charged amount was .24939 ppm.
The fivefold comparison had closure at most $3.58\times10^{-12}$
over all 32 emissions. This numerical check alone cannot certify
invalid fits. At 10 ppm, the short correction and step-five
control each passed all 28. Raw, reversed, unit, step-six and
step-seven controls each passed none. The sparse adaptive
calculation used 6,193 heights and 291,071 entries across 32
emissions. The step-five, step-six and step-seven controls used
6,560, 5,472 and 4,704 heights.

Only 10 eligible states admitted any successful **unchanged**
short Euler product among the ten endpoints from 109 to 163.
Nine admitted one also satisfying the independent .03 test on
every hidden weight used. All scores below are counts out of
34. A failed premise or missing state receives zero credit.

| Choice | Gas | Gas and used weights | Gas and all weights through 163 | Changes from baseline increasing gas error |
|---|---:|---:|---:|---:|
| Baseline | 10 | 8 | 2 | 0 |
| Uniform | 10 | 9 | 2 | 5 |
| Site-specific | 10 | 9 | 2 | 5 |
| Selective | 10 | 9 | 2 | 2 |

The selective rule retained the site-specific gain on packet
18 while avoiding three increases. A separate one-weight
intervention passed the gas test on three additional packets
by moving a hidden weight outside tolerance. See the
[intervention and disclosure results](DISCLOSURE220.md).

### Where the missing scalar state went

Matrix index 10, using zero-based positions, was near
220.663693854. Its nearest neighbor was about .003406 away.
The original scalar scan had no minimum within its refinement
window for that state. The [phase check](t220_phase.json) reused a
3,236-point mesh. The two work columns below are recorded
refinement counts on the two grids. Each grid also made
99 exact checks in each coarse arm and 102 in each dense arm.

| Scalar arm | Samples | First | Second | Hits | Added | Lost |
|---|---:|---:|---:|---:|---|---|
| Original | 809 | 837 | 950 | 33 | — | — |
| Quarter shift | 809 | 816 | 951 | 33 | — | — |
| Half shift | 809 | 818 | 959 | 33 | 10 | 9 |
| Three-quarter shift | 809 | 819 | 952 | 33 | 10 | 11 |
| Dense | 3,236 | 838 | 977 | 34 | 10 | — |
| Dense, narrow windows | 3,236 | 804 | 891 | 34 | 10 | — |

The four coarse arms all had the same count, yet the union
contained all 34. Both dense arms also covered all 34. No
diagnostic supplied a location to the primary observer.
See [reproduction and proof scope](REPLAY220.md) and the
[next registration](TRANSFER222.md).

carrier: catalytic_tape
geometry: blind zero assignment, independent fourths and the effect of shared bounded prime weights
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh score220.py grade --check
hardware dependency: none
