# Eleven measured weights, 36 matches and four wave errors

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh primary222.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Eleven measured prime weights identified all 36 admitted states.
The registered instrument passed every requirement on 31.**
One fourth zero, three gas predictions and one rounding check
failed on different packets. On the same states we later found
that a missing coefficient can matter in three different ways.
It can help locate the state, keep a range for a different
coefficient honest, or improve the wave itself. The experiments
below separate those jobs.

In [Hartnoll and Yang's model](https://arxiv.org/abs/2502.02661)
one automorphic L-function gives a conformal primon gas
partition function on the positive real axis and a wave
amplitude up to a known factor on the critical line. We
use the state-dependent prime weights and predict zeros
of the wave and ratios of L-values, including complex
arguments. The reader gets eleven rounded Hecke eigenvalues
for primes 2 through 31. The comparison uses separate
numerical calculations for the same odd level-one Maass
states. The band is a range of spectral parameters. The
test gives no observation of a black hole or proof that
the spectrum is complete.

## A new band, two ways of searching

Two matrix projections agreed on [36 admissions](t222_survey.json)
with no flags. The original scalar scan made 34 proposals
and accepted 33. Every scalar admission was present, but the
scalar scan missed matrix positions 7, 8 and 34. Combining
four shifted sampling grids covered 34. Dense sampling
with the original refinement window also covered 34, still
missing 7 and 8. With a quarter-width window, the [separate
diagnostic](t222_phase.json) covered all 36. None of this
changed admission. Matrix positions, catalogue indices and
shuffled packet numbers are separate identifiers.

The [registered search](TRANSFER222.md) sees the eleven
integers in millionths and a global search interval from
8 to 224. It does not receive the lower band edge. Two
initial sweeps flagged 23 packets. Edge fits saved seven
and the queue saved thirteen more. The later continuations
did not change this baseline.

| Search stage | Correct matches | Fourth within .001 on both meshes | Full passes |
|---|---:|---:|---:|
| After edge fits | 20 | 19 | 19 |
| Queue and midpoint baseline | 33 | 32 | 29 |
| Registered profile rescue | 36 | 35 | 31 |

The [baseline](t222_results.json) used 67 sweeps, 504 fits
and 17,566 local evaluations through the queue. Its [cost
record](t222_strategy.json) separates 2,173,222,377 global,
1,285,304,220 local and 2,360,171,520 response products.
The [profile search](t222_profile.json) revisited only packets
10, 15 and 17. It allowed the first missing coefficient,
at 37, to vary at each trial location before selecting
candidates for a local fit. The control waited until the
local fit to free 37. Each had sixteen candidate slots per
trigger and the same local acceptance checks.

| Additional search | Sweep evaluations | Sweep products | Candidates tried | Local calls | Located within .01 on both grids |
|---|---:|---:|---:|---:|---:|
| Fixed | 7,473 | 273,399,705 | 48 | 1,695 | 0/3 |
| Profile | 10,279 | 752,114,430 | 11 | 464 | 3/3 |

The profile ranked the three successful candidates 4th,
4th and 3rd. Its largest location error was .002419 or
less. It cost more sweep arithmetic and saved local calls.
No earlier correct assignments were lost. The fixed control
only tested location. It produced no new wave predictions.

## What the wave reader found

Each triple of roots had to match a unique 72-term comparison
wave in both directions at .03. The worst accepted distance
was .000374 or less and the nearest excluded one exceeded
.0752. Only after assignment did the Compass submit its
fourth roots. Both [direct meshes](t222_direct.json) had to
agree with each fourth to .001 and with the seven complex
gas ratios to strictly below 10 parts per million (ppm).
The [primary score](t222_primary.json) also requires clean
input rounding, a valid fit and references, and errors
at most .03 for every hidden weight through 157.

| Check | Passed out of 36 | Worst error or failure |
|---|---:|---|
| Correct reciprocal assignments | 36 | Below .000374 |
| Resolved root count | 36 | 475 roots in the finite reconstructions |
| Correct fourth | 35 | Packet 1, .00117704 and .00117709 |
| Seven dense ratios on both meshes | 33 | Packets 4, 17 and 24 |
| Fourth and dense ratios together | 32 | Four different packets |
| Rounding and fit | 35 | Packet 21 at prime 2 |
| All 26 hidden weights through 157 | 36 | .014773 or less |
| Corrected guide below .25 ppm | 36 | .098385 ppm |
| Full score including the guide | **31** | Five different packets |
| Separate extension to 163 | 5 | 31 missed that weight |

The largest ratio errors on the two meshes, in ppm, were
10.199 and 10.160 on packet 4, 10.881 and 10.829 on 17,
and 9.972 and 10.029 on 24. A single mesh would have
changed the last verdict. The separately corrected guide
uses a different reconstruction and can pass even when
the dense one fails. The search gain and the predicted
difficulty at 163 held up. The predictions of universal
fourth accuracy and dense accuracy on every clean fit failed.

### The disputed digit

Packet 21 is catalogue index 27. The first grid transmitted
.899496 for the prime 2. The second grid and the Compass
fit both rounded to .899495. This was the only disputed
input. Two [additional coefficient solves](t222_digits.json)
at 160 and 192 bits agreed within $6.1\times10^{-17}$ near
.899495454849, on the Compass side of the rounding boundary.
Clipping the offending coordinate to the transmitted cell
also passed the separate [repair check](t222_clip.json). The
frozen rule requires the original fit to respect the original
transmission. Packet 21 still fails.

## What fixed the four wave misses?

We [predicted](REBUILD222.md) that a better fitted location
and refitting the first eleven weights would suffice. They
left the same four failures. Keeping the same 47-term sum
and including the four **estimated** weights at 37, 41,
43 and 47 fixed all four. The [six reconstructions](t222_rebuild.json)
all kept every match and resolved every count.

| Location | Coefficients | Worst fourth error | Worst ratio error, ppm | Joint wave passes | Full passes |
|---|---|---:|---:|---:|---:|
| Earlier | Transmitted eleven | .00117709 | 10.88065 | 32 | 31 |
| Earlier | Fitted eleven | .00117484 | 10.84161 | 32 | 31 |
| Earlier | Fitted fifteen | .00000299 | .08685 | 36 | 35 |
| Updated | Transmitted eleven | .00117709 | 10.88065 | 32 | 31 |
| Updated | Fitted eleven | .00117484 | 10.84161 | 32 | 31 |
| Updated | Fitted fifteen | .00000299 | .08686 | 36 | 35 |

### One estimate made the difference in the final sum

We then [specified](SUBSETS222.md) all sixteen subsets of the
estimates at 37, 41, 43 and 47, holding the updated location
and fitted first eleven fixed. Each omitted term contributes
zero. None of those primes has a second multiple in a sum
through 47. Every subset preserved all assignments and all
root counts. The [full record](t222_subsets.json) groups
cleanly by a single choice.

| Included in addition to the fitted eleven | Subsets | Fourth passes | Dense passes | Both | Full |
|---|---:|---:|---:|---:|---:|
| Any subset omitting 37 | 8 | 35 | 33 | 32 | 31 |
| Any subset including 37 | 8 | 36 | 36 | 36 | 35 |

With 37 alone added, the worst fourth error fell from
.0011748443 to .0000029813, a factor of 394. The peak gas
error fell from 10.84161 to .08687 ppm, a factor of 125.
Adding 41 then lowered the latter slightly to .08686 ppm
and increased the fourth error to .0000029913. It changed
no verdict. Every subset omitting 37 missed the **same**
four packets. This supports the prediction made after the
six-way test.

This comparison changes only the last sum. All sixteen
cases use a joint upstream fit, which can use other
coefficients. Eleven measurements remain the input budget.
The result identifies the smallest addition among these
sixteen reconstructions. The original score remains 31/36.
A prospective test on [224–226](TRANSFER224.md) will use
the selected sum before any comparison.

## Three roles for three primes

The [separate local study](LOCAL222.md) gave each reader
a candidate location and five common equations. Its tasks
differ from the final sum.

* **37** helped find the state and fixed the last four
  wave misses when included in the final sum.
* **41** let the local equations distinguish the supplied
  center from both rivals .0001 away on 36 states. With
  37 alone the center won only once.
* **43** kept the reference pairs at 37 and 41 feasible.
  The [best possible two-variable cutoff](CUTOFF_LAW222.md)
  could succeed on 32 cases. With 43 allowed to vary at the
  original cutoff, all 36 actual triples passed, all rivals
  failed and the range at 41 stayed under .06. Meanwhile
  [both endpoints](t222_liberty.json) of the entire allowed
  range at 43 fit every state when 37 and 41 could move.

The [cutoff figure](BAND222.png) shows why changing the
tolerance in the smaller model could never fix four cases.
A prediction about the wave, a bound on a particular weight
and a guarantee that the model contains the state are
separate claims. A successful prediction can coexist with
a range that excludes the state.

## Choosing observations

At the same cost of 48 distinct wave readings each, the
[shared Compass](DISCLOSURE222.md) settled 64 of 69 eligible
questions while a high-frequency control settled 59.
The control finished 18 whole eligible packets and the
Compass 17. On one packet five questions each took a single
reading in hindsight, yet together required three different
readings. This was a controlled stress test. The one
original open question had an invalid uncertainty premise
and earned zero credit. Neither study changes the wave score.

The [replay guide](REPLAY222.md) records the forecast order,
direct integration, exact comparisons, FormalGen checks and
limits. The [next registration](TRANSFER224.md) keeps the
blind test, local model and acquisition costs separate.

carrier: catalytic_tape
geometry: separate what locates the state, what keeps it feasible and what the wave sum uses
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh primary222.py grade --check
hardware dependency: none
