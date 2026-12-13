# Should the Compass ask for a digit or search again?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

A reader can estimate how much a new reading will change its
answer while working from the wrong spectral parameter. We test
two ways out. One gives it a digit of information on a prime of
its choice. The other gives it more computation on the same
twelve inputs.

In [Hartnoll and Yang's model](https://arxiv.org/abs/2502.02661),
one mathematical state supplies both a conformal primon gas
with state-dependent weights and a dilatation-basis wavefunction.
We use the odd level-one Maass sector. These are numerical
experiments within that model. They make no empirical claim
about a physical singularity.

The [third test on 192–194](BAND192.md) reached 26/26 with
one wide search per packet and 25/26 with selective restarts.
A later [matrix search](MATRIX.md) recovered two close pairs
that the initial scan could not resolve. A [moving integration
window](MOVING.md) reduced the number of products on this
known panel. The [matching bound](STABILITY.md) and [prime
budget](PRIME_BUDGET.md) quantify how the result changes
when the observer has a different task.

On [194–196](BAND194.md) the moving search matched all 30
states, passed every fourth check and saved 41.47% of the
products. Three original forecasts missed .003 at 47. A
later shared fit passed all 30. The [one-bit criterion](BIT194.md)
raised conditional guarantees from 17 to 24 cases. For the
[complex gas](COMPLEX194.md), two signs on different prime
weights beat any 21-message code on a single prime under
independent Hecke bounds.

The [196–198 transfer](BAND196.md) matched 31/31 and the
shared fit passed every .003 test. Only 17 answers were
guaranteed at .003 before a question. A [mixed bit](MESSAGES196.md)
covered all 14 remaining cases. In the gas follow-up the
[folded integral](FOLD196.md) predicted seven ratios per
state, with very little sensitivity to dropping 41, 43 and
47 once the parameter was fixed.

On [198–200](BAND198.md) the observer searched from eleven
weights alone. All 33 candidates passed both the independent
fourth and seven gas ratios. The plain fit still missed the
parameter target on 21. [Eliminating the unknown 37 direction](SEPARATION198.md)
fixed all 21. A [local spacing comparison](SITES198.md) tested
whether the two hidden quantities favor different observations.

On [200–202](BAND200.md) the same eleven inputs gave 30/31
on identification, the fourth zero and seven gas ratios. A
separate retry reached 31/31 while missing a parameter target.
A single difference estimated 41 within .05 on 30 states after
retry. Trying to estimate 41 and 43 together passed only once.
[Lean and FormalGen](BLEND200.md) replay the amplification of a
small change on all 31 inputs. See the [earlier proof audit](t200_locks.json)
for the historical source and statement checks.

On [202–204](BAND202.md), the corrected search matched all 31
states and passed the fourth and gas tests. A measurement
designed to cancel the fitted directions reduced squared error
at 47 by 65.44%. For [the next weight at 53](HEIGHT202.md),
one extra pair at a shifted height passed 31/31. Seventeen
interleaved pairs passed 7/31. [Replay](REPLAY202.md) includes
the live FormalGen and Lean checks.

On [204–206](BAND204.md), 30 of 32 states passed the primary
wave, gas and withheld-weight checks. A separate runner-up
search recovered both abstentions. Fixed heights beat the
adaptive rule in all 14 disagreements. [Differencing estimates
at 61](SENSITIVITY204.md) predicted 67 within .10 on 27/30
primary outputs in a secondary check. [Reproduction](REPLAY204.md)
includes the updated FormalGen integrity checks.

On [206–208](BAND206.md), all 33 states passed the wave and
gas checks. The [shared error test](SHARED206.md) correctly
predicted seven passes and three misses at 67, leaving 23 open.
[Additional reflection pairs](EXTENSION73.md) recovered the
weights through 79 within .001 on this panel. Three discrepancies
in the claimed uncertainty at 67 led to a separate precision
check. [Replay instructions](REPLAY206.md) cover the numerical
results and the updated FormalGen verifier.

On [208–210](BAND208.md), eleven rounded prime weights and
reflection identified 33/33 states and passed every fourth
zero and gas test. Adding the registered weight checks through
97 left 32/33. [One extra reading](TAIL208.md) later raised
the .03 score at 103 from 16 to 33. [Two gas ratios](PROBES208.md)
excluded all four tested partial products even with variable
weights. The pair was selected on this panel. [Replay](REPLAY208.md)
includes the integration journal and Lean and FormalGen checks.

On [210–212](BAND210.md), the wave and gas test passed 28/32
on the original search and 31/32 with three retries. A separate
wave comparison failed on state 17. The correction at 103
transferred. The old fixed gas pair failed. [One state](ADVICE210.md)
needed only a bit about the rival's length to let one reading
do the work of two. Across both usable panels every fixed pair
fails, while three sites suffice. See the [two tables](ADVICE210.png)
and [replay](REPLAY210.md).

On [212–214](BAND212.md), all 35 states passed the fourth-zero
and gas tests. With the same eleven inputs, 52 widely spread
reflection pairs recovered the weight at 107 within .03 on 35/35.
Densifying the shorter range to 61 pairs gave 13/35.
[Four states](MESSAGES212.md) prove that one common binary
question about length cannot work on the 18-prefix test. Three
replies suffice on all 99 usable states across the three bands.
See the [figure](COMPASS212.png) and [replay](REPLAY212.md).

[Moving 61 reflection pairs](PLACEMENT212.md) recovered every
hidden prime weight through 157 at .03 on those 35 states. A
[one-prime reversal](PLACEMENT212.png) shows how a more complete
Euler product can still lose a gas match. Choosing among ten
cutoffs using the wave retained 19 successes on 64 eligible
earlier states against 13 for the best common cutoff.
[Replay and conditional Lean proofs](REPLAY_PLACEMENT212.md).

[The 214–216 test](BAND214.md) passed 33/34 states and
recovered the abstention in a separate continuation. A prime
product corrected a sparsely sampled wave. The wave then found
all 15 available product successes, against 12 at the best fixed
cutoff. On [packet 33](COMPENSATION214.md) the only successful
product required an inaccurate last weight with the earlier
weights fixed. See the [measurements](BAND214.png) and
[replay with Lean checks](REPLAY214.md).

[The 216–218 test](BAND216.md) recovered 32 of 34 states.
A separate [curvature test](EDGE_RESULT216.md) recovered both
abstentions with one local fit each. Shortening a certified
product kept all six gas successes and increased joint
successes with accurate weights from four to five. On
[packet 32](PIVOT_RESULT216.md) the rounding interval at
2 alone excluded all ten cutoffs under fixed numerical
targets. Allowing the targets to vary changed the answer.
See the [figure](BAND216.png), [replay](REPLAY216.md)
and [next registration](TRANSFER218.md).

Before generating that panel, an [exact counterexample](SELECTIVE218.md)
showed how leaving a shorter baseline alone can lose a joint
success even when its weights are accurate. The test protocol
stays fixed.

[The 218–220 test](BAND218.md) recovered all 35 states
and all 910 withheld weights through 157. Of 35 weights at
163, only three met the .03 tolerance. The selective policy
kept all 13 gas successes and increased joint successes from
five to eight. Two [exploratory repairs](INTERVENTION218.md)
passed the gas test at the cost of inaccurate weights.
[Minimum disclosures](DISCLOSURE218.md) settled three
open decisions. See the [figure](BAND218.png), [sampling
diagnostic](PHASE_RESULT218.md), [verification](REPLAY218.md)
and [next registration](TRANSFER220.md).

[The 220–222 test](BAND220.md) matched 30 of 34 states.
All 30 passed the independent fourth check, and 28 met all
fit requirements. A separate search recovered all four missing
states. In a [local test](BOUNDED220.md) on 203 earlier states,
a fixed cutoff separated 203 centers from 406 close neighbors.
On 39 states [the full range at 41](BAND220.png) was still
possible. Under wider uncertainty [the Compass](DISCLOSURE220.md)
resolved 48 of 59 eligible questions against 29 for the
equal-request control. See the [replay](REPLAY220.md)
and [next registration](TRANSFER222.md).

[On 222–224](BAND222.md) eleven measured weights identified
all 36 states. The registered instrument passed 31 complete
tests. In a later comparison, [all eight final sums](t222_subsets.json)
that included the estimate at 37 passed every wave check.
All eight omitting it missed the same four packets.
[The local test](LOCAL222.md) found that the two-weight
model could include the reference pairs and separate the
rivals at the required precision on at most [32 states](BAND222.png).
Allowing 43 to vary gave 36, even though each state's range
at 43 spanned the whole design box. See [shared readings](DISCLOSURE222.md),
[verification](REPLAY222.md) and the [224–226 plan](TRANSFER224.md).

## What the observer gets

* Twelve labeled prime coefficients through 37, each at six
  decimal places. No state ID, true spectral parameter, target
  coefficient, lower bound specific to the new band or reference
  zero is supplied to the predictor. The established equations
  of modular reflection and the upper search limit are supplied.
* One optional response in an alphabet of size ten. It specifies
  a subinterval of one existing rounding cell. The buyer locks its
  coordinate before receiving this answer. The earlier [seven-place
  replay](../node_guard/README.md) rounded separately, with up to
  eleven possible replies. We keep that comparison separate.
* The [linear rule](THEORY.md) asks for the coordinate with
  the largest absolute response at 47. One version holds the
  estimated spectral parameter fixed. Another fits it again under
  each perturbation. The latter costs 24 local fits per choice.
  [Lean](OneDigit.lean) and [FormalGen](proof.json) verify a
  sharp bound on one-coordinate communication in the rational
  additive model. Its application to these nonlinear fits is a
  testable hypothesis.
* Fit the parameter from 8 up to the band ceiling using the ±192
  inverse Mellin window. Correct within .01 of this value at ±224.
  Use 17 reflection equations to predict 41, 43 and 47. Grade
  raw coefficients. Clip to ±2 only for the finite reconstruction.
  An extra digit triggers a full recalculation.
* Compare the first three positive zeros with a shuffled,
  independently reconstructed wave, requiring reciprocal unique
  matches within .03 in maximum norm. Isolate the fourth only
  after fixing all matches. Compare with two separate PARI/GP
  integrations of the second grid through term 47. Both include
  47 explicitly. The [earlier intervention](../node_guard/THEORY.md)
  explains why wave agreement is a weak test of an individual
  coefficient. The numerical reference meshes can miss a close
  pair. Exact counting applies only to the stored finite waves.

## First registration, 188–190

The [scan](scan188.py) found 29 minima and accepted all 29.
The two numerical grids agreed on **all 348 input cells and
subcells**. Their maximum coefficient gap through 47 was
$8.72\times10^{-11}$ or less. The [catalogue](catalogue.json)
retains each minimum. These are numerical candidates, with no
proof that the search is exhaustive over the true spectrum.

| Reader | Within .003 at 47 | Median absolute error at 47 | All three weights within .01 | Matched and fourth within .001 |
|---|---:|---:|---:|---:|
| No new digit | 26/29 | .000601 | 28/29 | 28/29 |
| Fixed parameter when choosing | 27/29 | .000463 | 28/29 | 28/29 |
| Always choose 2 | 28/29 | .000411 | 28/29 | 28/29 |
| Refit when choosing | 28/29 | .000432 | 28/29 | 28/29 |

[The registered score](results.json) failed. Refitting reduced
mean squared error at 47 by a small amount against both fixed
choices. It lost to the average over all twelve single-digit
choices and to the original six-place reader (6.314303440).
State 15 dominated the mean squared errors. To make
that visible, the full-panel squared errors were 6.314406408
for refitting, 6.314406435 for always choosing 2, 6.314406980
for holding the parameter fixed, and 6.314305666 for a uniform
choice. Against always choosing 2, refitting won four cases,
lost nine and tied sixteen. The registered prediction of perfect
.003 accuracy by refining 2 failed.

**The response prediction held.** On all [348 interventions](alternatives.json),
refitting predicted the signed change at 47 with mean squared
error $1.61\times10^{-11}$, compared with
$5.24\times10^{-8}$ at fixed parameter, about 3,250 times smaller.
This is an error in a predicted movement. A correct movement
does not imply an accurate final answer. Even the best of all
twelve choices selected with hindsight missed state 15.
The two ranking rules chose different primes on nine packets.
Refitting chose 2 on 16 packets and holding the parameter fixed
chose 2 on 18.

### State 15

The narrow calculation chose $r=9.529865$ instead of the reference
$189.080300$. The wide fit was confined to a neighborhood of the
first estimate. Its predicted weight at 47 was about −13.45 instead
of .07765. All three buyers chose 2 here. Every one of the twelve
possible single refinements, and all twelve digits together, left
the solution near the low value.

The first grading attempt expected four positive roots in every
wave. The [integer audit](grade188.py) now checks a genuine empty
interval independently. Two of the 76 distinct reconstructions
were empty on $(0,12]$, both for state 15. They give no match
and fail the fourth test. We preserved every row and the frozen
predictions. The 3,964 verified cells contain 921 positive zeros
in total. The direct meshes agreed within $5.25\times10^{-11}$.

In the separate [replay](replay.json), reopen the full search at
±224 when the wide squared reflection defect still exceeds 1e−6.
Keep the lower defect. This triggered on just those two fits and
raised every strategy to 29/29 for all three weights at .01,
identity and fourth at .001. The replay used already chosen digits.
It motivated the next registration. The first score stands.


## Second registration, 190–192

The [new rule](RESTART.md) repeats the full search from 8 to
192 at ±224 whenever the local wide defect exceeds $10^{-6}$.
It keeps the solution with smaller wide defect, then decides
which digit to buy. The buyers repeat the whole procedure on
their revised inputs. Each reader starting from the coarse
packet pays for 13 restarts. Each buyer then pays for another
13 on the revised packets. The adaptive buyer also needs
$28\times24=672$ local fits to rank the coordinates.

All 28 numerical minima [passed admission](t190_catalogue.json).
The two grids agreed on 336 of 336 coarse cells and subcells,
with maximum difference through 47 below $9.15\times10^{-11}$.
The [integer check](score190.py) on 77 distinct forecasts covered
3,825 cells and 901 positive zeros. The two direct meshes differed
by at most $1.96\times10^{-10}$. The third wave differed from
the direct comparison by less than $2.67\times10^{-6}$.

| Reader | Within .003 at 47 | Median absolute error at 47 | Matched and fourth within .001 | End to end |
|---|---:|---:|---:|---:|
| Original | 13/28 | .037364 | 22/28 | 14/28 |
| Restart | 25/28 | .000939 | 27/28 | 27/28 |
| Restart and buy 2 | 27/28 | .000592 | 27/28 | 27/28 |
| Restart and buy by refitting | 27/28 | .000683 | 27/28 | 27/28 |

End to end requires the correct reciprocal match at .03, fourth
error at most .001 and **all three** raw weights within .01.
The [registered test](t190_results.json) failed. The restart
helped on all 13 flagged packets and left the other 15 alone.
The strongest prediction required detecting every miss. It
overlooked one. A small reflection error can coexist with
impossible prime coefficients.

The adaptive buyer asked about 2 twenty times, 3 five times and
5 three times. It beat always buying 2 on four states, tied on
twenty and lost on four. At 47 its mean squared error was
9,625.0233 versus 9,625.0280 for buying 2 and 9,625.0245 for
the restart alone. The original had 11,702.0147. One miss
accounts for nearly all the loss after restarting.

### State 14 and a necessary condition

The local search gave $r=23.270865$ for $r$ near 190.962790.
Its defect was $3.19\times10^{-7}$, below the threshold.
Its raw estimates at 41, 43 and 47 were approximately
$(-275.10,589.54,-519.96)$. The error at 47 was 519.13.

For a nonzero level-one Maass cusp eigenfunction $f$, modular
invariance, continuity on a compact core and cusp decay give
$0<M=\sup |f|<\infty$. In [Hartnoll and Yang, equation
33](https://arxiv.org/html/2502.02661v2), $T_p f$ sums $p+1$
values of $f$ divided by $\sqrt p$. With $a_1=1$ and
$T_p f=a_p f$, take the supremum to obtain

$$|a_p|M\le(p+1)M/\sqrt p,\qquad p\,a_p^2\le(p+1)^2.$$

This is the classical [trivial Hecke estimate](https://www.kurims.kyoto-u.ac.jp/~narutaka/notes/radulec.pdf#page=9)
with the normalization above. It requires no conjectural bound
of 2. At 47 the upper bound is about 7. The estimate has to
be checked **before** clipping the output for the wave.

A separate [margin audit](margin.json) asks whether the entire
tolerance interval is impossible. If the raw decimal is $y$,
put $d=\max(0,|y|-.01)$. Whenever $p\,d^2>(p+1)^2$, even the
nearest point to zero in the interval violates the bound.
No admissible coefficient could agree to .01. The analytic
argument is on paper. [Lean](Margin.lean) verifies the rational
implication given the squared bound. [FormalGen and an integer
calculation](bound_audit.py) check the lemma and the inequalities
on the saved decimals. This rejects state 15 on 188–190 and
ten original forecasts on 190–192. The weight at 47 alone
suffices for all eleven rejections. No rejection disappears
when we allow the .01 margin. Passing this test conveys no
guarantee of accuracy.

### After looking at the scores

The [replay](t190_hecke.json) keeps the purchases fixed. Before
any restart on 190–192, the residual detects 13 of 14 original
misses, overlooking 14. The unbuffered Hecke check detects ten,
overlooking 3, 6, 17 and 22. Together they detect all fourteen,
with zero extra flags in this sample. After the registered restart
the Hecke check calls for three more full searches among 64
distinct fits, all for state 14. We recompute its forecasts,
match against the whole pool again and check the fourth with
the original independent reference.

| Replay after both checks | End to end | Within .003 at 47 | Maximum error at 47 | Maximum fourth error |
|---|---:|---:|---:|---:|
| No digit | 28/28 | 26/28 | .005945 | .00000111 |
| Buy 2 | 28/28 | 28/28 | .001725 | .00000047 |
| Buy by refitting | 28/28 | 28/28 | .002326 | .00000047 |

The maxima in the table are rounded upwards. On this replay the
mean squared error at 47 is $5.81\times10^{-7}$ for buying 2 and
$7.77\times10^{-7}$ for refitting. The order reverses. The
adaptive choice has no consistent advantage over the cheap rule.

### Predicting twelve changes together

In the [secondary test](ADDITION.md), we multiplied each
saved response span by the signed fractional movement of its
input, then added the twelve products. The fit used all twelve
new digits. This costs more information than any single-digit
buyer gets. The [results](addition.json) compare predictions of
the **change** in the answer at 47.

| Band | Refitting, RMSE | Fixed parameter, RMSE | Predict no change, RMSE |
|---|---:|---:|---:|
| 188–190, exploratory | .00000537 | .000694 | .001349 |
| 190–192, secondary | .00003733 | .000884 | .001688 |

The second error met the .00005 prediction. The second study
was specified after individual replies existed and before
revealing all twelve. No packet changed its restart decision
under simultaneous refinement. We have evidence for local
addition on stable solutions, including a wrong one. A change
of solution remains a challenge.

## What to test next

On a fresh band, test whether a single moving-window search
using the same twelve readings can preserve the accuracy of
the full wide search. Compare both candidate searches before
scoring and report any disagreements. Record saturation of the
local search step as a diagnostic and keep the raw predictions
even when the diagnostic fires. The [third report](BAND192.md)
separates the registered comparison from later tests.

## Evidence and reproduction

These stages were committed separately in the Lab.

| Band | Registration | Choices | Forecasts | Matches | Scores |
|---|---|---|---|---|---|
| [188–190](PROTOCOL.md) | `7afeafab` | [24f0db1b](choices.json) | [940725d0](predictions.json) | [20461d00](matches.json) | [dcab6042](results.json) |
| [190–192](RESTART.md) | `7705488b` | [afdbf99c](t190_choices.json) | [d11c6648](t190_predictions.json) | [7fdad541](t190_matches.json) | [5cf2ec5d](t190_results.json) |

Run in this directory with the Lab's disk-backed Scratch.
The runs used Python 3.14.4, NumPy 2.3.5, SciPy 1.16.3, the
Lab's FormalGen, Lean 4.35.0 and PARI/GP 2.17.3. Point
`THOUGHT_LEAN_BIN` and `PARI_GP` at the corresponding executables.
Use single-threaded numerical libraries for a byte comparison.
These two score scripts check the first two panels directly.
The [third panel](BAND192.md#reproduction) has its own sequence.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest -v test_choice
python3 -B grade188.py --check
python3 -B score190.py --check
python3 -B verify188.py --check
python3 -B bound_audit.py --check
```

To regenerate each upstream computation in check mode, run the
following before the two score checks. Only the direct
integrations need GP.

```bash
python3 -B scan188.py --workers 2 --check
python3 -B choose188.py --workers 2 --check
python3 -B exchange188.py --check
python3 -B forecast188.py fit --workers 2 --check
python3 -B compare188.py wave --workers 2 --check
python3 -B forecast188.py match --check
python3 -B forecast188.py fourth --workers 2 --check
python3 -B enumerate188.py --workers 2 --check
python3 -B compare188.py direct --workers 2 --gp "$PARI_GP" --check
python3 -B scan190.py --workers 2 --check
python3 -B choose190.py --workers 2 --check
python3 -B forecast190.py reply --check
python3 -B forecast190.py fit --workers 2 --check
python3 -B compare190.py wave --workers 2 --check
python3 -B forecast190.py match --check
python3 -B forecast190.py fourth --workers 2 --check
python3 -B compare190.py direct --workers 2 --gp "$PARI_GP" --check
```

Check the exploratory and secondary analyses separately.

```bash
python3 -B replay188.py --workers 2 --check
python3 -B add188.py --workers 2 --check
python3 -B hecke190.py --check
```

carrier: catalytic_tape
geometry: sensitivity after estimating the spectral parameter
tape-native loop: borrow, restore, refine one of twelve weights, match three zeros, verify the fourth
repro: python3 -B score190.py --check
hardware dependency: none
