# Can two instruments identify the same Maass state?

**The registered blind fit matched 5 of 7 states. A separate fit using
modular reflection matched all 7, including a withheld fourth zero.**
Both runs rejected all 42 genuine wrong pairings. The first result
fell short of the registered target of at least 6 matches. The second
used the same states and was designed in response to that failure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

For numerical work on this shared machine, use the
[Compass CPU launcher](compass_cpu.sh) with a writable managed
Scratch payload. It keeps jobs on the same four logical CPUs
at low priority. The [208–210 replay](one_digit/REPLAY208.md)
shows the invocation and the separate verification steps.

## Find a Picard study

For the transition from calibration to new measurements, start with
[Study 292](one_digit/STUDY292.md) and the [Study 293 plan](one_digit/PLAN293.md).
The table follows the questions the Picard studies ask. Each report gives
its replay command. Check the plan before comparing scores across studies.

| Question | Report | Design and checks |
| --- | --- | --- |
| Can one reflection sector predict the other? | [294 · Sector transfer](picard_transfer294/STUDY294.md) | [Plan](picard_transfer294/PLAN294.md) · [Verifier](picard_transfer294/verify294.py) |
| Do predictions extend to prime powers? | [295 · Prime powers](picard_powers295/STUDY295.md) | [Plan](picard_powers295/PLAN295.md) · [Verifier](picard_powers295/verify295.py) |
| Why did matching predictions fail the intervention test? | [296 · Omitted prime](picard_missing296/STUDY296.md) | [Plan](picard_missing296/PLAN296.md) · [Verifier](picard_missing296/verify296.py) |
| What changes when the gap is inside the wave? | [297 · Interior gap](picard_hole297/STUDY297.md) | [Plan](picard_hole297/PLAN297.md) · [Verifier](picard_hole297/verify297.py) |
| Where did the transfer evaluation stop? | [298 · Reach](picard_reach298/STUDY298.md) | [Plan](picard_reach298/PLAN298.md) · [Overlap check](picard_reach298/overlap298.py) |
| Why did the forecast stop before scoring? | [299 · Error budget](picard_budget299/STUDY299.md) | [Plan](picard_budget299/PLAN299.md) · [Control](picard_budget299/CONTROL299.md) · [Stop check](picard_budget299/stop299.py) |
| Which local choices fit a single wave? | [300 · Global compatibility](picard_global300/STUDY300.md) | [Plan](picard_global300/PLAN300.md) · [Law](picard_global300/LAW300.md) · [Verifier](picard_global300/verify300.py) |
| Could the infinite tail reverse the pairing? | [301 · Conditional exclusion](picard_tail301/STUDY301.md) | [Plan](picard_tail301/PLAN301.md) · [Verifier](picard_tail301/verify301.py) |
| Can angular measurements reveal shared constraints? | [302 · Angular gas](picard_gas302/STUDY302.md) | [Plan](picard_gas302/PLAN302.md) · [Verifier](picard_gas302/verify302.py) |
| Which branch laws can a fourth moment distinguish? | [303 · Original control failure and corrected run](picard_four303/STUDY303.md) | [Plan](picard_four303/PLAN303.md) · [Verifier](picard_four303/verify303.py) |

## Later experiments on missing prime weights

In the [170 to 178 experiment](spectral_170_178/README.md), ten
measured prime weights and modular reflection recovered the hidden
eleventh weight within .01 for 109 of 109 states. A retrospective
test on four bands found that moving one pair of checks to the
turning point of the missing mode raised recovery from 286 to 469
of 469. The [audit](spectral_170_178/AUDIT.md) separates the
registered Compass run from both follow-ups.

The [transfer to 37](hidden_37/README.md) recovered 457 of those
469 weights at the predicted turning point. Moving .02 inward in
the log coordinate recovered all 469. A separate search above the
published range found 28 numerical candidates. Three failed the
original test and passed after we refined the search endpoints.
The [audit](hidden_37/AUDIT.md) keeps those scores separate.

[Choosing two reflection sites](hidden_41/README.md) recovered
the weights at 41 and 43 within .01 on 26 of 26 fresh states. A
[worst-case proof](hidden_41/THEORY.md) explains when the pair
suffices. Adding a column for 47 led to a [new transfer on 182 to
184](hidden_47/README.md). All three weights passed on 29 of 29.
The original node test stopped at 28. A targeted sample recovered
two skipped zeros in a separate replay.

A [curvature check and two new bands](node_guard/README.md)
separate reliable counting from recovering the weight at 47.
On 186 to 188 two reconstructions both identified all 30 states
and passed the independent fourth-zero check within .001. One
recovered all three missing weights within .01 on 7 states, the
other on 30. A [bound on the direct response](node_guard/THEORY.md)
explains why the first four zeros can be nearly insensitive to a
single coefficient. The [intervention](node_guard/visibility.json)
includes 47 explicitly and holds all other terms fixed.

[Spending one digit](one_digit/README.md) exposed a different
failure. On 188 to 190 every individual digit choice left one
wrong spectral fit in place. On 190 to 192 a registered rule
reopened the search using the same twelve prime weights and
raised end-to-end recovery from 14/28 to 27/28. A classical
Hecke bound caught the remaining error before clipping in a
separate replay. [A sharp communication bound](one_digit/THEORY.md)
and [an audit at tolerance .01](one_digit/margin.json) separate
the value of a new measurement from the ability to reject an
impossible answer.

On [192 to 194](one_digit/BAND192.md) the selective restart
rule passed every identity and fourth-zero test, yet missed
the coefficient at 47 by .238 on one state. One full wide
search on the same measurements passed 26/26, then all four
supplementary cases. The [stability calculation](one_digit/STABILITY.md)
shows how far the reported triples could move before a match
would fail. In a different problem, [the real-axis gas
budget](one_digit/PRIME_BUDGET.md) gives a worst-case price for
a partial reading of a new prime under independent Hecke bounds.

The [194 to 196 transfer](one_digit/BAND194.md) passed 30/30
wave identifications and independent fourth checks. A stricter
weight test missed three. The [one-bit rule](one_digit/BIT194.md)
separates point accuracy from conditional guarantees. Under
independent prime bounds, [two signs](one_digit/COMPLEX194.md)
suffice for a factor of 1.005 on the half-plane starting at 5/2
after twelve six-place readings.

On [196 to 198](one_digit/BAND196.md), the shared estimator
passed the tighter .003 weight test on all 31 states. A
[mixed one-bit sensor](one_digit/MESSAGES196.md) could cover
all 14 ambiguous cases under a fixed linear envelope.
[Dropping higher modes](one_digit/FOLD196.md) gave a separate
bound on how many exact prime weights suffice for gas ratios
when the spectral parameter is known.

On [198 to 200](one_digit/BAND198.md), eleven measured weights
sufficed for the entire search and for the wave and gas tests on
33 of 33 candidates. The same downstream score concealed 21
parameter misses in a simpler reader. A [local calculation](one_digit/SEPARATION198.md)
predicted the direction of the bias in all 31 selected cases.

On [200 to 202](one_digit/BAND200.md), one retry raised the
combined wave and gas score from 30/31 to 31/31. One parameter
miss survived. The [FormalGen replay](one_digit/BLEND200.md)
shows how changing one fit by a millionth can move the estimate
at prime 43 by more than the entire .10 tolerance.

On [202 to 204](one_digit/BAND202.md), eleven rounded weights
gave 31/31 on both wave and gas tests. Residuals that cancel
the fitted directions improved the estimate at 47. Its remaining
error led to [a prediction of the weight at 53](one_digit/HEIGHT202.md)
and a test of where to spend the next reflection pair.

On [204 to 206](one_digit/BAND204.md), the wave and gas
tests passed on 30/32 with two abstentions. A separately
frozen alternative search reached 32/32. Fixed heights beat
the variance rule for two new weights, 59 and 61. The
[disagreement at 61](one_digit/SENSITIVITY204.md) then
predicted the weight at 67 on the same states.

On [206–208](one_digit/BAND206.md), all 33 states passed the wave and
gas checks. The [shared error test](one_digit/SHARED206.md) correctly
predicted seven passes and three misses at 67, leaving 23 open.
[Additional reflection pairs](one_digit/EXTENSION73.md) recovered the
weights through 79 within .001 on this panel. Three discrepancies
in the claimed uncertainty at 67 led to a separate precision
check. [Replay instructions](one_digit/REPLAY206.md) cover the numerical
results and the updated FormalGen verifier.

On [208–210](one_digit/BAND208.md), eleven rounded prime weights and
reflection identified 33/33 states and passed every fourth
zero and gas test. Adding the registered weight checks through
97 left 32/33. [One extra reading](one_digit/TAIL208.md) later raised
the .03 score at 103 from 16 to 33. [Two gas ratios](one_digit/PROBES208.md)
excluded all four tested partial products even with variable
weights. The pair was selected on this panel. [Replay](one_digit/REPLAY208.md)
includes the integration journal and Lean and FormalGen checks.

On [210–212](one_digit/BAND210.md), the wave and gas test passed 28/32
on the original search and 31/32 with three retries. A separate
wave comparison failed on state 17. The correction at 103
transferred. The old fixed gas pair failed. [One state](one_digit/ADVICE210.md)
needed only a bit about the rival's length to let one reading
do the work of two. Across both usable panels every fixed pair
fails, while three sites suffice. See the [two tables](one_digit/ADVICE210.png)
and [replay](one_digit/REPLAY210.md).

On [212–214](one_digit/BAND212.md), all 35 states passed the fourth-zero
and gas tests. With the same eleven inputs, 52 widely spread
reflection pairs recovered the weight at 107 within .03 on 35/35.
Densifying the shorter range to 61 pairs gave 13/35.
[Four states](one_digit/MESSAGES212.md) prove that one common binary
question about length cannot work on the 18-prefix test. Three
replies suffice on all 99 usable states across the three bands.
See the [figure](one_digit/COMPASS212.png) and [replay](one_digit/REPLAY212.md).

[Moving 61 reflection pairs](one_digit/PLACEMENT212.md) recovered every
hidden prime weight through 157 at .03 on those 35 states. A
[one-prime reversal](one_digit/PLACEMENT212.png) shows how a more complete
Euler product can still lose a gas match. Choosing among ten
cutoffs using the wave retained 19 successes on 64 eligible
earlier states against 13 for the best common cutoff.
[Replay and conditional Lean proofs](one_digit/REPLAY_PLACEMENT212.md).

[The 214–216 test](one_digit/BAND214.md) passed 33/34 states and
recovered the abstention in a separate continuation. A prime
product corrected a sparsely sampled wave. The wave then found
all 15 available product successes, against 12 at the best fixed
cutoff. On [packet 33](one_digit/COMPENSATION214.md) the only successful
product required an inaccurate last weight with the earlier
weights fixed. See the [measurements](one_digit/BAND214.png) and
[replay with Lean checks](one_digit/REPLAY214.md).

[The 216–218 test](one_digit/BAND216.md) recovered 32 of 34 states.
A separate [curvature test](one_digit/EDGE_RESULT216.md) recovered both
abstentions with one local fit each. Shortening a certified
product kept all six gas successes and increased joint
successes with accurate weights from four to five. On
[packet 32](one_digit/PIVOT_RESULT216.md) the rounding interval at
2 alone excluded all ten cutoffs under fixed numerical
targets. Allowing the targets to vary changed the answer.
See the [figure](one_digit/BAND216.png), [replay](one_digit/REPLAY216.md)
and [next registration](one_digit/TRANSFER218.md).

[The 218–220 test](one_digit/BAND218.md) recovered all 35 states
and all 910 withheld weights through 157. Of 35 weights at
163, only three met the .03 tolerance. The selective policy
kept all 13 gas successes and increased joint successes from
five to eight. Two [exploratory repairs](one_digit/INTERVENTION218.md)
passed the gas test at the cost of inaccurate weights.
[Minimum disclosures](one_digit/DISCLOSURE218.md) settled three
open decisions. See the [figure](one_digit/BAND218.png), [sampling
diagnostic](one_digit/PHASE_RESULT218.md), [verification](one_digit/REPLAY218.md)
and [next registration](one_digit/TRANSFER220.md).

[The 220–222 test](one_digit/BAND220.md) matched 30 of 34 states.
All 30 passed the independent fourth check, and 28 met all
fit requirements. A separate search recovered all four missing
states. In a [local test](one_digit/BOUNDED220.md) on 203 earlier states,
a fixed cutoff separated 203 centers from 406 close neighbors.
On 39 states [the full range at 41](one_digit/BAND220.png) was still
possible. Under wider uncertainty [the Compass](one_digit/DISCLOSURE220.md)
resolved 48 of 59 eligible questions against 29 for the
equal-request control. See the [replay](one_digit/REPLAY220.md)
and [next registration](one_digit/TRANSFER222.md).

[On 222–224](one_digit/BAND222.md) eleven measured weights identified
all 36 states. The registered instrument passed 31 complete
tests. In a later comparison, [all eight final sums](one_digit/t222_subsets.json)
that included the estimate at 37 passed every wave check.
All eight omitting it missed the same four packets.
[The local test](one_digit/LOCAL222.md) found that the two-weight
model could include the reference pairs and separate the
rivals at the required precision on at most [32 states](one_digit/BAND222.png).
Allowing 43 to vary gave 36, even though each state's range
at 43 spanned the whole design box. See [shared readings](one_digit/DISCLOSURE222.md),
[verification](one_digit/REPLAY222.md) and the [224–226 plan](one_digit/TRANSFER224.md).

A [retrospective test on 100 states](one_digit/TWO_HEIGHTS.md)
asked whether the seven gas readings can force the last weight
of a finite product to be accurate. Among 1,000 products, 166
allowed a fit. Of these, 74 required an inaccurate weight and
92 allowed both kinds. [One reading](one_digit/AccuracyWitness.lean)
can expose a conflict with an independent accuracy interval
when a common gas fit exists. A fixed list needed five sites
to cover all 74 cases. See [packet 27](one_digit/TWO_HEIGHTS.png)
and the [224–226 warning study](one_digit/HEIGHT_TRANSFER224.md).

[The 224–226 comparison](one_digit/BAND224.md) matched all
34 states on the first three roots and passed the withheld
fourth. Adding the inferred weight at 37 to wave synthesis
raised joint wave and gas success from 26 to 34 with the same
eleven measurements. Only six passed the individual quality
checks. The catalogue failed its panel check. The
[local experiment](one_digit/LOCAL224.md) shows how 43
can affect 41 while its own value remains ambiguous.

Two product lengths can [agree on a wrong weight](one_digit/TAIL_RESULTS224.md).
For a free coefficient at 37 or above, there is a
[Lean proof](one_digit/GasDisk.lean) of a shared response
for the entire original half-plane at 10 ppm. The
[preflight policy](one_digit/PREFLIGHT224.md) declines all
1,330 archived endpoints. A [different instrument](one_digit/SHARED_LOG.md)
projects a grid of log magnitudes at real part 1.4 onto the
frequencies of 38 primes. Its paper bound stays below .03
under explicit assumptions. The numerical check uses simulated
products. [The 127 correction](one_digit/HARMONIC224.png)
tests a prediction from the recovered weight at 2.
[Replay instructions](one_digit/REPLAY224.md) include two
standalone arithmetic checks.

The [four-prime test](one_digit/PEEL227.md) then used seven
[reconstructed waves](one_digit/WAVES227.md) with spectral
parameters as inputs. Removing higher harmonics reduced the worst
clean error at 127 about 350 times. Under two opposite 10 ppm
biases, the gain was about 1.25 times and every individual outcome
reversed. The [interval test](one_digit/GATE227.md) tells when
the observer can guarantee improvement before opening the grades.

The [five-form transfer](one_digit/JOINT228.md) started from
[six-place spectral seeds](one_digit/WAVES228.md). With 1,978
magnitudes per form the joint estimator recovered all 190 weights
within .03, including both signs of targeted 9.999 ppm noise.
[Counting omitted prime powers](one_digit/BOUND228.md) bounds the
error at .022456 for arbitrary 10 ppm disturbances in the stated
Euler-product class. [New papers](one_digit/PAPERS228.md) also led
to a [three-reading test](one_digit/SPLIT228.md) on two Gaussian
primes of equal energy. An extra hidden prime defeats that design.

With all three factors present, [four magnitudes are necessary
and sufficient](one_digit/RETURN229.md) for their three free weights
at fixed real part six and unknown gain. If the extra prime is
optional, [two different returns](one_digit/IDENTIFY229.md) can
distinguish a short list of candidates above a signal threshold.
On [48 complete Gaussian character products](one_digit/ANGULAR229.md)
the four-site estimator missed 90 of 144 targets. Eight sites recovered
all 144 within .03 in each of three conditions.

The [weight-zero Picard comparison](one_digit/PICARD230.md) starts from
six published odd modes and grades by a separate even inversion.
A reconstructed Hecke branch passed 18/18 at the original eight
sites. Feeding the pure odd difference to the same algorithm passed
0/18. The branch label requires an orientation convention.

[Changing the sampling times](one_digit/CLOCKS230.md) gives an
exact minimum of four magnitudes for the three free weights in
the full bounded Gaussian product at real part six and unknown
gain, if the height is unrestricted. Four needed a maximum height
of 2390.84 in this construction. Six worked below 69. Neon's seven
gave the smallest bound, .015678. All five schedules passed 144/144
on a new character panel under each of three conditions. Two readings
suffice for the sign on a supplied branch with gap at least .096.

[Clock calibration](one_digit/POSITION231.md) changes the choice of
instrument. Under a common ±0.1% position error the long four kept
1 of 144 new targets and Neon's seven kept 85. Four angular channels
at height one kept all 144 on each of two designs with a shared
unknown gain. With exact positions and unrestricted angular indices,
[the height needed for uniform recovery](one_digit/HEIGHT231.md)
lies between .025885 and .025912 in the free product class. The
upper endpoint is an existence bound with no practical index limit.

[Finite angular bands](one_digit/BAND232.md) give eight exact
intervals for the minimum peak angular index when the reading count
is free. At height .029 the answer is 92. At .026 the minimum is
between 896 and 1,372. Reversing angular orientation preserved every
nearest identity on 48 new products while exchanging the two
split-prime estimates. The [count comparison](one_digit/TRADE232.md)
finds a working eight-reading design through 632 at height .05.

[Four angular pairs](one_digit/PAIRS233.md) bring that peak down
to 396. Three distinct nonzero magnitudes fail even with both signs
and a free zero reading through 632. Six arbitrary sites remain open.
[Two readers](one_digit/ANCHOR233.md) using disjoint angles aligned
their labels with one sign from a shared reference. Of 288 questions
on three other prime pairs, 210 received correct signs and 78 were
withheld. At height .05 the largest possible gap at $5+2i$ can
still be confused with a tie.

[Without a shared reference](one_digit/UNLABELED234.md), the readers
found the same seventh-ranked product from independently shuffled
lists. One bit giving the sign of the median also worked on those 48
products. Adding every mirror twin forced refusal. A preselected
rank message aligned 83 of 84 new catalogues. On 48 further products
that correction gave 134 correct signs and ten refusals on three other
prime pairs. The [one-way communication proof](one_digit/MESSAGE234.md)
gives an exact worst-case message count in the free Gaussian model
under a stated asymmetry margin.

[Feedback and shared randomness](one_digit/FEEDBACK235.md) separate
a worst-case limit on conversation length from the average cost and
the chance of refusal. On 48 products the five-bit worst case remains
even with feedback. A public table for six reconstructed Picard levels
allows a one-bit decision on all 4,032 asymmetric subsets of their 12
branch views. These are recombinations of known data.
[Two individually balanced primes](one_digit/JOINT235.md) gave 89
correct orientations on 96 fresh character triples with seven refusals.
Rotating only the second prime between rows flipped all 89 decisions.
[A check with independently shuffled projections](one_digit/SUPPORT236.md)
recovered those 89 directions on replay. On two fresh sets of 96,
requiring one common pair of prime values for both readings added
one decision per set over a matched control. The advantage vanished
under the stress shift. The [reading note](one_digit/CONNECTIONS236.md)
compares this test with possibility theory and bounded-error estimation.

[Binding and three-way consistency](one_digit/GEOMETRY237.md)
show why a mirror can satisfy every pair of readings and fail all
three together. An invariant tag recovered all links in 192 new
character triples, while 60 of 220 Picard subsets had a mirror tie.
[Memory for repeated measurements](one_digit/MEMORY237.md) gives
a 499-bit streaming encoding of the two mixed projections and a
490-bit worst-case lower bound under the free scalar model.

[Choosing the third probe](one_digit/PREDICT238.md) recovered 17 of
62 unresolved directions on new character triples. Nine were guaranteed
in advance. No single remaining probe resolved the other 45. On reused
Picard triples the 20 ambiguous row matches all survived anonymous
probes. Measuring a chosen packet settled each one in the simulation.
The [joint projection count](one_digit/CAPACITY238.md) closes the
previous 490 to 499 bit gap at exactly 497 bits for preserving every
possible future consistency test in that two-probe scalar model.

[Transfer to 16 higher Picard candidates](one_digit/TRANSFER239.md)
broke the three-symbol rule. Even the complete y rank record left
28 ties in each set of 560 triples. Before mixing the groups, testing
pairs at the source predicted all 182 full-record ties among 3,840
mixed triples. A parity bit from the other recorder fixed 180. The
two remaining triples required four different x messages. Across
these observations a fixed pair of separate rank encoders needs
four x messages and six y messages.

[The frozen code on 16 further candidates](one_digit/HORIZON240.md)
separated every rival on 4,960 new triples. Combining old and new
waves exposed ten possible message collisions despite zero actual
errors. On the same 31,744 mixed histories, changing probes 0 and 5
to 7 and 6 reduced the minimum separate rank alphabets from six by
six to two by six. A retrospective replay bought probe 6 only twice.
The [three-way rotation](one_digit/HEXAGON240.png) has an exact noise
window when both mixed lists are anonymous.

[Forecasting the second probe](one_digit/BUY241.md) named all four
purchases among 59,136 mixed triples before the new angular readings.
The second probe left all four histories at risk. Two actual replies
still tied. In both, all six orderings fit the same clean packets.
[The rank follow-up](one_digit/LABELS241.png) resolved both with
one three-valued reply apiece in retrospective replay.

In [Study 242](one_digit/SPATIAL242.md), four signed samples high
in each wave caught all 30 warnings in 480 flags. Most of their
signal came from a single prime mode. The signed rule cost more
flags than the unsigned control on the all-new panel, so it missed
the registered target. Wave scores can prioritize checks.

The [on-demand Compass reader](one_digit/WINDOW242.md) uses the
measurement error bounds to decide which groups it can skip.
In replay it generated 66 candidate triples directly from 471,460
possibilities. A second filter left 40 full checks. All 30 warnings
survived, including the 14 actual ties. With shared, addressable
readings it requested 1,408 of 2,736 scalars.

## The connection to the Canon

The Compass asks whether observers with different readings can
construct measurements that agree on a state-specific distinction.
Hartnoll and Yang's semiclassical model of a spacelike singularity
gives us a concrete target. An odd level-one Maass state has a
completed automorphic L-function. Its critical-line zeros are nodes
in the dilatation-basis wavefunction. Its real-axis L-function has
a prime-gas partition-function interpretation. The states use
the same prime-energy labels and different Euler coefficients.
[Conformal primon gas](https://arxiv.org/html/2502.02661v2)

This run uses published numerical Maass eigenfunctions from the
same modular billiard. It tests cross-representation prediction
within the model. The geometry and functional equations are supplied.
A physical singularity's compression to prime generators remains a
separate hypothesis about gravity.

## Inputs and scoring

- The wave instrument sees 257 normalized real samples of the odd
  radial profile on the positive half of a log-coordinate grid. The
  apparatus independently permutes the seven states and applies a
  random signed scale to each profile. The learner receives the grid,
  the samples and the odd parity. It applies a sine quadrature.
- The prime instrument sees 15 labeled coefficients per state,
  from p=2 through p=47. Its Hecke recurrence builds a finite
  Dirichlet expansion. A smoothed contour calculation uses the odd
  functional equation to evaluate the completed function. In both
  blind fits the arithmetic instrument estimates its own spectral
  parameter r from the coefficients. The r-given control supplies it
  explicitly. The parameter is never an input to the match scorer.
- The evaluator waits for both sets of predictions. It compares the
  first three positive sign-change roots, in order, with a fixed
  tolerance of .03 in their ordinates. The central zero is shared
  by symmetry and excluded. All 7 same-state and 42 wrong-state
  pairings are scored. They form one finite census.

The first [protocol](PROTOCOL.md) was committed at 7e7dbfa2. The
[numerical input excerpt](inputs.json) contains the first 47
wave coefficients from the Booker, Strombergsson and Venkatesh
archive, 15 coefficients per form from the LMFDB release, and source
hashes. Their coefficients agree within half a unit at the LMFDB's
sixth decimal place across all 47 checked indices per state. The
Uppsala host's certificate chain could not be verified locally.
The public Uppsala data were cross-checked against the authenticated
Zenodo release, and the wave calculation was checked against published
zeros after fitting. The two releases may share underlying numerical
work. The wave readings were generated in software.
[Uppsala archive](https://www2.math.uu.se/~ast10761/emaass/emaass.html) ·
[LMFDB release](https://doi.org/10.5281/zenodo.15490636) ·
[Booker and Then, Table 1](https://arxiv.org/abs/1703.08863)

## Registered measurements

| Prime-side input or method | True pairs accepted | Wrong pairs accepted | Correct nearest candidate |
|---|---:|---:|---:|
| 15 weights, blind real-axis fit | 5/7 | 0/42 | 7/7 |
| 15 weights and supplied r | 7/7 | 0/42 | 7/7 |
| Supplied r, only the n=1 term | 0/7 | 0/42 | 7/7 |
| Supplied r, shuffled weights | 0/7 | 0/42 | 7/7 |
| 15 shuffled weights, blind fit | 0/7 | 0/42 | 0/7 |
| 3 weights, blind fit | 1/7 | 0/42 | 3/7 |
| 1 weight, blind fit | 0/7 | 0/42 | 1/7 |

Nearest-candidate accuracy is a weaker test. A code using the
spectral parameter and the n=1 term already gets all seven nearest
matches in this panel. Its absolute predictions miss all seven
thresholds. The arithmetic weights matter for predicting the
ordinates, which is the substantive convergence test here.

Reducing the wave view to 129 or 65 nested samples leaves the
primary counts unchanged. Doubling the quadrature leaves both misses
in place. They were .095607421 for state 4 and .048423837 for state
10. The wave matched the published roots on 4/4 benchmark states.
The registered prime fit matched 3/4. [Results](results.json)

## Follow-up using modular reflection

The original result and the [follow-up design](FOLLOWUP.md) were
frozen in 084d0e15. The prime instrument now chooses r by asking
how nearly odd its inverse Mellin profile is, using fixed points
near the inversion boundary. It uses the same 15 coefficients.
This estimates r to within 1.77e-7 in all seven cases, compared
with a maximum error of .143 in the first fit.

| Prime coefficients | First three roots agree | Fourth root agrees | Wrong pairs accepted |
|---|---:|---:|---:|
| 1 | 0/7 | 0/7 | 0/42 on either test |
| 3 | 5/7 | 4/7 | 0/42 on either test |
| 15 | 7/7 | 7/7 | 0/42 on either test |

With 15 primes, the largest same-state gap in the first three
ordinates is .000020654. The nearest wrong fingerprint differs
by at least 1.405482690 in one ordinate. The largest same-state
fourth-root gap is .000838724. The two instruments also match
the published fourth ordinate on all four benchmark states.

The fourth root was held out as a target. This follow-up reused the
same seven states. It supports the particular reflection-based
instrument and leaves generalization to a fresh population open.
[Follow-up results](extension.json)

## Fresh panel and error audit

On 14 additional states the first three roots matched all 14 intended
pairs and rejected 182 wrong pairs at the registered margin. Five prime
weights were sufficient at that margin in this panel. The fourth root
alone accepted four wrong pairs and missed its registered target. The
wave view was reconstructed by modular collocation at the published
spectral parameter. The prime view inferred its own parameter from
prime weights. [Hardening results](hardening/README.md)

## Why the two computations meet

For the odd modular waveform, let y=exp(u) and put H(u)
proportional to y times the x derivative of the wave at x=0.
Modular inversion gives H(-u)=-H(u). The Mellin integral of
the Bessel expansion identifies the completed L-function with
the bilateral Laplace integral of H, up to a nonzero constant.
On Re(s)=1/2 this integral reduces to the sine transform of
H on u>=0.

The [prime instrument](prime_observer.py) uses the standard
Gamma factors and a smoothed approximate functional equation.
For real Dirichlet coefficients and odd root number, the two
contour terms on the critical line combine as twice the imaginary
part of the forward integral. The first fit checks that continuation
against direct Dirichlet values on the real axis. The
[reflection fit](reflection.py) instead checks modular oddness
by a numerical inverse Mellin integral. Each fitter receives only
its own samples. The state pairing enters at evaluation.

## Reproduction and scope

The numerical experiment checks 14 reversible sample acquisitions,
with byte equality and matching SHA-256 on 16,072 borrowed bytes.
This covers the simulated readout. Special-function evaluation and
fitting use ordinary software. The shifted Bessel quadrature agrees
with direct mpmath evaluations to 3.2e-15 on the checked points.
Root estimates depend on the sampling grid and working precision.

[Lean](Fingerprint.lean) proves the threshold and restoration
identities and checks the complete census on fingerprints rounded
to thousandths. The independent verifier also checks the decisions
using the reported decimals exactly. [FormalGen](verify.py) links
the two evidence receipts. These checks certify the numerical
report and its matching rules. Root isolation over whole complex
domains is outside their scope.

Use Python 3.14, NumPy 2.3.5, SciPy 1.16.3, mpmath 1.3.0,
the Lab Lean 4.35.0 pin and managed disk scratch. Replay uses the
committed input excerpt. Network fetches are unnecessary.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest -v test_automorphic
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B run.py --check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B followup.py --check
lean Fingerprint.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Measure the stability of the five-weight fingerprint on a new spectral
band. Use the first three roots to identify the state, then evaluate the
fourth ordinate as a prediction for that state.

carrier: catalytic_tape
geometry: common critical zeros and cross-view state correspondence
tape-native loop: borrow, sense, copy, uncompute, verify and compare
repro: python3 -B verify.py
hardware dependency: none
