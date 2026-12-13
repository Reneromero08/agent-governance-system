# A better wave can coexist with a worse choice of heights

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**On 32 new states, eleven rounded prime weights gave 30 complete
recoveries and two abstentions.** A separately frozen search
retained the next plausible minimum and recovered both. The most
informative failure came from a different test. When the instrument
changed its choice of heights to minimize predicted variance, **all
14 changes made the actual estimate worse**. That led to a
[new reading of the weight at 67](SENSITIVITY204.md).

The experiment concerns the odd level-one Maass sector of
[Hartnoll and Yang's model](https://arxiv.org/html/2502.02661v2).
One state gives a sequence of Hecke weights, an automorphic
$L$-function and a wave in the scaling basis. We test numerical
recovery in that model. These data cannot establish a physical
law at a black-hole singularity, catalogue completeness or the
minimum number of primes.

## From eleven weights to the wave and gas

[Registration](TRANSFER204.md) preceded catalogue generation in
`cccd5ee2`. The [survey](t204_survey.json) found 32 candidates
in $204\le r<206$. The scalar and two projected matrix searches
agreed. Each packet gave labeled integer millionths for the primes
through 31. Identities, the band floor and comparison data were
withheld. Both collocation grids agreed on every input cell.

The observer searched from 8 to 206 and checked local rank, the
Hecke bound at 37 and the search edge. Five rank and bound alarms
and four edge alarms triggered a finer sweep. Seven cleared.
Packets 13 and 31, numbered from zero, again failed both rank
and bound checks. Their global minima near 9.53 looked better by
the search loss than the solutions near 205. Both count as failures.

We committed [the primary forecasts](t204_predictions.json) and
[a separate diagnostic](RESCUE204.md) in `fa939916`. The diagnostic
repeated the sweep, ranked distinct minima and tested them until
one cleared the same alarms. In each case the second candidate
passed. The [diagnostic forecasts](t204_rescue.json) were frozen
in `e1d9f92a` before the comparison grids or waves were generated.
The primary search used 41 global sweeps and 41 local fits. The
diagnostic added two sweeps and four local fits. See the
[cost ledger](t204_geometry.json) for the search products.

[Triple matches](t204_matches.json) were frozen in `8ab1d5ee`
before opening [fourth roots](t204_fourths.json) or the
[direct quadratures](t204_direct.json). All three arms reconstructed
their waves from the original eleven inputs. The fits change
the spectral parameter. Predicted higher-prime weights are
tested separately and are never fed into these waves.

| Reader | Correct matches | Wrong | Fourth within .001 | All seven gas ratios | Joint passes |
|---|---:|---:|---:|---:|---:|
| Retried anchor | 30 | 0 | 30 | 30 | 30/32 |
| Fixed 30 pairs | 30 | 0 | 30 | 30 | 30/32 |
| Fixed plus secondary search | 32 | 0 | 32 | 32 | 32/32 |
| Eleven Euler factors | — | — | — | 0 | — |

The first three roots had to be unique reciprocal nearest
neighbors within .03 in maximum norm. Fourth roots had to pass
on both PARI/GP meshes. We also required relative error below
$10^{-5}$ at all seven [normalized gas ratios](GAS196.md)
on both meshes. The anchor includes checks on 37 and $r$.
The two fixed arms include all six targets below on both grids.
The product control sets the missing tail to one. The wave route
uses modular symmetry and the fitted parameter.

Across the secondary panel the largest fourth error was below
1.59e-6 and the largest ratio error below 2.11e-7. The two
direct meshes differed by at most 3.98e-13 at the roots and
1.13e-12 on relative ratios. The independent comparison triples
differed from the direct roots by at most 1.50e-5. The audit
of the finite reconstructed waves left no unsettled counts.
The two integral rules share the catalogue and the 47-term
truncation. See [the full score](t204_results.json).

## Did one new pair transfer?

Yes on every state that reached the fit. The [previous rule](HEIGHT202.md)
adds one pair at log height $\log(2\pi\,47/r)+.060$. At 53, all
30 primary forecasts passed .001 with this rule. Without the
pair, none passed. The two abstentions defeat the registered
all-state claim. Adding the secondary forecasts gives 32/32.

| Reflection pairs | Placement | Within .001 at 53, primary | RMS error on 30 outputs |
|---:|---|---:|---:|
| 29 | Original | 0/32 | 1.92e-1 |
| 46 | Interleaved | 3/32 | 2.06e-2 |
| 30 | One shifted pair | 30/32 | 1.22e-5 |
| 46 | Seventeen shifted pairs | 30/32 | 2.88e-7 |

The fixed six-parameter fit had maximum errors on grid two of
1.20e-10, 1.07e-10, 2.79e-10, 5.08e-8, 4.92e-12 and 2.60e-5
or smaller at 37, 41, 43, 47, $r$ and 53 respectively. The
[extra reference grids](t204_grids.json) agreed within 7.46e-10
across 53, 59 and 61. Both grids gave the same success counts.

## Two hidden weights can look almost identical

Fit 59 and 61 as two more coordinates. After whitening and
projecting away the earlier six columns, write the two remaining
squared lengths as $a,b$ and their inner product as $c$. With
$D=ab-c^2>0$, the nominal marginal variances are $b/D$ and
$a/D$. Large lengths can leave the two directions almost parallel.
For instance, $(a,c,b)=(10,9,10)$ has higher separate strengths
and worse maximum variance than $(4,0,4)$.

We compared 253 choices of two extra pairs. A pair labeled $j$
is at $\log(2\pi\,53/r)+j/100$. The planned readers used 53
pairs to choose 32. A standalone fixed implementation evaluated
only 32 and reproduced all eight fitted values exactly.

| Choice | Both within .001, primary | RMS of larger error on 30 outputs | With both secondary inputs |
|---|---:|---:|---:|
| Minimum worst variance | 28/32 | 4.51e-4 | 30/32 |
| Maximum determinant | 3/32 | 4.57e-3 | 4/32 |
| Maximum product of strengths | 2/32 | 4.60e-3 | 3/32 |
| Raw norms | 1/32 | 1.09e-2 | 2/32 |
| Fixed (6,8) | 30/32 | 1.54e-4 | 32/32 |

The variance rule cleared the 80% target and reduced mean
squared maximum error by factors of 104 and 585 against the
independent and raw rules. It lost to the fixed pair by a
factor of 8.53. It chose (6,8) sixteen times, (10,11) eleven
times and (9,11) three times. Its two additional misses were
catalogue indices 6 and 15. Neither a lower nominal variance
nor a larger determinant guarantees a smaller realized error.

[Lean](Profile.lean) checks the algebra under the stated
assumptions. The [paired FormalGen replay](../profile204/certify.py)
checks exact nominal variances on 60 chosen designs, two
per primary output. A separate rational calculation checks
both selection rules over all 7,590 saved designs. The largest
relative difference from the independent numerical scale
squared was below 8.86e-9. The [first](../profile204/evidence_gram.json)
and [second](../profile204/evidence_inverse.json) receipts
certify computations on the stored Gram entries. This leaves
the SVD, noise assumptions and accuracy predictions subject
to numerical tests. [Replay instructions](REPLAY204.md).

carrier: catalytic_tape
geometry: search rank, pair placement and the distinction between modeled and actual error
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score204.py --check
hardware dependency: none
