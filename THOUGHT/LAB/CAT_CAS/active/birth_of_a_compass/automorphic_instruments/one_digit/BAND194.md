# How much did the Compass know on 194–196?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The blind reader matched 30/30 states and passed all 30
independent fourth-zero checks. It missed the tighter target
for the weight at 47 three times.** A later fit on this known
band achieved 30/30 at that tolerance. How many answers could
the reader guarantee from the measurements alone? Under a fixed
linear model the answer was 17. One extra yes-or-no question
chosen for each ambiguous packet raised that count to 24.

## What was tested blind

[Hartnoll and Yang](https://arxiv.org/html/2502.02661v2) describe
two views of the same automorphic state in a semiclassical model
near a spacelike singularity. We used odd level-one Maass states.
The observer saw twelve labeled prime weights through 37 rounded
to six places. It used the modular reflection equations and a
search limit of 196. The shuffled [packets](t194_public.json)
supplied no spectral parameter, band floor, labels identifying the
states, zeros, or target weights at 41, 43 and 47.

| Stage | Lab commit | Evidence |
|---|---|---|
| Freeze protocol before seeing band | `9edbb045` | [Registration](TRANSFER194.md) |
| Freeze search and prime predictions | `a674871a` | [Survey](t194_survey.json), [predictions](t194_predictions.json) |
| Seal reciprocal matches before fourth zeros | `06ba7915` | [Wave triples](t194_waves.json), [matches](t194_matches.json) |
| Record fourth estimates | `7c966ffb` | [Fourths](t194_fourths.json) |
| Check direct quadratures and grade | `947a3ef9` | [Direct results](t194_direct.json), [score](t194_results.json) |

The two [matrix searches](MATRIX.md) made 64 and 62 proposals
on $194\le r<196$. Each admitted 30, all uniquely paired.
The scalar scan admitted 27, all among the 30. The three
additional states 4, 18 and 27 lie .003680212, .003377741 and
.002055106 from neighbors 5, 17 and 26. The two collocation
grids differed by less than $6.83\cdot10^{-13}$ in parameter
and $6.62\cdot10^{-10}$ in coefficient, with zero disagreements
in 360 rounded inputs. The [catalogue](t194_catalogue.json)
could still omit states. We use one-based catalogue numbers
and zero-based shuffled packet indices throughout.

All three arms searched from 8. The [moving method](MOVING.md)
used half-width $\lceil 8r\rceil/8+30$ during search. Both it
and the fixed ±226 control used ±226 for the final local
corrections, two units wider than in the previous band. The
older control used ±192 during search and ±224 locally.
The tests used raw estimates. Only the finite wave clipped
coefficients to $[-2,2]$.

| Search | All 3 weights at .01 | First 3 zeros matched | Matched and fourth at .001 | End to end | Weight 47 at .003 |
|---|---:|---:|---:|---:|---:|
| Older | 0 | 1 | 1 | 0 | 0 |
| Fixed | 30 | 30 | 30 | 30 | 27 |
| Moving | 30 | 30 | 30 | 30 | 27 |

End to end requires all three raw weights within .01, a correct
reciprocal unique match using the first three positive zeros
at cutoff .03 in maximum norm, and the fourth within .001 of
the independent numerical reference. Two PARI/GP meshes through
term 47 agreed to within $2.30\cdot10^{-9}$. The separate
comparison triples differed from direct results by less than
.00001831. Both wide searches had maximum matched fourth error
below $9.24\cdot10^{-7}$. Exact counting of the finite wave
does not certify all zeros of the analytic function.

For the moving arm the largest absolute errors at 41, 43 and
47 were .00001113, .00003419 and .00499183. The .003 misses
were states **7, 23 and 26**. This is the failed registered
prediction retained as `passed: false`. Wave agreement can
survive an erroneous coefficient, as in the [earlier
intervention](../node_guard/THEORY.md). The Hecke violation
and residual threshold each caught every older-control failure.
Exhausting the local move caught one. Every older case failed,
so its false alarm behavior on successes remains untested.
Neither wide arm raised any alarms, and neither had .01 failures
to test sensitivity.

| Work counted | Moving | Fixed |
|---|---:|---:|
| Initial site-frequency products | 429,594,030 | 735,372,270 |
| Global trials with refinements | 40,660 | 40,661 |
| Products in those trials | 774,768,474 | 1,323,637,533 |

Savings were 41.58% initially and 41.47% overall. Applying full
width to the identical moving trials would cost 1,323,604,980
products. These are arithmetic counts. Elapsed time was not a
registered outcome.

## Why the scan missed close neighbors

The [phase study](PHASE194.md) used five known pairs. The
predictions (`2957bc32` plan, `3c650956` [models](t194_phase_models.json))
preceded [evaluation](t194_phase_results.json) at `7c966ffb`.
For gap $g$ and spacing $d$, sampling distance to the nearer
root gives two strict minima with probability
$\max(0,\min(1,g/d-1))$ under a uniform shift, ignoring ties.
The nearest sample indices must differ by at least two.
[Lean](Doublet.lean) checks the integer condition away from
ties and a discrete phase count $\min(h,\max(0,g-h))$ for
$h$ offsets in integer units.

The alternative model retains the projected responses of
both directions. For squared norms $a,b$ and dot product $c$,
minimizing the squared norm along the affine line between
them gives $(ab-c^2)/(a+b-2c)$ when the denominator is positive.
The [proof receipt](t194_theory.json) covers this algebra too.

Each cell gives **observed / nearest prediction / projected
prediction** for the number of splits in 32 offsets. Grid A
and B are the two collocation grids. Here $h=1/400$.

| Pair | A at $h$ | A at $h/2$ | B at $h$ | B at $h/2$ |
|---|---:|---:|---:|---:|
| 4–5 | 13 / 15 / 12 | 32 / 32 / 32 | 12 / 15 / 12 | 32 / 32 / 31 |
| 11–12 | 8 / 11 / 8 | 32 / 32 / 32 | 2 / 11 / 2 | 29 / 32 / 30 |
| 13–14 | 21 / 22 / 21 | 31 / 32 / 31 | 22 / 22 / 22 | 32 / 32 / 32 |
| 17–18 | 10 / 12 / 10 | 32 / 32 / 32 | 9 / 12 / 10 | 32 / 32 / 32 |
| 26–27 | 0 / 0 / 0 | 18 / 21 / 18 | 0 / 0 / 0 | 21 / 21 / 21 |

Nearest distance predicted 610/640 decisions. The projected
model predicted 634/640. At nonzero offsets the scores were
590/620 and 614/620. The original spacing could resolve 4–5
and 17–18 by shifting. For 26–27 the finer grid helped and
even that grid sometimes missed. These are correlated decisions
about known pairs.

## Which error model survives a simultaneous test?

After seeing the three misses, we [specified](SHARED194.md)
a change at `7c966ffb` and [froze six fits](t194_shared.json)
at `8d3dbd7a`, then [scored](t194_shared_score.json) them at
`d052e92d`. The same rounded input contributes to all 17
equations. Let $B$ contain those shared error directions,
unmodeled primes and a numerical floor. Let $d$ describe a
common change in the parameter. Whiten the residual using
$C=BB^T$ and fit $X=[A,d]$ by generalized least squares.

| Fit on known states | Within .003 at 47 | Mean square error at 47 |
|---|---:|---:|
| Original | 27 | 2.72439e−6 |
| Add common parameter change | 28 | 1.60656e−6 |
| Add weight 53 alone | 13 | 9.94320e−5 |
| Diagonal of $C$ and parameter change | 29 | 1.07063e−6 |
| Full $C$, parameter fixed | 28 | 3.32119e−6 |
| Full $C$ and parameter change | 30 | 1.22131e−7 |

The last fit improved 24 cases, reduced mean square error by
a factor of 22.3 and reduced median absolute error from
.00076880 to .00022769. Its maximum error was .00083633.
This was a new coefficient estimate on the known panel. We
kept the earlier blind predictions and wave scores intact.

The [joint audit](t194_joint_uncertainty.json) exposed an error
in interpreting the uncertainty. For $X\theta+Bz=y$ write
$H=X^TC^{-1}X$, let $\hat\theta$ be the fitted value and put
$m=(y-X\hat\theta)^TC^{-1}(y-X\hat\theta)$. The minimum-norm
error for fixed $\theta$ is $B^TC^{-1}(y-X\theta)$, orthogonal
to the kernel of $B$. Completing the square, the exact condition
for compatibility with $\|z\|_2\le1$ is

$$m+(\theta-\hat\theta)^T H(\theta-\hat\theta)\le1.$$

All four individual errors were within their separate
$\sqrt{(H^{-1})_{jj}}$ radii on all 30 packets. Yet only 6
packets even admitted $m\le1$ and only 2 reference vectors
were inside, on either grid. The exact solution of the stored
decimal equations differed from the numerical fit by less than
$7.09\cdot10^{-13}$. The discrepancy comes from the joint
assumption.

Under the alternative constraint $|z_j|\le1$ for each error,
rational witnesses reproduced both reference grids on all
30 packets, including the errors of the twelve readings.
The [interval plan](BOX194.md) at `d052e92d` led to [exact
endpoints](t194_box.json) at `df454f94` and [scores](t194_box_score.json)
at `947a3ef9`. The old estimator's bound certified .003 on
3 cases. Optimizing both endpoints conditional on the data
tightened every interval, certified .003 on **17** and .01 on
all 30. All 30 midpoints happened to be within .003. Their
largest error was .001241. The bounds are conditional on the
specified linearization, noise scales and decimal matrices.

## Which one-bit questions work?

The [criterion and test](BIT194.md) were committed at
`947a3ef9` before [decisions](t194_bit.json) and
[replay](t194_bit_audit.json) at `d1952a8e`. With attainable
extremes $L,U$ more than $2\epsilon$ apart, a binary sensor
suffices exactly when no reading can hide both a target
below $U-2\epsilon$ and a target above $L+2\epsilon$.
[Lean and FormalGen](Binary.lean) checked this equivalence
for arbitrary sensor types and rational targets. The two
extremes need different messages, forcing the incompatible
tails apart. A separating bit lets the reader return
$L+\epsilon$ or $U-\epsilon$.

The sensor can compare one true input weight to a chosen
threshold inside its rounding cell. Selection uses the packet
alone. For each of the 13 uncertain packets we evaluated all
12 sensors. A successful cut has two rationally checked sides.
A failure has a shared reading and conflicting targets. No
answer from a reference state is needed to certify a policy.

| State | Packet index | Primes with a valid threshold at .003 |
|---:|---:|---|
| 5 | 27 | 2 |
| 6 | 1 | 3, 5, 11, 19 |
| 7 | 17 | None |
| 11 | 22 | 2, 11 |
| 14 | 18 | 2, 7, 11, 19 |
| 16 | 25 | None |
| 18 | 26 | 3, 5, 7, 11, 13, 17, 19 |
| 21 | 10 | None |
| 22 | 16 | None |
| 23 | 8 | 7 |
| 25 | 6 | None |
| 26 | 14 | 3, 7 |
| 28 | 12 | None |

There were 21 cuts and 135 collisions, with none unresolved.
In 106 collisions the two targets at the same reading differ
by more than .006, so an exact reading there still fails in
the worst case. For state 22 every prime had such a witness,
with gap above .00685. The pair of witnesses may change with
the prime. Six packets resist any single binary question of
this kind. Where we only proved a binary obstruction, a richer
reply may help.

Asking about 2 would certify 20/30. Either best fixed prime,
7 or 11, would certify 21/30. Selecting the prime separately
would certify **24/30**. These are guaranteed cases if a
truthful bit is provided. The six remaining cases concern
possible solutions of linear equations, which need not extend
to genuine modular states.

An initial summary counted primes failing everywhere instead
of requiring each prime to fail somewhere. The corrected test
agrees with the best fixed count. The SHA-256 of the sorted
JSON decision records stayed
`6391de823b67841adec61cd40defb04bb37a388ceca0ef0bcdefc6527a7fe669`.
[Replaying](verify_bit194.py) all 372 final bases without a
numerical optimizer checked all 60 original and 312 restricted
endpoints for exact primal feasibility and dual equality.

## The gas asks a different question

The registered moving forecast placed the weight at 41 in the
correct one of twelve equal bins on both grids for every state.
Each ±.01 range picked a single bin. Only bins 4, 5, 6 and 7
were occupied, with counts 4, 9, 14 and 3. The two signs at
41 and 43 were also jointly correct on 30/30 on each grid in a
later comparison. The [complex product result](COMPLEX194.md)
requires truthful replies. Predicting these replies on one
panel leaves that premise open on new states.

The next clean test is to freeze the shared fit and the box
intervals on a fresh band, before scoring the weights, signs
or fourth zeros. Score point accuracy, whether the reference
actually lies in the interval, how many intervals meet the
tolerance, and how many extra questions have certified answers.

## Reproduction

Use the [same tools and environment](README.md#evidence-and-reproduction)
in this directory. The original direct quadratures also
reproduced in reversed order. Check mode reproduces recorded
failures as well as successful predictions.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest -v test_choice test_joint test_counts192 test_194
python3 -B catalogue194.py --workers 3 --check
python3 -B forecast194.py fit --workers 4 --check
python3 -B reference194.py wave --workers 4 --check
python3 -B forecast194.py match --check
python3 -B forecast194.py fourth --workers 4 --check
python3 -B reference194.py direct --workers 5 --gp "$PARI_GP" --check
python3 -B score194.py --check
python3 -B phase194.py predict --check
python3 -B phase194.py evaluate --workers 2 --check
python3 -B shared194.py predict --check
python3 -B shared194.py score --check
python3 -B joint_uncertainty194.py --check
python3 -B box194.py predict --check
python3 -B box194.py score --check
python3 -B bit194.py --check
python3 -B theory194.py --check
python3 -B verify_bit194.py --check
```

carrier: catalytic_tape
geometry: conditional intervals and binary questions for shared reflection errors
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score194.py --check
hardware dependency: none
