# When should the Compass stop multiplying primes?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade_shift212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The same 61 reflection pairs can reach 157. The best place
to stop a finite Euler product depends on the state.** On
packet 21, knowing the next weight very accurately took the
worst gas error from 9.37 to 16.04 parts per million. The
limit was 10. The wave correctly chose to stop at 127.

![Five designs of equal size and the change from a pass to a failure on packet 21](PLACEMENT212.png)

The experiment uses the odd level-one Maass model in
[Hartnoll and Yang](https://arxiv.org/html/2502.02661v2).
The public data are eleven state-dependent prime weights
through 31 rounded to millionths. Both routes use the modular
model, the search and the same public data. The wave route
estimates the normalized $L$-function ratios. The product route
uses estimated weights in a finite set of Euler factors. The
[earlier tests](BAND212.md) of the first three zeros and the
independently calculated fourth zero are unchanged.

## 1. What did moving the observer buy?

Each final fit keeps 35 reflection pairs and moves 26. It follows
the search and a 46-pair initialization. Every pair evaluates a
constraint of the model at reciprocal heights. None is an extra
measurement of a prime weight. The nine designs together use a
union of 107 pairs per state. The comparison below is per design.
All five rows use 224 Fourier modes.

| End offset in log height | Last turning mode, rounded | Passed through at .001 | Passed through at .03 |
|---:|---:|---:|---:|
| 0.75 | 112 | 113 | 113 |
| 0.84 | 123 | 127 | 131 |
| 0.92 | 133 | 139 | 139 |
| 1.00 | 144 | 139 | 139 |
| 1.08 | 156 | 149 | 157 |

“Through” means every hidden prime starting at 37 passed
against every available comparison on all 35 states. The
widest fit recovered 26 hidden weights per state through 157,
910 comparisons, with maximum error 0.023988 rounded up.
At 163 it passed only 5/35. **There is no established hard
limit at 157.** These are limits of the fitted rules on this panel.

The [registered](SHIFT212.md) primary fit at 0.92 used 192
modes. Worst errors were $5.65\times10^{-8}$ at 127,
$1.27\times10^{-6}$ at 131, 0.000121 at 137 and 0.000446
at 139, rounded up. Only 2/35 passed .03 at 149. Through
131, changing to 224 modes moved the estimates by less than
$10^{-9}$. Truncation at 152 moved them by less than
$2\times10^{-7}$. Removing the unit penalties through 131
moved them by less than $1.8\times10^{-9}$. The old uneven
0.75 design reproduced its 28/35 at 127 and 0/35 at 131
exactly. Respacing to 0.75 gave 25/35 and 0/35.

See the [forecasts](t212_shift.json), [reference grids](t212_shift_refs.json)
and [scores](t212_shift_grade.json). The six new weights
137, 139, 149, 151, 157 and 163 were ungraded when the fits
were sealed. The states were already known. A separate
232-mode modular solve and two projections of the earlier
47-term references agreed to within $1.20\times10^{-9}$.
There were no invalid fits or reference faults on this panel.
These numerical cross-checks share the underlying model.

## 2. Can the observer tell when to trust a prediction?

At the lowest height the condition $2\pi p\exp(-u)=r$
gives $T=53\exp(d/100)$ for the final offset $d$ in hundredths.
The simple rule accepts a prime if $p\le T$. The second rule
propagates rounding, equation errors and uncertain tail weights
through the local response matrix. It accepts if the predicted
radius is at most .03.

| Rule on six new targets, five placements, 35 states | Correct passes | Missed successes | False passes | Correct rejections |
|---|---:|---:|---:|---:|
| Turning mode | 210 | 145 | 0 | 695 |
| Local sensitivity | 281 | 74 | 0 | 695 |

The same states appear repeatedly in these 1,050 calls. Treat
the counts as paired diagnostics. At 157 on the widest design,
the sensitivity test accepted one state and all 35 succeeded.

### What the inverse check actually establishes

Write $J\delta=b+\eta$ for the final linearized equations,
including penalty rows. Let $B$ be the computed approximate
left inverse and impose the componentwise assumption
$|\eta|\le a$. Charge one normalized equation floor, one
public half-cell and two units per penalized tail weight.
Set

$$
d=|Bb|+|B|a,\quad E=|I-BJ|,\quad
\rho=\max_i (Ed)_i/d_i.
$$

Every feasible displacement satisfies
$|\delta|\le d+E|\delta|$. For positive $d$ and $\rho<1$,
take a coordinate maximizing $|\delta_i|/d_i$. Calling that maximum $m$
gives $m\le 1+\rho m$. Therefore

$$
|\delta_i|\le d_i/(1-\rho).
$$

The [exact integer check](residual212.py) treated the supplied
binary64 matrices and vectors as dyadic rationals. The largest
unscaled defect entry exceeded 29,467, yet all 315 weighted
factors were below $9\times10^{-6}$. Correcting for feedback
changed 0/3,010 calls at .03. [All 1,611 positive calls](t212_residual.json)
passed. [Lean](ResidualBox.lean) proves the comparison argument
given the componentwise inequality. The assumed error box,
existence of a feasible displacement and fidelity to the
infinite nonlinear problem remain outside this proof.

The radii were less reliable at much finer precision. In
[27 cases](t212_bracket.json) at 109 or 113, at least one
numerical reference lay outside the radius. On every one of
those cases at least one other reference lay inside. There is
insufficient agreement to assign the discrepancy to the fit
or the reference at that scale.

## 3. Why a correct additional prime can cost a pass

At each site we compare a finite product normalized at $s_0=2.5$
to the corresponding gas ratio. The new prime multiplies the
current prediction by

$$
\frac{1-\lambda_p p^{-s_0}+p^{-2s_0}}
     {1-\lambda_p p^{-s}+p^{-2s}}.
$$

If $z$ is the old complex relative error and the increment
is $\Delta$, squared error changes by
$2\operatorname{Re}(\bar z\Delta)+|\Delta|^2$.
The missing factors can partly cancel one another. Knowing
one of them accurately can remove some of that cancellation.
The infinite limit places no monotonicity requirement on
these seven finite errors.

The [interval follow-up](BRACKET212.md) covered ten adjacent
prime cutoffs from 109 to 163. A pass requires all seven
relative errors strictly below $10^{-5}$. We enclosed the
coefficient comparisons plus $5\times10^{-7}$ each way,
and both direct meshes plus $10^{-7}$ per real or imaginary
component. The expanded version also includes the 1.08 fit
in every coefficient interval before padding.

| Rectangles on the same 35 states | Forced pass | Forced failure | Unresolved | Pass to failure | Failure to pass |
|---|---:|---:|---:|---:|---:|
| Reference | 49 | 290 | 11 | 8 | 15 |
| Expanded | 47 | 287 | 16 | 7 | 14 |

The first three columns count 350 products. The last two count
transitions among 315 adjacent steps. In both families, packet
21 passes at 127 with a worst error below 9.65 parts per
million. Including 131 forces at least 15.57 at $s=2.5+20i$,
for every assignment in the stated intervals. One such example
rules out monotone success for this task. It does not show a
loss of information. An observer allowed to ignore the extra
factor retains the earlier prediction.

## 4. Use the wave to choose the length

For each candidate length $i$ let $g_i$ be the largest of
the seven relative discrepancies from the wave. Choose the
earliest minimizer. Let $h_i$ be the largest relative error
against the targets. If the wave has maximum relative error
at most $e<1$, the triangle inequality gives

$$
(1-e)g_i-e \le h_i \le (1+e)g_i+e.
$$

An upper bound below the cutoff certifies the choice. A lower
bound reaching the cutoff at the minimizer rules out **all ten**
products. Otherwise abstain. For the selected length $i$,
$(1-e)h_i\le(1+e)h_j+2e$ for every competitor $j$.
[Lean](WaveGuide.lean) proves these decisions and the regret
inequality from the transfer bounds.

| Band | Eligible | Best common cutoff | Chosen using wave | Oracle |
|---|---:|---:|---:|---:|
| 212–214, exploratory | 35 | 12 | 16 | 16 |
| 208–210, backtest | 33 | 9 | 14 | 14 |
| 210–212, backtest with retries | 31 | 4 | 5 | 5 |
| All eligible | 99 | 25 | 35 | 35 |

Counts are **states with a passing product**. The best common
cutoff was 163. The oracle may choose any of these ten products
separately for each state after seeing both meshes. Matching
its binary success count says nothing about minimizing the
actual error. These products use estimated weights, including
the unreliable estimates at 163. A successful product alone
does not verify its individual factors.

The two [allowances](t212_shift_proofs.json) were calibrated
after scoring the 35 states. We then [froze the rule](BACKTEST212.md)
on the earlier panels, using [new products and choices](t212_backtest.json)
with the older wave forecasts. On 64 eligible backtest states
the allowance of 0.25 parts per million gave **15 guaranteed
passes, 45 exclusions and four abstentions** conditional on
the wave error. All 60 decisions agreed with the direct scores.
The four abstentions were all passing choices. An allowance of
one part per million gave 13, 41 and 10 respectively. The
smaller allowance held on both stored direct meshes for all
eligible states. It is unproved on future states.

[Both grades](t212_back_grade.json) retain the prior failed
reference check on state 17 of 210–212. Counting it against
the denominator gives 19/65 guided successes, 13/65 fixed
and 19/65 oracle. Keeping the three original abstentions at
packets 3, 21 and 28 yields 61 eligible cases with the same
success counts. The retries only supplied three more exclusions.
These panels do not constitute a prospective test on new states.

**Cost matters.** This rule already computes a wave estimate
that passes the gas tolerance. It also fits the weights and
evaluates all ten products. Its value here is finding which
truncations retain enough of the observable. The open test is
whether a cheaper guide with a justified error allowance makes
the same decision on a fresh band before seeing the targets.
No physical black hole was observed. The geometry being measured
is the relation between an instrument, a target and a tolerance.

[Replay, checks and commit order](REPLAY_PLACEMENT212.md)

carrier: catalytic_tape
geometry: changing the reflection heights and choosing a finite Euler product
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh grade_shift212.py --check
hardware dependency: none
