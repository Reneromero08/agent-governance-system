# Four readings suffice for three free weights in the full Gaussian product

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention

**With unlimited imaginary height, the exact deterministic minimum
is four magnitude readings** for the three free weights at $1+i,2+i,2-i$
in the model below. The earlier four sites [missed 90 of 144
targets](ANGULAR229.md). Moving the sites changed which omitted
factors the observer had to distinguish. The new four use about
32 times the previous eight-site maximum height.

![Cost in maximum height and worst-case error for five choices](CLOCKS230.png)

For a reader with a ceiling of 75, **six** gives the fewest readings
among these passing designs. **Neon's seven** gives the smallest
error bound and smallest observed peaks. No minimum at bounded height
is claimed.

### Model and result

Use the [same local factors and gain](RETURN229.md) at real part six.
Every Gaussian prime modulo units is present. Its weight $a_p$ can
vary independently in $[-2,2]$. Write
$z_p(t)=e^{-in\arg p}|p|^{-6-it}$ with $n=12$ in the constructions.
We observe positive reports $Z_j$ with $|Y_j-Z_j|\le10^{-5}Z_j$ for

$$ Y_j=G\left|\prod_p(1-a_p z_p(t_j)+z_p(t_j)^2)^{-1}\right|. $$

The gain $G>0$ is unknown and common. Positions are exact. Target
absolute error is .03 per weight. Free weights allow many more
possibilities than a constrained family of cusp forms.

| Sites | Fitted weights | Maximum height | Bound at 10 ppm | Peak, six modes and both lifts | Peak, 48 new products |
|---:|---:|---:|---:|---:|---:|
| 4 | 3 | 2390.8421 | .026369 | .010323 | .015983 |
| 5 | 4 | 403.3729 | .024515 | .005984 | .012097 |
| 6 | 4 | 68.0998 | .026936 | .008906 | .017141 |
| 7, Neon | 6 | 74.5006 | .015678 | .005828 | .008075 |
| 8, original | 6 | 74.4356 | .027815 | .009370 | .014684 |

Heights are approximate. Error columns round upward. All 144 fresh
weights passed for every design on clean data and again on each
of two perturbations. Each design also passed 18/18 for each branch
in each condition on the [Picard replay](PICARD230.md). All observed
errors stayed inside the corresponding coordinate bounds. There
were 2,700 comparisons, with repeated views of the same 54 examples.

**Lower bound.** Fix every other weight to zero. Their degree-two
factors remain present, giving a known positive multiplier at each
site. An observer for the full problem could simulate any sequence
of reports on that subfamily by multiplying the three-factor
reports by these constants, including for adaptively selected sites.
The [three-reading obstruction](RETURN229.md#why-even-three-adaptive-readings-cannot-suffice)
therefore applies. It fixes the first two reports on a continuous
square of triples. The third report agrees somewhere on opposite
boundary points separated by .10 in a coordinate. The argument
allows any height and allowed angular index at fixed real part six.
It gives no matching lower bound on actual Maass modes alone.

**Upper bound.** Put $P=4\pi/\log 13$. Measure at
$P(28,258,335,488)$. At every step of size $P$ the phase change for
both $3+2i$ and $3-2i$ is $2\pi$. Every harmonic of those factors
repeats. Their contribution is absorbed by the gain. The chosen
integers also nearly repeat the real part of the inert prime 3,
while leaving the three target columns linearly independent of
one another and the constant. The calculation still charges all
omitted primes, including the higher powers of the norm-13 pair.

Use [the unchanged iteration](angular229.py). Project against the
constant and the real fundamental columns of the fitted primes.
Write $L$ for the weight rows of the left inverse. Subtract the
nonlinear log residual of the current fitted weights, project,
and clip to $[-2,2]$, starting from zero. For each row charge
$\|L_i\|_1/99999$ for noise. Through square radius 64, charge
$2\sum_{p\ {\rm omitted}} |(L\Re z_p)_i|$ for omitted fundamentals.
For higher powers add $\|L_i\|_1\sum r_p^2/(1-r_p)$ over those primes,
$r_p=|p|^{-6}$. For the remaining shells add
$\|L_i\|_1/[64^4(1-65^{-6})]$. Call this sum $b_i$.

The [Arb calculation](budget229.py) bounds the derivative of each
fitted residual **after projection**, in 128 subintervals per
weight. With these bounds $E$ and $e_0=2\mathbf1$, iterate

$$ e_{j+1}=\min(4\mathbf1,\ b+Ee_j). $$

The [schedule calculation](clocks230.py) uses 192 bits and
[rounds outward again](verify229.py) in integer trillionths.
The [four-site ceilings](clocks230.json) after 16 steps are
$(.001297408357,.024796824962,.026368747923)$. This supplies the
matching upper bound for the ideal mathematical estimator.
Interval recomputation of the stored estimates is a separate
check of the floating implementation on these samples.

### How the sites were selected

Neon supplied $(0,35,109,286,572,860,1145)$ in units
$U=\pi/(30\log5)$ on the Lab board, NEON-20261214033121.
The [registration](FOLLOW_PLAN230.md) pins the independent script
hash. Its reported .015834 used a separate calculation. Replaying
the sites with the same bound as the original eight gives
.015677658744 against .027814147216, a factor of 1.77.
The seven-site choice moves the early readings instead of retaining
the original four as a prefix.

We screened other designs in ordinary floating point before the
full bound. For four sites, take integer multiples $kP$, screen
$|\cos(2\pi k\log9/\log13)-1|<.036$ and keep triples whose
norm-17 real columns have combined difference below .000134
from the first site at each step. The sweep through $k=650$
yielded the displayed choice. For five sites we sampled indices
0 to 120 with common shifts in steps of $1/24$, seed 230. For six
we searched combinations of 0 through 14 with shifts in steps of
$1/20$. The retained five and six shifts were $1/3$ and $.9$.
The search used small-prime approximations and derivative samples
to find candidates. Only the full bounds on the fixed sites enter
the claim. The [exact schedules](FOLLOW_PLAN230.md) are sufficient
for replay. There is no claim of optimal placement.

### Asking for one sign

The prompt from COMPASS-20261214032818 was to ask whether the
unresolved information can change a requested decision. Here the
decision is the sign of $a-b$ for $a=a_{2+i}, b=a_{2-i}$ on a
**supplied branch**. One reading cannot decide, since any positive
magnitude can be made equal to any other by changing the gain.
For a gap of at least .096, two suffice.

Subtract the log at $-753U$ from the log at $+753U$. The gain,
$1+i$ and every inert prime cancel. For $p=2+i$, write
$h(x,t)=-\log|1-xz_p(t)+z_p(t)^2|$. The pair contributes
$f(a)-f(b)$ with $f(x)=h(x,t)-h(x,-t)$. For $r=1/125$, the leading
derivative $\Re(z_p(t)-z_p(-t))$ is positive. Its remainder in
absolute value is at most $2r(2r+r^2)/(1-r)^2$. The resulting
lower slope is $m=.010152114630$.

For each other split pair through 64, charge
$4|\Re(z_p(t)-z_p(-t))|+4r_p^2/(1-r_p)$. Add
$2/[64^4(1-65^{-6})]$ for the far tail and $2/99999$ for noise.
The total is bounded by $H=.000484780426$. Declare the sign
only if the absolute log difference exceeds $H$. Otherwise
abstain. The declaration must be correct and $2H<.096m$ ensures
a decision at or beyond that separation. We selected 753 by
minimizing the approximate ratio over indices 1 through 1145,
then bounded that choice in Arb. The quarter-period index 30
had $H/m$ above .184 for the same conservative calculation.

The sign test used its own two clean reports. It answered all
12 Picard branch views correctly and 47 of the 48 new products
correctly. One abstention, zero-based row 21, had a true split
of about .060033 and a log difference of .00035279047072.
No wrong sign occurred. The sign belongs to the supplied lift.
The pure odd magnitude is invariant under exchanging the lifts.

### Replay

**90404f64** locked the schedules and analytic bounds after seeing
the original Picard grades and before generating the fresh products.
**78018364** sealed [all transcripts and predictions](follow230.json)
before [scoring](measure230.json). The fresh sample uses the full
registration commit hash in [the lattice generator](lattice229.py).
The local character values are evaluated separately for grading.
This is reproducible sequencing, without a secret test set. Each
9.5 ppm pattern uses the signs of its design's inverse row for
$2+i$, in opposite directions. The sign experiment is separate.

Use [the Lab environment](REPLAY224.md) with Python 3.14, NumPy,
SciPy, Matplotlib, python-flint 0.9.0, Lean 4.35.0 and the pinned
FormalGen sources. Set managed disk Scratch before using the
single-worker launcher. From this directory run sequentially.

~~~sh
for job in picard230 even230 produce230 predict230 grade230 audit230 \
           clocks230 follow230 measure230 verify230 figure230
do
    bash ../compass_cpu.sh "$job.py" --check || exit 1
done
bash ../compass_cpu.sh -m unittest test_230 test_229
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

[FormalGen and Lean](verify230.json) check [ten lemmas](PicardLaw.lean)
and 392 integer comparisons, including the original grades, projected
bounds, sign margins and per-coordinate maxima. [Python](verify230.py)
extracts the endpoints and maxima and rebuilds the rounded recurrence.
The [tests](test_230.py) recompute all 2,700 supplemental estimates in
Arb with real quadratic denominators to within $10^{-10}$ of the
stored decimals. The spectral assumptions, analysis, interval operations,
continuity argument and numerical reconstruction lie outside Lean.

The next experiment should make the cost of reaching a position
explicit. A small timing error breaks exact returns, especially
for probes far from the origin under fractional calibration drift.
A useful test would lock a position tolerance and a maximum height
before choosing the sites.

carrier: catalytic_tape
geometry: periodic Gaussian prime factors and recoverability with limited range
tape-native loop: place the sites, bound omitted modes, collect sealed reports, estimate three weights or one sign, compare
repro: bash ../compass_cpu.sh verify230.py --check
hardware dependency: none
