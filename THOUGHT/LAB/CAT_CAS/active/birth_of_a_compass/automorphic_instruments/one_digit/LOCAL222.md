# Why a wider range at 41 can give more reliable information

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh liberty222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**On packet 12 the Compass put the weight at 41 between .23534
and .24262. Both numerical references put it near .22406.**
The midpoint was close enough to pass the .03 accuracy test.
The interval excluded the answer. Adding a free weight at 43
widened the range to [.21637, .26101], included both answers
and preserved the .03 worst-case precision. This happened even
though the readings allow **every** value from −2 to 2 at 43.

## What the local reader receives

In this experiment the location is supplied. The [blind
search](BAND222.md) has to discover it. Each packet supplies eleven
rounded Hecke weights through 31. The local reader tests the
first catalogue location and six nearby locations. Each trial
has five reflection equations. A prime gets one coefficient
shared across the five equations. We minimize the largest
absolute residual with each unknown in $[-2,2]$. The fixed
test requires a residual strictly below $5\times10^{-6}$.
Calculations below use the recorded numerical rows as rationals.
The two catalogue grids provide comparison values.

### Which coordinates distinguish the location?

A win requires a strictly smaller residual at the supplied
location than at **both** displaced trials. Each column of
wins is out of 36. The final column counts accepted rivals,
out of 72 at each displacement, in the same order.

| Free prime weights | Centers accepted | Wins at .0001 | Wins at .00001 | Wins at .000001 | Rivals accepted |
|---|---:|---:|---:|---:|---|
| 37 | 0 | 1 | 0 | 0 | 0, 0, 0 |
| 41 | 0 | 0 | 0 | 0 | 0, 0, 0 |
| 37 and 43 | 0 | 1 | 0 | 0 | 0, 0, 0 |
| 37 and 41 | 36 | 36 | 36 | 19 | 0, 29, 72 |
| 37, 41 and 43 | 36 | 36 | 36 | 22 | 0, 32, 72 |

All [five budgets](t222_gauge.json) had identical win counts
under the relative score. The single-row lower bounds won
zero times. Removing 41 from the pair reversed 35 rankings
at .0001 and changed acceptance at every center. The
[registered local predictions](TRANSFER222.md) passed. The
same cutoff admits every rival at .000001. Any claim about
distinguishability must specify the resolution.

### Can the reader choose an error allowance?

For 37 and 41, a joint pass requires **both** reference pairs
to satisfy all five equations within the strict allowance,
neither rival at .0001 to pass, and the projection onto 41
to have width at most .06. A width of .06 lets one midpoint
cover every feasible value to within .03. The [cutoff law](CUTOFF_LAW222.md)
gives the full interval of successful allowances as

$$
                        e_0 < e \le \min(d,t).
$$

Here $e_0$ is the error needed to include the reference pairs,
$d$ the better rival's best residual, and $t$ the last allowance
before the projection becomes too wide. The reader can compute
$d$ and $t$ before seeing the references. Choosing the right
endpoint preserves every possible joint pass in this model.
The reader cannot tell from that endpoint alone whether the
interval is empty.

![Cutoff compatibility and success by selection rule](BAND222.png)

The [historical cases](t222_archive.json) span 203 states in
208–220. All 203 passed $e_0<d$. Only 91 had a usable cutoff
after imposing precision. The original constant worked nine
times. Optimizing one shared constant over those states gave
31, at about $1.320176\times10^{-6}$.

The [predictions](t222_adaptive.json) on 222–224 were sealed
before [local grading](t222_observer.json). Every rule emitted
a narrow range and an accurate midpoint on all 36 packets.

| Rule | Midpoint within .03 | Both 41 values in projection | Joint passes |
|---|---:|---:|---:|
| Original constant | 36 | 14 | 7 |
| Constant trained on 203 earlier cases | 36 | 2 | 1 |
| Largest permissible per packet | 36 | 34 | 32 |

The [forecast of an improvement from training](WINDOW222.md)
failed. The [forecast that one third to two thirds of cases
would admit any cutoff](CUTOFF222.md) also failed. In fact
[32 of 36](t222_cutoff.json) did. On packets 12, 16, 32 and
33 the closer rival fit better than the reference pairs at
the center. The location condition alone ruled out success.
No shared cutoff could cover the panel. At the original
constant the [median width](t222_local.json) at 41 was
.0090803 and the maximum was .0148044. A small width tells
us how tightly the equations constrain a value under their
assumptions. It cannot establish those assumptions.

## The missing coefficient

After those outcomes, we [specified](THIRD222.md) a diagnosis.
Keep the original constant and give 43 one shared coefficient.
The [three-coordinate projections](t222_third.json) produced
36 joint passes, including all four impossible cases. The
worst residual on either catalogue triple was .000001498
or less. The best rival had residual above .00001341. The
width at 41 rose to a median .045321, ranging from .044501
to .048490. All 36 midpoints remained accurate. At 43 the
optimizer itself succeeded only three times and the midpoint
of the range, zero, succeeded zero times.

Packet 12 is catalogue entry 25 at $r\simeq223.416069$.
With 43 omitted, the actual pairs required an allowance
above .00003346 and excluding the rivals required at most
.00001837. The five readings can be fit with either of
these two triples once 43 is allowed. The displayed values
are rounded. The [strict witnesses](t222_liberty.json)
retain the exact rationals.

| Triple | Weight at 37 | Weight at 41 | Weight at 43 | Maximum residual, millionths |
|---|---:|---:|---:|---:|
| Lower endpoint at 43 | −1.69754565 | .25775300 | −2 | 2.049 |
| Upper endpoint at 43 | −1.69751228 | .22010245 | 2 | .342 |
| First catalogue grid | −1.69751646 | .22405673 | 1.57882564 | .084 |

Every intermediate point on the segment between the first
two triples fits. This works on **all 36 packets**. The
largest residual on the 72 endpoint witnesses was below
.000002626. [Lean](SharedFreedom.lean) verifies the rational
interpolation argument. Allowing the first two coordinates
to vary is essential. Freeze either reference pair on
packet 12 and the remaining possible values at 43 have a
closure of about [1.3463, 1.8193]. On 29 packets *both*
reference pairs excluded zero at 43. None of the conditioned
intervals was narrow enough to guarantee .03 at 43.

These two claims can coexist. For every allowed value at 43
there is **some** pair at 37 and 41 that fits. For a **given**
pair at 37 and 41 only a restricted set of values at 43
may fit. Dropping an unknown sets its contribution to zero.
Allowing it to vary preserves these dependencies. In a
projection of one coordinate they are invisible.

This diagnosis used the five local rows after opening the
results. The blind reader had access to a different set of
equations. The next [transfer](TRANSFER224.md) tests whether
the distinction holds on new states. The [audit](REPLAY222.md)
separates the proofs and numerical inputs.

carrier: catalytic_tape
geometry: a free projection at one prime can preserve a narrow and accurate interval at another
tape-native loop: borrow the supplied location and rounded inputs, restore them, test shared residuals and project
repro: bash ../compass_cpu.sh liberty222.py --check
hardware dependency: none
