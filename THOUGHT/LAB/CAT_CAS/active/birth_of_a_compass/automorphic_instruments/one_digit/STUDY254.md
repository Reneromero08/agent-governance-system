# Study 254. Which readings can five primes share?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**Prime 41 refuted the blind forecast.** The [Study 253 switch](PRECISION253.md)
bought enough precision for a worst-case guarantee on **35 of 76** levels.
It got both weights right on 66 realized trials. After grading, a new
filter with the same purchases covered all 76 under every allowed pilot
and final error. It still needs a prospective test.

![The original transfer and the cost of five targets](GUARD254.png)

**The transferable result so far is about reuse.** If one level's same
measurements feed several decoders, the joint depth is the maximum of
their required depths. On the five graded primes the exact extra-bit bill
falls from **79,820** for separate refinements to **26,095** for shared
refinements. This is the hindsight minimum for these fixed filters and
the stated packet model. The observer still quotes 30,700 to 35,305
extra bits. The price of the underlying information remains open.

## What was predicted

The [prospective contract](PLAN254.md) and code were frozen at
`f5a915813` before taking pilots. There were no new spectral bands.
All 76 numerical Picard levels are familiar. The target at $5+4i$ and
its conjugate had no prior grade. The observer saw one perturbed
anonymous packet at a time over standard input, with no level label,
clean packet, orientation, pilot class or answer. The observer process
has an audit guard against accidental file reads, not a security
sandbox.

| Stage | Local commit | Record or content hash |
|---|---|---|
| Protocol | `f5a915813` | [Observer](observer254.py) and [simulator](collect254.py) |
| 380 pilot decisions | `2e2bdd87d` | `080e695c72cac21678d3d9358bb226edd2b42eef79e00f99d4125b322bdc63a3` |
| Ordered forecasts | `5a3727297` | `360dc0a5a8a9e9bfe358521a27bcfe2e821ab89493ea21d84412c5e4f769dcd4` |
| Independent companion | `14f6a7b4a` | [Even IDs](cosine254_0.json) and [odd IDs](cosine254_1.json), both from even-sector equations |
| Initial verdict | `b88723934` | [All 16 comparisons](grades254.json) |
| Revised design | `41a63e1b0` | [Synthetic selection](guard254.json) before running the repair |
| Replay | `7ab609a24` | [Same samples](replay254.json) and [model obstruction](product254.json) |

A level supplies 1,535 centered log magnitudes at angular order 64, real
parameter 4 and half steps from 0 to 767. The source is the finite odd
sum through radius 68. A single common gain cancels. Each raw log value
may move by 9.5 ppm before centering. When the selected depth $b$ is
zero the observer reuses the pilot. Otherwise it buys 1,535 fresh values
under the smaller cap $9.5/2^b$ ppm for $1535b$ extra bits. Each trial
and policy is charged separately. The simulation signs are deterministic.
Guarantees require no probabilistic independence. No abstentions occurred.
The four-bit depth code for 0 to 11 or abstention would cost 304 bits
for one decision per level if transmitted over a fixed-width channel.
No such channel was used. Processing, storage, absolute baseline
precision and independent grading are outside the extra-bit objective.

The new implementation reproduced all 380 previous decisions at 37.
The primary policy still prices the original local projection and uses
the full 154-ratio projection for readout. It keeps the pilot if its
.030 quote is zero, otherwise buys the .018 conservative quote over
compatible centers. [Both price models](prices254.json) were crossed
with both filters and four policies. The primary arm is
`local.switch.full`. The raw and .018 local-radius alternatives,
the transported .018 policy and the switch are all in the record.

## Why the failure matters

| Policy and filter on random pilot | Realized | Guaranteed | Extra bits |
|---|---:|---:|---:|
| Switch, local readout | 11 | 8 | 18,420 |
| Switch, full readout, primary | 66 | 35 | 18,420 |
| Switch priced and read with full filter | 66 | 35 | 18,420 |
| Conservative price and readout with full filter | 66 | 62 | 133,545 |
| Original switch, revised readout after grading | 76 | 76 | 18,420 |

The primary arm used 122,800 readings. The conservative comparison
used 233,320. The earlier 43 and later 33 levels contributed 38 and
28 realized successes, with 25 and 10 guaranteed. Reversing the
primary prediction passed on level 29 alone. Shifting by one level
passed nowhere. All four stress pilots gave 35 guarantees with 62
to 67 realized passes. Control runs do not add observations to the
primary decision.

A guarantee requires an outer interval within .03 of both endpoints of
each reference interval. The [coupled error check](cube254.py) uses
the intersection of two outer enclosures and signs an actual shared
input disturbance to refute an insufficient tier. The [grader](grade254.py)
bounds all possible prices from the pilot and also distinguishes an
online failure from a rejected full-cube guarantee. Of the 41 failures,
37 depth-zero disturbances select reuse **on that very packet**. Four
positive-depth attacks follow a recorded pilot. Thus the failures are
reachable under the policy. Zero perturbation alone defeats nine
levels at every depth of the full filter. The worst clean endpoint
error was .2446221 on level 57.

### A missing frequency check

Both estimated weights moved together on the nine clean failures.
At 41, the 154-ratio fit suppressed modeled leakage but acquired a
strong response outside its design interval. On a logarithmic test grid
of 1,537 ratios from 64 to 1,024 the peak response was .253063 near
65.99. The [revised selector](guard254.py) compares Kaiser tapers,
extra nuisance columns and truncated singular-value ranks. It minimizes

$$9.5\cdot10^{-6}\lVert w\rVert_1+2\lVert M^Tw-e_p\rVert_1+
64\max_{r\in\mathrm{grid}}|w^TC_r|/r^2,$$

where $C_{jr}=\cos(j\log r/4)$ and $M_{jr}=C_{jr}/r^2$.
The factors 2 and 64 are design penalties. They are **not** an
established bound on the actual log series. The 1,537 test ratios
are synthetic response probes and use no spectral data.

The selected order-8 Kaiser taper, extra columns through 96 and
rank 193 reduced the peak to .0000310. It accepted a nonzero modeled
response error of .000460 in exchange. The sum row's noise radius
fell from .029381 to .021429. Only that row changed. [The replay](replay254.py)
checked each measurement hash and kept the clean pair difference
within two ticks. The worst clean error fell to .003410. All 380
trials passed with all original switch purchases. The pilot envelopes
and final-error certificates extend this to every admissible pilot
and final disturbance. The reverse ordering also passes at .03 on
levels 29 and 67. A level shift passes nowhere. Resolution of the
numbers does not always resolve their identity.

## Joint price and the cost of one missing bit

| Level | 13 | 17 | 29 | 37 | 41 | Joint depth | Quoted range |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 2 | 2 | 0 | 2 | 2 | 3 |
| 26 | 2 | 1 | 2 | 0 | 0 | 2 | 3 |
| 43 | 2 | 1 | 0 | 1 | 0 | 2 | 2 |
| 48 | 2 | 4 | 2 | 3 | 3 | 4 | 4–5 |
| 57 | 0 | 3 | 4 | 5 | 2 | 5 | 5–6 |
| 68 | 2 | 1 | 1 | 2 | 1 | 2 | 3 |
| 71 | 0 | 0 | 0 | 0 | 0 | 0 | 0–1 |
| Other 69 combined | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Sum** | **10** | **12** | **11** | **11** | **8** | **17** | **20–23** |

[The cross-target check](joint254.json) applies one design menu to
all five graded targets. The same packet, common gain and perturbation
budget apply to every target. Above the maximum of their minimum
depths every target is safe, by nesting. At any lower depth at least
one target has a concrete failure. There is no requirement that all
targets fail on the same disturbance. This proves the joint minimum
under uniform precision per packet for the chosen readers. At that
minimum, 76 pilots and six fresh packets cost 125,870 readings.
The quotation range includes a possible seventh refinement, hence
125,870 to 127,405 readings. The endpoints are outer bounds.

At 41 the random pilot picked exactly the four levels needing extra
precision and overpaid one bit per reading on each. Dropping one bit
from every positive joint quote fails already at level 43. Its
quote is always two and the prime-13 attack breaks depth one.

Two original single-target brackets remained open, at 29 on level 2
and 13 on level 48. [Two independent recalculations](edges254.json)
kept the original intervals and intersected them with tighter product
estimates. Both prices resolved to two, with lower-tier witnesses
above .03099 and .05835 respectively. The joint minimum was already
exact. The separate prices now sum to 52, so sharing saves **67.3%**
of the extra precision bits. This compares five separately refined
packets with one shared packet. It is not a comparison of all
possible estimators.

## Independent checks

The even reference uses the same numerical centers but a separate
[192-bit Arb inversion](cosine254.py) carrying residual, truncation
and spectral uncertainty. In the convention $a>b$ for the two
norm-five weights, put $m=(a+b)/2$, $s=(u+v)/2$ at the target and
$h=\sqrt{1+k-m^2}$ from the anchor square. The product directions
reduce to $(13,6)$ and $(14,3)$. Their coefficients $t,v'$ must sum
to $2ms$. The estimates of half the signed difference are
$(t-ms)/h$, $(ms-v')/h$ and $(t-v')/(2h)$. All three enclosures and
their intersection are retained. The maximum weight interval width
is below .000141. The model assumes the archived centers, spectral
uncertainty and coefficient bounds used in [Study 252](TRANSFER252.md).
It does not independently establish existence of these lifts.

[The other half of this study](LIMITS254.md) derives matching lower
and upper bounds in explicit finite frequency models and shows how
one exact prime-product identity changes the result. It never reads
the archive's prime-53 or prime-61 answers.

The two [Complementary batches](delegate254.json) comprised three
independent designs and two adversarial reviews through OpenCode Go
DeepSeek v4.1 Flash. The strongest suggestions were the crossed
product and the dual optimization. We corrected an assumption about
ordering the target, a noise-unit mistake and objections about
centering and pilot reuse. [Lean](DualPrice.lean) checked 16
conditional lemmas. [FormalGen](verify254.py) checked two linked
receipts, four rational boundary calculations and the numerical
summaries. The independent scripts below replay the heavy arithmetic.
The two later marginal refinements have their own replay outside those
receipts. Neither the package nor the proofs certify physical black
holes, new eigenvalues or an infinite Euler product.

## Replay

From this directory use managed disk Scratch in TMPDIR, NumPy, SciPy,
matplotlib, python-flint 0.9.0 and Lean 4.35.0 as in Study 253. The
first pipeline must run with pipefail. The full cosine pass is slow.
All inputs and initial outcomes are in this Lab checkout.

~~~sh
set -eo pipefail
bash ../compass_cpu.sh collect254.py --pilots | bash ../compass_cpu.sh observer254.py --check
for name in collect cosine grade guard replay joint edges design minimax bounded product verify plot
do
    bash ../compass_cpu.sh "${name}254.py" --check
done
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits254 --strict --verify-lean
~~~

Next, test whether a pilot can reject a projection using synthetic
interference and exact product constraints before it sees a new
answer. Norm 53 on this same disk remains ungraded.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify254.py --check
hardware dependency: none
