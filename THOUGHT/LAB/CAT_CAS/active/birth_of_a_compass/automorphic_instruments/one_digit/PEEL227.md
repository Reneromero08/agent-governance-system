# Four small primes explain much of the clean error at 127

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compare227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**All seven reconstructed Maass waves passed the registered test.**
The largest absolute error at 127 fell from .00286380 to .00000818,
about 350 times smaller. A separate comparison allowing half a unit in
the sixth decimal still gives a factor above 314. All 266 estimates
were within .03 both before and after the correction. No additional
reading was purchased.

![Effect of four-prime subtraction on seven anonymous forms](PEEL227.png)

## The experiment

[Plan](PEEL_PLAN227.md) and [observer](peel227.py) were committed
at `a09e688f` before making the wave packets. These are the seven odd
level-one forms of the original Lab panel. The grids and intervention
were new to these forms. The forms themselves were already known.

1. Start each [wave calculation](WAVES227.md) with a published
   spectral parameter, level, parity and normalization. Recover 455
   Fourier coefficients through modular symmetry. Compute the
   completed function via a contour integral and reflection. This
   uses no table of Fourier coefficients and no Euler product.
2. Give the observer only the log of $|L(1.4+it)/L(2.5)|$ at
   $t=2\pi j/132$, $j=0,\ldots,31677$, rounded in units of
   $10^{-14}$. There are 221,746 readings across seven anonymous
   packets. The [projection](SHARED_LOG.md) gives 38 estimates.
3. Freeze the estimates for 2, 3, 5 and 7. For each of them write
   $z=q^{-1.4-it}$ and subtract
   $-\log|1-\widehat a_q z+z^2|-\widehat a_q\Re z$ from the log
   readings. This removes all higher harmonics but retains the
   fundamental. Repeat the projection for the other 34 primes.
4. Seal the packets, [predictions](peel227.json) and comparison
   procedure at `546fdb7d`. Open the
   [LMFDB release](https://zenodo.org/records/15490636) and the
   [higher precision archive](https://www2.math.uu.se/~ast10761/emaass/emaass.html)
   for grading. The first reader omitted the final .1 in the LMFDB
   labels and stopped before extraction. Restoring that suffix
   matched the already pinned row hashes. The observer, packet
   bytes, targets and scoring rules stayed fixed.

The [two tables](references227.json) agree within .0000005 on all
266 targets. The independent six-place comparison uses that allowance
on both sides of each primary inequality. The fine table shares a
source with the input parameter. The 350 ratio uses that finer table.
The producer assumes each parameter is within $10^{-180}$ of a
normalized eigenform. The separate [49 direct integrations](mellin227.json)
agree to $1.5\cdot10^{-14}$ at selected low heights. These are
numerical waves of a mathematical model, with no measurement of a
physical black hole.

## What was responsible?

| Intervention | Peak absolute error at 127 | Gain over raw |
|---|---:|---:|
| None | .002863796 | 1 |
| Only $125=5^3$ | .002838954 | 1.01 |
| Only $128=2^7$ | .000028326 | 101.1 |
| All higher powers of 2, 3, 5 and 7 | .000008182 | 350.0 |

The old [80.6 result](SHARED_LOG.md) used just the 128 correction
on 34 simulated products. **101.1 is the directly comparable gain.**
The four-prime rule improved every clean estimate at 127 relative to
raw. In two forms it did less well than removing 128 alone.
The original target required a tenfold peak reduction, six individual
wins and all 266 corrected estimates within .03. All three passed.

Across the whole grid the peak fell **15.3 times** to .00018716
at 109. At a $10^{-9}$ threshold there were 55 improvements,
23 regressions and 188 ties including the frozen small primes. The
largest clean regression was $8.46\cdot10^{-8}$ at 131.
[Full comparison](compare227.json)

| Grid and scenario | Raw peak at 127 | Corrected peak at 127 | Improved at 127 | Misses across 266 after correction |
|---|---:|---:|---:|---:|
| 31,678 clean | .002864 | .00000818 | 7/7 | 0 |
| 31,678 with bias A | .014089 | .011233 | 4/7 | 0 |
| 31,678 with bias B | .013989 | .011231 | 3/7 | 0 |
| First 7,918 clean | .431419 | .021868 | 6/7 | 62 |

The two 9.999 ppm perturbations are opposite in sign and aligned
with the 127 cosine. They reverse the direction of the individual
effect in all seven forms. Interference can fortuitously cancel
measurement error. Removing it can expose an error that was already
there. The scenarios reuse the same forms. They are not independent
trials.

## Changing the filter changes which neighbors matter

| Target | Full grid, raw to corrected peak | Short prefix, raw to corrected peak |
|---|---:|---:|
| 17 | 3.78e−10 → 2.34e−11 | 9.34e−6 → 9.21e−7 |
| 31 | 1.36e−6 → 3.17e−8 | .003375 → .000128 |
| 79 | 1.05e−8 → 1.05e−8 | .031416 → .000116 |
| 83 | 3.64e−8 → 3.63e−8 | .039053 → .000130 |
| 127 | .002864 → .00000818 | .431419 → .021868 |

The full filter nearly nulls 81 at 79 and 83 because
$80\log(81/p)$ is about 2.0001 and −1.9513. With the shorter
prefix those numbers become .5000 and −.4878. The correction now
helps all 14 estimates across these two primes. Even a geometrically
close neighbor can fall where the chosen instrument barely responds.

## What the observer can predict

The [new interval test](GATE227.md) can certify a strict improvement
when the shift exceeds twice the corrected error bound. This
post hoc test fires at all seven clean 127s and none under the
two bias patterns. The refined 10 ppm upper bound for the whole
grid is .015922 under the [Euler-product assumptions](SHARED_LOG.md).

A [second diagnosis](neighbors227.py) selected after grading
estimates the remaining leakage from other prime fundamentals.
At 109, subtracting just the term predicted by the fitted 107
lowers the peak from .00018716 to $2.12\cdot10^{-7}$. One
simultaneous pass over the other 37 fundamentals at every target
leaves a clean maximum of $3.40\cdot10^{-8}$ or less. The biased
maximum stays near .011225. These [exploratory figures](neighbors227.json)
need a new blind comparison. The six-place release cannot resolve
that tiny clean residual.

## Reproduction

Use the [CPU launcher](../compass_cpu.sh) with a writable managed
disk Scratch payload and python-flint 0.9.0 on the Python path,
along with the existing [Lab software](REPLAY224.md), Lean 4.35.0
and PARI/GP 2.17.3. The commands read only committed data.
The optional source check uses the original seven archive files and
three pinned ranges described in [inputs.py](../inputs.py).

```sh
bash ../compass_cpu.sh wave227.py --check
bash ../compass_cpu.sh peel227.py --check
bash ../compass_cpu.sh compare227.py --check
bash ../compass_cpu.sh audit227.py --check
bash ../compass_cpu.sh mellin227.py --check
bash ../compass_cpu.sh verify227.py --check
bash ../compass_cpu.sh neighbors227.py --check
bash ../compass_cpu.sh figure227.py --check
bash ../compass_cpu.sh -m unittest test_227
```

carrier: catalytic_tape
geometry: prime-power harmonics, neighboring primes and noise on a fixed log grid
tape-native loop: reconstruct, hide, estimate, remove harmonics, seal, compare
repro: bash ../compass_cpu.sh compare227.py --check
hardware dependency: none
