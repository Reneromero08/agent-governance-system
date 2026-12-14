# Recovering 38 prime weights with 1,978 magnitude readings

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**All 190 estimates passed .03 on five new reconstructed Maass waves.**
The short observer reads 1,978 of the 31,678 sites per wave, estimating
nine additional prime weights to keep them from distorting the targets.
All 190 also passed in each of two adversarial runs. A [separate bound](BOUND228.md)
covers arbitrary 10 ppm measurement errors in the specified Euler-product
class. It applies without knowing which of the five states generated
the readings.

The observation count is the amount delivered to the estimator.
The producer generated all 31,678 readings per form for comparison.
This test uses computed data for the [near-singularity model](https://arxiv.org/abs/2502.02661).
It does not observe a black hole. The [other papers](PAPERS228.md)
suggested a sharper count of omitted frequencies and a separate
[Gaussian-prime experiment](SPLIT228.md).

### What was fixed before grading

1. [Primary protocol](PLAN228.md) at **de5ed826**. Choose the next
   five odd forms, IDs 11, 13, 14, 16 and 17. Predict the performance
   of the previous neighbor correction and a new simultaneous fit.
2. [Supplement](BIAS_PLAN228.md) at **75368f06**. After checking
   conditioning on the first seed, lock the noise, drift, higher
   harmonic and window comparisons before producing the grids.
3. **0a8b7baa** seals all 158,390 readings in seed order, the
   [primary predictions](joint228.json) and [supplement](bias228.json).
   File indices 0 through 4 follow the five IDs above. Generate the
   [Hecke grades](hecke228.json) after sealing, then cross-check
   [the published six-place coefficients](public228.json).
   The files were available locally throughout. Git shows the recorded
   order. This is procedural separation without independent attestation.

The producer refines a six-place spectral seed using modular equations.
The observer sees the log magnitudes alone. A second modular solve at a
different height grades by Hecke translates. Both calculations assume
a genuine form in the seed interval and share the collocation library.
[Construction, rounding checks and limitations](WAVES228.md)

### What transferred to new waves

| Readings per form | Observer | Largest absolute error, rounded up | Misses out of 190 |
|---:|---|---:|---:|
| 31,678 | Direct projection | .002085 | 0 |
| 31,678 | Remove overtones of 2, 3, 5, 7 | .00015568 | 0 |
| 31,678 | Then subtract other fitted fundamentals once | $3.255\cdot10^{-8}$ | 0 |
| 31,678 | Joint fit and five updates | $3.215\cdot10^{-12}$ | 0 |
| 7,918 | Four-prime correction | .844660 | 47 |
| 7,918 | Then apply the old full-grid subtraction unchanged | .844660 | 47 |
| 7,918 | Joint fit and five updates | $4.623\cdot10^{-9}$ | 0 |
| 1,978 | Linear joint fit alone | .378289 | 46 |
| 1,978 | Joint fit and five updates | .000018248 | 0 |
| 1,978 | Same, +9.999 ppm aligned to the 149 inverse row | .02231909 | 0 |
| 1,978 | Same, opposite sign | .02231951 | 0 |

[All scores](score228.json) include the comparison radius in the
primary tests. The [one-pass rule](neighbors227.py) reduced the
full-grid peak after four-prime correction by at least **4,783 times**.
The highest remaining error was at 113. Both the 500-fold prediction
and the tighter $3.4\cdot10^{-8}$ target held. There were 173 clear
improvements, four regressions and 13 unresolved comparisons. The
tiny full-grid numbers measure agreement with the stated comparison,
including rounding the predictions to 12 decimal places. Public
six-place data alone could not establish them.

### Why spacing and the nine extra frequencies mattered

The short grid uses every second site from index 0 through 3,954.
It reaches twice as far in height as 1,978 consecutive readings.
[Matched-count controls](controls228.json) after grading used
a direct matrix assembled from the sampled cosines.

| Same 1,978 reports | Consecutive | Every second site |
|---|---:|---:|
| Misses after four-prime correction | 137 | 97 |
| Misses fitting only through 163, five updates | 47 | 19 |
| Misses fitting through 211, linear only | 142 | 46 |
| Misses fitting through 211, five updates | 53 | 0 |
| Response matrix condition number | 6,587,791 | 231 |

The second grid fits overlapping frequencies more stably. Omitting
the nine primes beyond the last target leaves their signal available
to masquerade as the weights we seek. The [uniform analysis](BOUND228.md)
bounds the remaining tail and charges each disturbance once through
the full inverse. At 10 ppm the largest bound fell from .026195 to
.022456 after counting prime powers. A constructed failure at
13.45 ppm brackets the limit for this observer with the guarantee
at 13.37 ppm. These refinements followed the registered runs.

### How far did harmonic removal generalize?

| Prime | Peak reduction with four small primes on the full grid |
|---:|---:|
| 31 | 53.45× |
| 47 | 208.88× |
| 53 | 2.36× |
| 79 | 1.00001× |
| 83 | 1.00286× |
| 127 | 419.46× |
| 163 | 0.99987× |

At 127 the peak fell from .00208403 to .00000496831.
Extending the subtraction to all 38 primes brought it to .00000496752.
The largest predicted contribution of $11^2$ was only
$1.14\cdot10^{-9}$ compared with .00211 for $2^7$.
The $1/k$ in the logarithm is one part of the amplitude. The roots,
the decay factor and the window response also matter. On the
full grid the four-prime correction slightly worsened the peak at 163.

| Window | 2,000 consecutive | 8,000 consecutive | 31,678 consecutive |
|---|---:|---:|---:|
| Uniform | 2.8281 | .18811 | .036142 |
| Hann | .73009 | .005707 | .00003673 |
| Blackman–Harris | 1.1911 | .000397 | .00000826 |

Entries give the peak at 127 after four-prime correction, rounded
up. No window abstained. The original sixfold convolution at 31,678
gave .00000497. A better window helped at 8,000 but none of these
simple corrections achieved .03 at 2,000.

### A peak can improve while one answer gets worse

![The two signs retain a peak gain despite individual losses](CROSSOVER228.png)

If the raw signed error is $e$ and the subtraction is $C$, the
estimate improves exactly when $C(2e-C)>0$. Thus $e=C/2$ is a
tie for nonzero $C$. If the only raw errors were interference $C$
and opposite bias $B$, reversal would occur at $|B|=|C|/2$.
In this experiment the estimated correction also changes with the bias.

At 127 the [interval calculation](crossover228.json) brackets
the first reversal for form 11 between .0338267 and .0338268 ppm.
In the earlier seven forms it was form 6 between .1748758 and
.1748759 ppm. The 0.01 ppm prediction passed for every new form
in both directions. At 10 ppm each form benefits for one sign only.
The peak gains at that endpoint were 1.15× and 1.19×. Against the
Hecke comparison the earlier clean allowance .000014932 accepts
5/5 clean estimates and flags 10/10 biased estimates. It detects a
disagreement with the clean model without identifying a faulty channel.

**Why the continuous check works.** Write $u$ for signed relative
bias, $|u|\le T=10^{-5}$. Let $s_q,d_q$ be the raw projection of
the 127 sign vector and the all-ones vector at $q$. Each projection
changes by $-s_q\operatorname{atanh}u-d_q\log(1-u^2)/2$.
Its absolute derivative is at most
$B_q=(|s_q|+T|d_q|)/(1-T^2)$. The four fitted small weights stay
below 2.1 in magnitude, so their local roots have magnitude below
1.4. Summing the [power difference bound](BOUND228.md) for $k\ge2$
gives a Lipschitz bound for the correction

$$L=2\cdot127^{7/5}\sum_{q=2,3,5,7}
 B_q q^{-7/5}\left((1-1.4q^{-7/5})^{-2}-1\right).$$

[Crossover replay](crossover228.py) uses 128 harmonics per small prime
and encloses the remaining contribution below $10^{-31}$.
It checks $|C(0)|>LT$ and $2(s_{127}-T|d_{127}|)>L$. The correction
keeps its sign and $2e-C$ decreases strictly. Bisection therefore
finds a unique reversal on the adverse side. For a panel, the
displacement $g$ at 127 is common. Each corrected error is bounded
by $|g|+\max_i |e_i(0)-C_i(0)|+LT$. A raw endpoint with the same
sign as $g$ beats that bound in magnitude by at least .001696
on the five and .002740 on the seven. The peak never reverses
anywhere in this bias family. This result concerns the sealed
transcripts and the chosen sign vector.

### Reproduce

Use the [Lab environment](REPLAY224.md), python-flint 0.9.0,
Lean 4.35.0, current FormalGen, and writable managed disk Scratch.
Run sequentially from this directory. The optional original archive
check uses the three byte ranges in [inputs](../inputs.json) and
the extraction option in [the grader](score228.py). The commands
below need only the committed inputs and software.

~~~sh
for job in wave228 joint228 bias228 hecke228 score228 bound228 crossover228 \
           controls228 audit228 drift228 tail228 figure228 verify228 \
           split228 split_fault228 split_figure228
do
    bash ../compass_cpu.sh "$job.py" --check || exit 1
done
bash ../compass_cpu.sh -m unittest test_228
~~~

[FormalGen](verify228.json) checked the algebraic laws and 726
exact comparisons. [Ball replay](audit228.json) checks each saved
joint and linear estimate to within $2.362\cdot10^{-12}$. The
empirical grades compare the actual saved estimates. The
uniform bound is for the mathematical estimator.

carrier: catalytic_tape
geometry: joint frequency estimation, predictable overtones and adversarial magnitude errors
tape-native loop: estimate the coupled coordinates, seal forecasts, compare via Hecke operators, challenge the bound
repro: bash ../compass_cpu.sh verify228.py --check
hardware dependency: none
