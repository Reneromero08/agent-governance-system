# How many distinct angular magnitudes does the Compass need?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh certify233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

**The smallest number of distinct nonzero angular magnitudes is four**
for the three-weight problem below, at any allowed peak between 396
and 632 inclusive. If the instrument purchases complete conjugate pairs,
that costs eight individual readings. Three pairs fail even if a zero
reading is free, angles are chosen adaptively and computation is unlimited.
The [companion experiment](ANCHOR233.md) uses the odd differences for
a task that needs less information.

![Cost of three versus four pairs](PAIRS233.png)

### The experiment

Keep the [Gaussian model](HEIGHT231.md) at a single exact height $t=.05$,

$$Y_m=G\prod_p |1-x_pz_p+z_p^2|^{-1},\qquad
z_p=e^{-4im\arg p}|p|^{-6-it},\quad m\in\mathbb Z.$$

There is one arbitrary unknown common gain $G>0$. Each Gaussian prime
modulo units has an independent real weight in $[-2,2]$. Positive
reports satisfy $|Y_m-Z_m|\le10^{-5}Z_m$ individually. The target is
absolute error at most .03 on each of $d=x_{1+i}$, $a=x_{2+i}$,
$b=x_{2-i}$, in order. Index $n=4m$. The cost here counts distinct
positive values of $|n|$. The result is a worst-case guarantee for
deterministic readers. It does not settle six unpaired readings using
four or more magnitudes, other heights, or a prior restricted to
automorphic spectra. The lower argument also permits either sign of
this same height, since reversing both $n$ and $t$ leaves magnitudes fixed.

Neon proposed measuring both signs at three angles. Subtraction cancels
the gain, ramified weight and all even terms. Its apparent strength comes
from being able to suppress two interfering odd channels. The corresponding
even sums still have to distinguish the sum of the two desired weights
from interference. Noise and the remaining prime powers cost something
in **both** parts. Counting unknowns cannot decide feasibility.

### Why a different counterexample for each triple also rules out adaptation

Run the reader on the transcript $Z_m$ of the product with all weights
zero and gain one. The factors $1+z_p^2$ remain present. If it uses at
most three distinct nonzero magnitudes, pad those visited to any triple
among $1,\ldots,158$ in units of $m$. We only need alternatives that
match this path. Any such alternative makes the reader follow the same
path until it returns the same answer. The alternatives for two different
paths may be different.

Of $\binom{158}{3}=644956$ triples, $\binom{79}{3}=79079$ contain only
even $m$. The ramified response is constant on those indices and zero
index. Choose $d=\pm.030001$ and adjust the gain in each case to absorb
the change. The rest of the weights stay zero.

For the 565,877 other triples, the [search](cover233.py) proposed
[17,030 integer vectors](cover233.json). Each vector supplies two
worlds, with its split weights $x$ and $-x$ in millionths, all unspecified
split and inert weights zero. The weight at $2+i$ is $.030001$ in
one and $-.030001$ in the other. Their difference exceeds twice the
tolerance. Both weights with norm five have magnitude at most .05.
The other coordinates reach at most 2 in magnitude. We set $d$ and
$G$ separately in each world below.

Each vector has a seed triple. Include zero and both signs of the
three indices. Center the change in the log product separately on
even and odd indices, using the midpoint of the extremes of its
quadratic approximation. Keep these offsets fixed. A magnitude joins
the vector's set if *both* signs fit *both* worlds within **9.96 ppm**
in log units after centering. Zero must pass too. This one vector
then handles every triple inside its set. The largest set contained
73 magnitudes. The [independent checker](certify233.py) uses Python
integers and fractions, recomputes the sets, and strikes their triples
from a full list encoded by bitsets. [No triple remains](certify233.json).
The search used linear algebra and optimization as suggestions only.

### Why the counterexamples are real products

First, the two offsets are physically available in the measurement
model. Write $h(d,u)$ for the ramified log factor from
[the angular model](HEIGHT231.md), $r=1/8$, $u=\cos(\log(2)/40)$.
The function $K(d)=(h(d,u)-h(d,-u))/2$ satisfies $K(0)=0$.
Writing $F=(1-r^2)^2+4r^2u^2$, direct differentiation gives

$$K'(d)=\frac{r(1+r^2)u(F-r^2d^2)}
{(F+r^2d^2)^2-4r^2(1+r^2)^2u^2d^2}
\ \ge\ \frac{r(1+r^2)u(F-4r^2)}{(F+4r^2)^2}>.10277.$$

The denominator is a product of two positive squared magnitudes.
The largest desired correction in either parity is below .002841.
Its half difference with the other correction is consequently within
the range of $K$. Choose $d$ by continuity, then adjust $\log G$ for
the common offset. Subtracting the reference value $h(0,u)=h(0,-u)$
does not affect this construction.

Second, set $w=z/(1+z^2)$ for a split prime. Relative to weight zero,

$$-\log|1-xw|=x\Re w+\tfrac12 x^2\Re(w^2)+R,\qquad
 |R|\le\frac{v^3}{3(1-v)},\quad v=\frac{|x|r}{1-r^2},\quad r=|p|^{-6}.$$

This follows by summing the absolute log series after the second term.
For $Q=a^2+b^2$ the angle uses $(a+ib)^{4m}/Q^{2m}$ exactly and the
phase $\log Q/40$. The checker reduces the logarithm to terms
$2\sum_{j=1,3,\ldots,59} t^j/j$, $0\le t\le1/3$, with tail at most
$2(1/3)^{61}/[61(1-1/9)]$ per term of the log decomposition. It rounds
the phase and its trigonometric functions to $10^{-21}$, taking the
cosine through degree 20 and sine through 21 for phase below .15.
An independent [complex ball evaluation](horizon233.py) compares every
stored linear and quadratic coefficient with the direct formula at
192 bits. All 12,046 site and prime combinations have both errors below
$0.500\cdot10^{-15}$. The checker pays $2\cdot10^{-15}$ on each.

Summing coefficient allowances and cubic tails gives less than
$5.920\cdot10^{-10}$. For total log error $L$ use
$|Y/Z-1|\le L/(1-L)$. The worst permitted price for these witnesses is
below 9.961 ppm. The two admissible reports can therefore equal the same
reference exactly. No averaging of repeated measurements is assumed.

### Four pairs are sufficient

Alice takes $n=\pm68,\pm196,\pm240,\pm396$. The [integer filter](instrument233.json)
is balanced separately in each parity. Use the
[previous recovery algorithm](BAND232.md#a-reader-that-works-on-the-full-product)
for twelve iterations and invert the residual half difference at
$m=-60,17$. The [full upper check](bound232.py) retains 1,594 split
pairs in a square of radius 152, bounds the rest by an infinite tail,
and charges $\|q\|_1/99999$ for noise. The largest nonrecursive
costs are .018442 for noise and .009436 for other fundamentals, rounded
up. The correction has Lipschitz bound below .000928. Final errors
are below .027972 per split weight and .009612 for $1+i$. The search
selected these angles on the model. No optimality for the peak 396
is claimed.

The previous [eight readings](TRADE232.md) reached 632. On the
[registered fresh panel](ANCHOR_PLAN233.md), the four new pairs passed
**144/144** coordinates across the clean and four perturbation trials.
The largest observed error was .021986 rounded up. On the six existing
Picard levels each orientation passed 18/18, conditional on the
[reference assumptions](PICARD230.md). The two orientations are repeated
views. The [companion report](ANCHOR233.md#replay) gives the replay and
the separate scope of the Lean checks.

carrier: catalytic_tape
geometry: signed angular pairs, a common trajectory and parity-dependent offsets
tape-native loop: hold the zero-weight transcript fixed, cover every visited triple, then recover three coefficients from four pairs
repro: bash ../compass_cpu.sh certify233.py --check
hardware dependency: none
