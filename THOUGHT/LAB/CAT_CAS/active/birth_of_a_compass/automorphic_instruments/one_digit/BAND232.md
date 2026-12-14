# The minimum angular index depends on the question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

**At height .029, the minimum possible peak angular index is 92.**
An adaptive observer with access through 88 can receive the same answers
from two worlds whose weights differ by .0600002. A fixed list of 30
readings reaching 92 recovers all three ordered weights within .03 for
the entire class. This remains true for every height budget from .029
through .0295. Seven other intervals have matching bounds.

![Eight exact angular intervals and a search at three fixed counts](BAND232.png)

The [small-count follow-up](TRADE232.md) asks how the result changes
if only four, six or eight readings are available. The [orientation
control](#what-if-the-labels-run-backwards) connects this result to the
question of what transfers between observers.

### The problem the bounds solve

Use the [height model](HEIGHT231.md), a free product over Gaussian
primes modulo units with independent real weights $x_p\in[-2,2]$. Write

$$Y(n,t)=G\prod_p |1-x_p z_p+z_p^2|^{-1},
\qquad z_p=e^{-in\arg p}|p|^{-6-it},\qquad n=4m,\quad m\in\mathbb Z.$$

Here $G>0$ is a common unknown gain. Each positive report $Z$ satisfies
$|Y-Z|\le10^{-5} Z$ independently in the worst-case sense. The associated
log error is at most $B=1/99999$. The angular labels and heights are exact.
The task asks for $d=x_{1+i}$, $a=x_{2+i}$ and $b=x_{2-i}$, each within .03.

Define $N(T)$ as the least peak $|n|$ of a finite deterministic procedure
that guarantees this task for every product and every allowed error,
with access to any $|t|\le T$. The observer may repeat a query, adapt,
or use different heights. The upper constructions each use a single
height, so they also work if an arbitrary gain depends on height alone.
Different arbitrary gains per angular index would destroy the guarantee.

The twist is the angular factor in [De Clerck, Hartnoll and Yang,
equations 87–91](https://arxiv.org/pdf/2507.08788#page=21).
The measurements are log magnitudes on a supplied branch at real
part six. The physical odd wave involves a combination of two branches.
The free-product lower examples need not be Hecke spectra. No direct
singularity observation enters the experiment.

### A finite angular range

In each row use the **left** endpoint for recovery. The lower construction
works through the **right** endpoint. Values of $N(T)$ are multiples
of four. The last column rounds the larger coordinate bound up. The
number of readings is a construction cost, with no optimality assertion.

| Allowed maximum height $T$ | Indistinguishable through absolute index | $N(T)$ | Readings used | Max error bound |
|---|---:|---:|---:|---:|
| .030300–.030800 | 68 | 72 | 33 | .029746 |
| .029000–.029500 | 88 | 92 | 30 | .029818 |
| .028300–.028500 | 108 | 112 | 34 | .029764 |
| .027700–.027800 | 128 | 132 | 40 | .029876 |
| .027200–.027300 | 148 | 152 | 43 | .029951 |
| .026930–.026950 | 196 | 200 | 52 | .029986 |
| .026750–.026800 | 216 | 220 | 50 | .029979 |
| .026445–.026448 | 392 | 396 | 68 | .029999 |
| .026000 | 892 | 896 to 1,372 | 110 | .029999 |

Only the displayed intervals have matching bounds. At .026000 there
is a gap. The original lower height obstruction is .025885, with a
four-query existence argument at .025912 using unbounded indices.
The exact critical height is still unknown. Interpolating a smooth
growth law through the selected cases would be speculative.

The search used two linear programs. One maximized a hidden change
in the split weights under linearized odd measurements. The other
minimized the projected price of noise, nuisance weights and selected
harmonics via the dual multipliers of a finite linear model. Neither
solver's optimality is required. The evidence consists of [explicit
rational filters and counterexamples](search232.json) checked by the
[nonlinear enclosure](bound232.py). Selection favored jumps in the
required index. The heights were chosen before the new panel, after
exploring model bounds.

### Lower bound for every adaptive observer

Keep gain and all unspecified factors identical. For each selected
split pair $p,\bar p$, assign weights $(y_p,-y_p)$ in one world and
$(-y_p,y_p)$ in the other. Set $y_{2+i}=.0300001$. The remaining
entries are the saved signed integers divided by $10^{12}$, in
[representative order](budget229.py) with positive imaginary part,
real part greater than one and square cutoff 36.

Let $r=|p|^{-6}$, $\phi=4m\arg p$, $\delta=t\log|p|$ and
$H_k(x)=2\cos(k\arccos(x/2))/k$. Factoring the quadratic into
two unit-root factors and expanding the log gives

$$ h(x,z)=-\log|1-xz+z^2|=\sum_{k\ge1}H_k(x)\Re(z^k). $$

The series converges absolutely since the shell with maximum coordinate
$j$ has at most $2j$ unit classes and $r\le j^{-6}$. In the half log
difference between worlds the even harmonics cancel. Up to an overall
sign the remainder is

$$ D_m(t)=2\sum_p\sum_{k\ {\rm odd}}
 H_k(y_p)r^k\sin(k\phi)\sin(k\delta). $$

Keep $H_1(y)=y$ and $H_3(y)=y^3/3-y$. Pay at most
$R=\sum_p 4r^5/[5(1-r^2)]$ for all higher terms. Let $W$ be the upper
height endpoint and $E$ bound the maximum absolute truncated sum at
$W$ across every permitted $m$. Signs of $m,t$ change only the sign
of the sum, and $m=0$ gives zero.

For $0\le v\le1$ and real $u$,

$$ |\sin(vu)-v\sin u| \le v(1-v^2)|u|^3/6. $$

Indeed $\sin x/x=\int_0^1\cos(sx)\,ds$ has derivative of magnitude
at most $|x|/3$. Integrate from $v|u|$ to $|u|$ and multiply by
$v|u|$. With $v=|t|/W$, sum the absolute coefficients times
$|kW\log\lvert p\rvert|^3/6$ over the retained harmonics, bounding each angular
sine by one. Call that number $C$. The [receipt](bound232.json)
checks $E\ge2C$ in each case. Consequently

$$ |D_m(t)|\le vE+v(1-v^2)C+R\le E+R. $$

The geometric mean of the two magnitudes is a valid common report
because $\exp(E+R)-1<10^{-5}$. The same reply rule works at every
allowed query. Identical histories force any deterministic adaptive
procedure to keep choosing identical queries in both worlds.
The two values of $a$ are more than .06 apart. No shared answer
satisfies the specification.

As a check, [direct evaluation](replay232.json) at $T=.029$ gives
a maximum below 9.770 ppm through 88 and more than 15.830 ppm at 92 for
these two worlds. This check uses the optimal common relative error
$\tanh |D|$, attained by the arithmetic mean. Distinguishing the one
pair at 92 alone would leave the general upper bound open.

### A reader that works on the full product

The saved row $q_m$ sums to zero over even $m$ and over odd $m$
separately. This removes gain, every real inert prime and the whole
ramified factor because its response depends only on parity.
Use $q$ to estimate $a$ and $q_{-m}$ to estimate $b$. Thus every
coefficient bound on the first row holds on the other by conjugation.

Start both estimates at zero. From each log report subtract
$h(\hat x,z)-\hat x\Re z$ for each fitted split weight. Multiply
the resulting vector by the two rows, clip to $[-2,2]$ and repeat
for twelve updates. Put $A_{p,k}=\sum_m q_m\Re z_p^k$.
The following terms bound one update.

* Noise costs $B\|q\|_1$. Charge imperfect normalization as
  $2|A_{2+i,1}-1|+2|A_{2-i,1}|$.
* Each other split prime costs at most $2|A_{p,k}|/k$ for harmonic
  $k$. The calculation projects every fundamental through the square
  cutoff $H$ in the receipt and harmonics two through four for real
  part at most 16. After harmonic $K$ the remaining cost per retained
  prime is at most $\|q\|_1 2r^{K+1}/[(K+1)(1-r)]$.
* Outside the square charge $\|q\|_1/[H^4(1-(H+1)^{-6})]$. This
  follows by summing $4j^{-5}$ with the geometric denominator
  bounded at the first omitted shell and using the integral from $H$.
* For the fitted pair $|H'_k(x)|\le k$ on $[-2,2]$. Use
  $|\sin(k\theta)|\le k|\sin\theta|$ and continuity at the endpoints.
  For each target sum $k|A_{p,k}|$ from 2 through 8 and add
  $\|q\|_1r^9(9-8r)/(1-r)^2$ for the rest. Call the combined sum $L$.

With all nonrecursive costs in $A$, clipping cannot increase the
error, so $e_0=2$ and $e_{j+1}\le A+Le_j$ bound both split weights.
Rounding every operation outward preserves the inequality.

For $d$, strip the fitted split factors from an even and an odd
reading and take the half difference. The [monotone contrast and
its derivative bound](HEIGHT231.md#upper-bound-from-four-target-phases)
apply at $r=1/8$ and $u=\cos(t\log 2/2)$. Besides noise and the far
tail, budget $|\Re z_i-\Re z_j|+r_p^2/(1-r_p)$ for each omitted
retained split prime. Errors in the two fitted weights contribute
at most $2r_5 e_{12}/(1-r_5)^2$, with $r_5=1/125$. Divide by
the lower slope after clipping the contrast to its possible range.
This completes the upper bound. It holds for the entire height
budget interval since larger budgets retain the left endpoint.

### Fresh forecasts and six known modes

[The plan](BAND_PLAN232.md), including bounds and code, was committed
at **78592769** before measurement. **e7aa7c64** sealed the
[readings](panel232.json) and [forecasts](blind232.json) before
[grading](grade232.json). The 48 new products have angular powers
388 through 576 by fours. The public registration hash selects the
remaining character parameters. This is procedural separation.
The producer uses lattice sums, the grader evaluates local characters
directly, and a regression test compares all fresh logs against
a third calculation by prime factors.

For each design we tested a clean reading and ±9.5 ppm along the
sign pattern of each filter separately. Each target had to pass
all five conditions. The worst errors below are rounded up.

| Peak index | Fresh hits | Fresh worst | Picard primary | Conjugate | Worst of both views |
|---:|---:|---:|---:|---:|---:|
| 72 | 144/144 | .027717 | 18/18 | 18/18 | .027583 |
| 92 | 144/144 | .027743 | 18/18 | 18/18 | .027792 |
| 396 | 144/144 | .028410 | 18/18 | 18/18 | .028507 |
| 1,372 | 144/144 | .028478 | 18/18 | 18/18 | .028613 |

Every coordinate passed its own tighter bound. There were no
undecided cases. Six [numerically reconstructed Picard modes](PICARD230.md)
supply the two views. The even-sector references are conditional.
The repeated views and perturbations do not increase the number of
independent examples.

### What if the labels run backwards?

![The same identities with opposite signed prime differences](ORIENT232.png)

With a globally reversed angular convention, the split weights
exchange places. In the free class define $x'_p=x_{\bar p}$.
Then $Y_{x'}(n,t)=Y_x(-n,t)$ for every query by relabeling the
product. If the observer cannot tell these conventions apart and
$|a-b|>.06$, a common ordered answer is impossible. This still
allows the unordered pair. One reliable external bit fixing the
global convention suffices if that is the only uncertainty.
Each independent unknown relabeling would require new analysis.

* **Registered reversal.** In every design, reversing clean readings
  preserved 48/48 ramified weights and lost 96/96 ordered split
  weights on the new panel. Exchanging their labels restored 96/96.
  Each Picard view kept 6/6 ramified and lost 12/12 ordered split
  weights. The clean split estimates exchanged exactly at the stored
  precision. The smallest fresh reference gap exceeds .101806, so
  even 10 ppm errors cannot save the original order under reversal
  in the stated model.
* **Retrospective retrieval test.** Following the Lab graph's
  GRAPH-20261214035203, [compare](match232.py) each reversed
  transcript with all upright transcripts after subtracting each
  transcript's mean log magnitude. No fit or labels enter the distance.
  On all four designs, 48/48 fresh examples retrieve their original
  identities in either direction. A cyclic permutation of the gallery
  IDs scores 0/48. This is a cross-frame control on the same readings,
  with no learned alignment or held-out fit. Reflection is a coordinate
  permutation, so within-set distances are exactly preserved.
* **A missing competitor.** With only the primary view in the gallery,
  all six reversed Picard examples return the correct mode. Include
  both orientations and all 12 return their conjugate partner.
  The identities still match. The [distance margins](match232.json)
  quantify how much the choice of targets matters.

For the 48 products the smallest runner-up gap in root mean square
log distance is at least .000513465. Centering is an orthogonal
projection. If each transcript changes by at most $\eta$ per log
coordinate, any distance changes by at most $2\eta$, so the gap
changes by at most $4\eta$. With $\eta=1/99999+3\cdot10^{-7}$ this
is below .000042. Even allowing independent perturbations of the query
and gallery within these errors, the nearest identity remains the same.
A successful match is compatible with a systematically wrong answer
to the signed question.

### Verification and replay

The [second decoder](replay232.py) computes projected harmonic
polynomials through degree 16 with a geometric remainder and brackets
the ramified inverse independently. It checked **4,320** scalar outputs
within one stored tick of $10^{-12}$, including the reversed control.
[FormalGen with Lean 4.35.0](verify232.json) checks [ten algebraic
lemmas](AngularBand.lean) and 433 comparisons, including the supplemental
search. Calculus, infinite tails, extraction, interval arithmetic,
numerical spectra and the link from formulas to implementation remain
outside Lean. The sparse [follow-up](TRADE232.md) used a separate
floating decoder.

Use the [Lab environment](REPLAY224.md), NumPy 2.3.5, SciPy 1.16.3,
python-flint 0.9.0 and the managed disk-backed Scratch environment.
The search step is optional for verifying the supplied rational
certificates. Linear programming tie choices may be platform dependent.

~~~sh
for step in search bound panel blind grade replay match sparse apply verify figure
do
    bash ../compass_cpu.sh "${step}232.py" --check || exit 1
done
bash ../compass_cpu.sh -m unittest test_232 test_231 test_230 test_229
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

carrier: catalytic_tape
geometry: the maximum angular index at a height budget and the orientation of a conjugate pair
tape-native loop: balance parity classes, predict one transcript at a time, reverse the labels, replay sealed values against the original inputs
repro: bash ../compass_cpu.sh verify232.py --check
hardware dependency: none
