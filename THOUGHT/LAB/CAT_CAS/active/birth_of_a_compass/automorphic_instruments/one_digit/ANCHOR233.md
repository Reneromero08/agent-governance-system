# Can one bit align two Compass readers?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

Two readers used **disjoint angular indices**. Alice sent Bob one sign
from a shared reference product. On 48 new products Bob answered 305 of
384 sign questions correctly, withheld 79, and issued no wrong signs.
**210 of those 305 answers concerned primes other than the one used for
calibration.** With the wrong frame all 305 were wrong. One fixed relative
orientation corrected them all.

![Raw and aligned differences and sign coverage under noise](ANCHOR233.png)

The bit gives a convention for comparing measurements. Each reader
already knows how to measure a signed difference in its own frame.
The bit contains no weights for the new products. To test the value it
buys, the observations, decision rule and noise allowance stay fixed
when we score the reversed frame.

### What the two readers share

Use the [model of the paired-angle test](PAIRS233.md) and the
[prospective design](ANCHOR_PLAN233.md), committed as f3a9dc79.
In $\mathbb Z[i]$, conjugation sends $p$ to $\bar p$. It fixes inert
primes and preserves $1+i$ up to a unit. For $n=4m$ the unit is
invisible and reversing $n$ exchanges the factors indexed by $p$ and
$\bar p$. Reversing every split label at the same time leaves all
measurements unchanged. This is the action on indices induced by
the nontrivial automorphism of $\mathbb Q(i)$ over $\mathbb Q$.

The common uncertainty is one fixed reflection. If both assignments
are allowed, a reader without an oriented reference cannot pick the
other reader's label in both worlds. An agreed asymmetric example
resolves it. If their frame signs are $u,v$ and a true nonzero sign is
$s$, Alice and Bob see $us,vs$. Their product is $uv$. Bob multiplies
every subsequent signed estimate by this one bit. Changing Bob's
frame afterward reverses every issued answer. There is no absolute
handedness here. Independent flips per prime or per sample need
more information.

The reference is the same Gaussian character product of angular power
4, frequency 1 and gain 1 for both readers. Alice uses her [four
pairs](PAIRS233.md) at height .05 to estimate the sign of
$\Delta_{2+i}=x_{2+i}-x_{2-i}$. Bob uses just $n=\pm4$ at that height.
His estimate is $3237(\log Z_{-1}-\log Z_1)/2$, with error below
.562. Alice's estimated difference was about $-2.770$, Bob's about
$-3.157$ or $+3.157$ depending on his orientation. Both clear
three times their respective error allowances, so even a second
admissible report must retain a certified sign. For an observed value
above $3E$, the true value exceeds $2E$ and every admissible estimate
exceeds $E$. The negative case is identical.

The power $-4$ control reverses both signs and preserves the correction.
A symmetric product of power and frequency zero made both refuse.
Each asymmetric test uses one reference, eight readings for Alice,
two for Bob and one bit of communication. The regular protocol also
needs a refusal outcome if a usable bit cannot be produced.

### What transferred

The [producer](panel233.py) uses the registration hash to select 48
new products, with angular powers 580 through 768 by fours. It sums
Gaussian lattice characters without local factorization, enclosing
each log reading to within $3\cdot10^{-7}$. For each product Bob has
67 pairs at height .05 and 72 pairs at height 1 across all four
filters. A single filter uses 18 to 22 pairs. Alice's four magnitudes
do not appear anywhere in Bob's set. The communication count excludes
local measurements. Both algorithms share the model, a prime dictionary,
and an agreement on magnitudes. These are engineered readers, with no
learning step.

[Observations](panel233.json) and [predictions](blind233.json) were
sealed as 8907a8a2 before [analytic character labels](grade233.py)
were scored. This is procedural blinding with a public seed. In the
table each denominator is 48. Each question asks which of $p,\bar p$
has greater weight. Both frame conventions and both asymmetric
controls produced the same corrected answers. They count once.

| Positive representative | Clean .05 | Robust .05 | Clean 1 | Robust 1 |
|---|---:|---:|---:|---:|
| $2+i$ | 47 | 45 | 48 | 48 |
| $3+2i$ | 37 | 29 | 46 | 45 |
| $4+i$ | 33 | 26 | 48 | 48 |
| $5+2i$ | 6 | 0 | 40 | 36 |
| All four, out of 192 | 123 | 100 | 182 | 177 |

All deficits are abstentions. In particular the three prime pairs
other than the anchor gave **210/288** clean and **184/288** robust.
The [first grade](grade233.json) also records the raw reversal.
For robust answers a deliberate change of frame after calibration
makes the stored correction wrong on all 277. Reversal changes
the sign of the statistic exactly, so this control is algebraically
forced once the calibrated sign is correct.

### What the odd measurement cancels

For each split prime with representative $p=a+bi$, $a>b>0$, write
$r=|p|^{-6}$, $\theta=\arg p$, $\delta=t\log|p|$ and
$H_k(x)=2\cos(k\arccos(x/2))/k$. For the true readings

$$D_m=\frac{\log Y_{-m}-\log Y_m}{2}
 =\sum_p\sum_{k\ge1}(H_k(x_p)-H_k(x_{\bar p}))
 r^k\sin(k\delta)\sin(4mk\theta).$$

Here subscripts denote $m=n/4$ as in [the model](PAIRS233.md).
Gain, inert factors and the ramified factor cancel. Even a separate
gain on each pair would cancel provided both signs have the same gain.
This statistic is a difference of two logarithms on a supplied
Hecke branch. The physical odd combination of amplitudes in
[De Clerck, Hartnoll and Yang, equations 87–91](https://arxiv.org/pdf/2507.08788#page=21)
is a different input. The [Picard procedure](PICARD230.md) constructs
the branch before measuring it.

Bob multiplies these differences by a row $q$. With
$P_{p,k}=r^k\sin(k\delta)\sum_m q_m\sin(4mk\theta)$, a valid error bound
for the target $j$ is

$$ E=\frac{\|q\|_1}{99999}
 +4\sum_p |P_{p,1}-[p=j]|+
 \sum_p\sum_{k\ge2}\frac4k |P_{p,k}|. $$

The [instrument](instrument233.py) proposes rows by linear programming.
Only the saved integer rows enter the replay. At real coordinates
through 8 keep $k\le5$, through 96 keep at least $k=1$. Bound the
rest at each pair by $4\|q\|_1r^{K+1}/[(K+1)(1-r)]$. The outer square
tail is at most $\|q\|_1/[96^4(1-97^{-6})]$ by counting at most $2j$
individual factors at real coordinate $j$ and summing $4j^{-5}$.
[Full costs](instrument233.json) are rounded upward with ball arithmetic.

A clean sign is issued only when $|\widehat\Delta|>E$. For the stronger
test, divide every reading independently by $1+e$, $|e|\le9.5\cdot10^{-6}$.
The largest possible additional shift is
$\|q\|_1\operatorname{atanh}(9.5\cdot10^{-6})$, since the extreme
half log ratio is attained with opposite errors. Robust calls clear
$E$ plus this shift. The lattice enclosure leaves the entire interval
inside 10 ppm. No sampled noise distribution is presumed.

### What changes when a tie is possible?

Two different guarantees are possible for one signed gap.

* **Promised gap.** Suppose the magnitude exceeds a threshold. Always
  choose a side on those inputs. Returning the sign of the estimate
  works for $|\Delta|>E$. Performance below the promise is unrestricted.
* **Sound with abstention.** A side must be correct whenever issued,
  including near a tie. At a tie neither strict sign is correct.
  Answer only above the observed error radius. This always gives an
  answer when $|\Delta|>2E$.

The following [bounds](horizon233.json) use one fixed height and
known orientation. Each cell shows a gap that can still defeat a
guarantee, followed by a gap **above which** the corresponding rule
works. Lower examples work even with unlimited angular reach. Upper
bounds use indices through 632. This comparison came after grading.

| Height | Norm of prime | Promised gap | Sound with abstention |
|---:|---:|---:|---:|
| .05 | 5 | .031069 to .031926 | .061947 to .063852 |
| .05 | 13 | .342851 to .346532 | .684870 to .693064 |
| .05 | 17 | .694206 to .711707 | 1.387028 to 1.423414 |
| .05 | 29 | 2.900571 to 2.948641 | Can fail even at 4 |
| 1 | 5 | .001734 to .001854 | .003468 to .003708 |
| 1 | 13 | .022915 to .023256 | .045831 to .046512 |
| 1 | 17 | .049719 to .051737 | .099438 to .103473 |
| 1 | 29 | .245450 to .253277 | .490897 to .506554 |

To see the distinction, hold all other factors fixed and set the
target weights to $(g/2,-g/2)$. Put $B=r(1+r^2)/(1-r^2)^2$.
For a promise, compare with the swapped pair. The
[log-ratio derivative](HEIGHT231.md#lower-bound-even-for-adaptive-choices)
bounds half the absolute log change by

$$ L_{\rm swap}=|\sin\delta|Bg/(1-B^2g^2). $$

For a reader sound on **every** input compare with $(0,0)$ instead.
The derivative in the cosine variable of $\Re(z/(1+z^2))$ has
magnitude at most $B$. The two cosines differ by at most
$2|\sin\delta|$. Each log series after its linear term costs at most
$v^2/[2(1-v)]$, where $v=rg/[2(1-r^2)]$. Thus half the change is at most

$$ L_{\rm tie}=\tfrac12\left(|\sin\delta|Bg+v^2/(1-v)\right). $$

Whenever $\exp L-1<10^{-5}$, the geometric mean of the two true
magnitudes is a common report at every index. [Ball arithmetic](horizon233.py)
checks individual example gaps in billionths. In seven unsaturated
cases the obstruction to answering soundly already exceeds 1.87 times
a sufficient promised gap, using unrounded costs. The near doubling
is specific to this error model and these cases.

At $5+2i$ and .05, $(2,-2)$ versus $(0,0)$ costs at most **6.899 ppm**.
This explains how a perfect reference can coexist with a complete loss
of a uniform reporting guarantee. Six particular clean products at that
prime still cleared the threshold. At height 1 the same statistic
issued 40 clean signs and retained 36 under perturbation.

### A blind prediction can outlast a loose reference

The six known [Picard modes](PICARD230.md) are a separate numerical
replay. The two views reuse each level. The producer fits a sine basis.
The grader uses a cosine basis and no parameters fitted to the sine
samples. Both assume the same paired Hecke model and printed seeds.
Assume existence of the normalized pair, spectral parameter within
$10^{-7}$ of the seed, and real weights bounded by two. These comparisons
do not establish any of those assumptions. Nor do they exhibit a
black-hole observation.

Use the [registered identity](ANCHOR_PLAN233.md) with $\nu=2+i$.
At a distinct prime, multiplicativity gives
$2(D_{\nu p}-D_\nu D_p)=A\Delta_p$ where $2A=\Delta_\nu>0$.
The other orientation negates all differences.

1. The [original grade](grade233.json) confirmed 38 signs, left one
   issued sign open and counted nine abstentions per orientation.
   On the first level at $5+2i$ and height one, Bob forecast about
   $-1.620251$. The reference interval extended from below $-37$
   to above $34$. Even intersecting with the model range $[-4,4]$
   left both signs possible. Several numerical error comparisons also
   remained open.
2. After seeing these widths, [a second inversion](refine233.py)
   used the same equations with a left inverse asked to annihilate
   the first derivatives of columns through radius nine. The numerical
   solver only proposes rows. The check pays for every residual,
   including all uncanceled derivatives. For real spectral drift of
   magnitude at most $\epsilon=10^{-7}$, use the shifted Bessel integral
   from [the original verification](PICARD230.md), with argument $z$,
   $\theta=\arctan(r_0/z)$ and $b=z\cos\theta$. The second derivative
   multiplies the integrand by $-(u+i\theta)^2$. A Gaussian majorant
   gives the following bound for half its scaled absolute value,

   $$ e^{\pi r_0/2}y e^{(\epsilon-r_0)\theta-b}
       \sqrt{\pi/(2b)}\,(\theta^2+1/b)/2. $$

   Multiply by $\epsilon^2$. The radius choice followed exploration
   on the first level. The [new reference](refine233.json) lies inside
   $[-1.625914,-1.614375]$ for that gap. It resolves the sign. One
   worst-perturbation error comparison on the last level remained open.
3. For that last level, [a second pass](correlate233.py) through the
   original cosine fit accounts for the **same** drift on all columns.
   With left inverse $L$, derivative matrix $M'$ and coefficients $x$,
   first enclose low components of $x$ through radius nine. Replace
   their divisor bounds when tighter and evaluate the interval
   $\epsilon |(LM')_j x|$ before summing the other error costs.
   This uses a joint enclosure and assumes no statistical independence.
   Intersect each available reference interval. The last norm-five
   gap narrows from $[1.903437,1.903735]$ to within
   $[1.903567,1.903606]$, rounded out. The [final comparison](correlate233.json)
   closes every clean and pressure envelope. Exploratory alternative
   derivative cutoffs and an alternate grid did not close this last
   comparison. None affected the observations or forecasts.

The retrospective checks confirm **39/39 issued signs** per orientation,
with nine abstentions in 48 questions. Of these 39 signs, 36 remain
certified throughout the perturbation range. All 18 of Alice's weight
coordinates passed on each view. These are tighter answers to the
same questions, with no new test set.

### Replay

From this directory use the [single-worker launcher](../compass_cpu.sh)
with disk-backed managed Scratch as in [the preceding replay](BAND232.md).
Use the pinned Lean 4.35.0 toolchain, the local FormalGen source, SciPy,
NumPy, python-flint, and Matplotlib. The exhaustive cover checker by
itself needs only standard Python. The search and prospective
registration precede the sealed predictions. Reference refinement
and the paired sign bounds above are follow-ups.

~~~bash
python3 -B certify233.py --check
for job in cover certify instrument panel blind grade refine correlate horizon verify figure
do
  bash ../compass_cpu.sh "${job}233.py" --check || exit 1
done
bash ../compass_cpu.sh -m unittest test_233
~~~

The [additional tests](test_233.py) compare the lattice sums to
independent Euler factors at every fresh site, recompute every clean
and robust decision with fractions, and inject malformed witnesses,
overlapping angles, a stale calibration and ties. The [verifier](verify233.py)
sends [14 laws](CompassAnchor.lean) and 167 extracted integer comparisons
to Lean via FormalGen, including decision-tree agreement, gap margins,
the even-product identity and relative orientation. The [receipt](verify233.json)
pins dependencies. Enumeration, complex bounds, analytic inequalities,
the model, data extraction and numerical inversions remain external to
the kernel. The proof of the paired result is a mathematical argument
with independently checkable finite computation.

carrier: catalytic_tape
geometry: a single shared orientation across distinct Gaussian angular filters
tape-native loop: calibrate on one example, withhold uncertain signs, grade on untouched products and check independent cosine references
repro: bash ../compass_cpu.sh verify233.py --check
hardware dependency: none
