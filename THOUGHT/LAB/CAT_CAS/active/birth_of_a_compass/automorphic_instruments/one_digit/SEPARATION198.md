# What can a missing measurement imitate?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Suppose I can change a state parameter $x$, and a second observer
can adjust an unmeasured coefficient $w$. How much of the change
in $x$ can that observer hide? This is a linear least-squares
question. Its application here is a quantitative prediction about
the error in a [nonlinear search](TRANSFER198.md).

## The part of a change that remains observable

Let $J$ and $b$ be the changes in the instrument readings per unit
of parameter and hidden coefficient. In a linear model set
$A=J\cdot J$, $B=b\cdot b$, $C=J\cdot b$ and $G=AB-C^2$.
When $B>0$, completing the square gives

$$B\|Jx+bw\|^2=Gx^2+(Bw+Cx)^2.$$

The best possible cancellation sets $w=-Cx/B$. Its remaining
squared separation is exactly $(G/B)x^2$. This yields three cases.

* With $B=0$ the unobserved coefficient cannot affect these readings.
  The squared separation is $Ax^2$.
* With $B>0$ and $G=0$ one can hide any change in $x$ by choosing $w$.
  There is no finite resolution without another restriction.
* With $G>0$, two parameter values compatible with the same readings
  to Euclidean error $\varepsilon$ differ by at most
  $2\varepsilon\sqrt{B/G}$. Their predictions are within $2\varepsilon$
  by the triangle inequality. The bound is attained for unrestricted
  real parameters by the best cancellation above and an observation
  halfway between the two predictions.

With $A,B>0$, write $\rho=C/\sqrt{AB}$. Compared with measuring $w$
exactly, uncertainty in $w$ inflates the maximum parameter separation
by $1/\sqrt{1-\rho^2}$. If I ignore the hidden term altogether,
let $K$ be the initial residual dotted with $J$. The two stationary
equations give

$$K+A x_{\rm plain}=0,\qquad K+A x_{\rm joint}+Cw_{\rm joint}=0,
\qquad x_{\rm plain}-x_{\rm joint}=w_{\rm joint} C/A.$$

One inner product controls both the bias from ignoring the missing
reading and the precision lost when allowing it to vary. The first
effect has a sign. The second depends only on the squared cosine.

## What this predicts for a Maass wave

At fixed $r$ the search's 512-term series is affine in $c_{37}$.
No integer through 512 contains two factors of 37. Its normalized
reflection residual is $a(r)+w b(r)$ with the denominator evaluated
at zero weight. The [local step](search198.py) eliminates $w$ at
**each** trial by projection. This step is exact in real arithmetic
for the stated loss. Searching over $r$ remains nonlinear.

The [bias prediction](DIAGNOSE198.md) freezes $b$ at the project
estimate, uses the derivative $J=a'$ and substitutes the estimated
weight. It ignores the change of $b$ with $r$, the remaining residual,
the difference between the estimate and the true parameter, curvature
and any wrong global choice. It is falsifiable on new packets.

[Lean](Separation.lean) checked the square identity, lower bound,
equality case, attainability, a collision, the diameter implication
and omitted-term formula over rational scalars in six theorems.
[FormalGen and the arithmetic replay](verify198.py) also checked the
Gram determinant as a sum of squared two-row minors of each pair of
stored vectors, using exact rational values of the binary64 entries.
All 33 have positive determinant. Median squared cosine was .09875,
the largest .68394. The largest corresponding inflation in diameter
was about 1.78. This describes the stored linear approximations.
The analysis gives no guarantee about exact derivatives, the global
optimizer or the completeness of the candidate list.

## Why observe at two distances?

[The folded Mellin estimate](FOLD196.md) starts from the
[integral representation of the Bessel function](https://dlmf.nist.gov/10.32#E9).
In the same units, the coefficient of the single $n=37$ term in the
height profile is $37 y^{3/2} e^{\pi r/2} K_{ir}(74\pi y)$.
For $r\le200$, $y\ge e^{-h}$, use the indicated shift $\delta$ and
put $t=74\pi\sin\delta\, e^{-h}$. The absolute coefficient is at most

$$37\sqrt{\pi/(2t)}\exp(200\delta-t).$$

Indeed after the shift the envelope is proportional to
$y\exp(-74\pi y\sin\delta)$, decreasing on the indicated half-line
since $t>1$. At its left endpoint drop the factor $e^{-3h/2}\le1$.
The calculation replaces $e^{-h}$ by its cubic lower Taylor sum
and uses the same outward bounds for $\pi$, sine, square root and
exponential as the earlier calculation.

| Earliest log height | Shift | Uniform upper bound per unit weight |
|---:|---:|---:|
| −.08 | .37 | .146 |
| −.04 | .46 | .0037 |
| 0 | .55 | .000044 |

Thus there is a reason to try locating $r$ near the center and
fitting the missing weight farther out. These are upper bounds on
one Fourier term before normalization. They do not imply a measured
ratio of sensitivities or that the narrower search will always win.

## A uniform bound for the gas on the new band

For the normalized odd level-one states of the
[Hartnoll–Yang model](https://arxiv.org/html/2502.02661v2), retain
the exact input and local root assumptions of [the earlier argument](FOLD196.md).
For $196\le r\le200$ the same gamma bounds hold because their lower
endpoints are unchanged. In the tail starting at $N$, increasing
the top of the band by two multiplies the bound on each individual
relative error by at most $e^{2\delta}$. For an old ratio bound
$R=2e/(1-e)$ recover $e=R/(2+R)$, increase it using the reciprocal
degree-19 lower Taylor sum for $\exp(-2\delta)$, then form the quotient
bound again. Here $e$ denotes the single-value error bound.

| First omitted term | Exact weights through | New relative ratio bound |
|---:|---:|---:|
| 37 | 31 | $5.5\,10^{-7}$ |
| 41 | 37 | $2.2\,10^{-13}$ |
| 48 | 47 | $10^{-25}$ |

The [rational checks](t198_verification.json) cover $L(s)/L(5/2)$
on $\Re s=5/2,7/2,9/2$, $|\Im s|\le100$, **with exact parameter
and exact retained coefficients**. The first bound also applies if
additional exact terms are restored selectively because the majorant
sums absolute values of omitted terms. It does not bound root errors.
The analytic steps, including [Mellin integration](https://dlmf.nist.gov/10.43#E19),
remain on paper. Lean checks the stated algebraic implications.

carrier: catalytic_tape
geometry: distance left after a hidden coordinate cancels as much of a signal as possible
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B verify198.py --check
hardware dependency: none
