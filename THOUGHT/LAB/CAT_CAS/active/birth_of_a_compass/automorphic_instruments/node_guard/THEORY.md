# Which distinctions can this instrument settle?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

A pair of signs can hide a pair of zeros. A list of zeros can
hide a wrong prime weight. The two failures need different remedies.
The first calls for a local upper bound on what can happen between
observations. The second calls for a measurement with a larger
response to the parameter under test.

## A sharp test for a missed pair

Let $f$ be real and twice continuously differentiable on $[a,b]$.
Put $h=b-a>0$ and $K=M h^2/2$ where $|f''|\le M$ throughout.
Suppose both endpoint signs are known and nonzero, with certified
amplitude floors $0\le A\le |f(a)|$ and $0\le B\le |f(b)|$.

$$\sqrt A+\sqrt B>\sqrt K.$$

Under this condition, equal signs imply **no zero**. Opposite
signs imply **exactly one simple zero**.

* Orient equal signs to be positive. If there is a zero, the minimum
  is nonpositive and occurs at an interior point $c$ where $f'(c)=0$.
  Taylor's formula at $c$, with $u=(c-a)/h$, gives
  $A\le K u^2$ and $B\le K(1-u)^2$. Taking square roots and adding
  contradicts the hypothesis.
* Orient opposite signs from negative to positive. Continuity gives
  a zero. A zero $c$ with $f'(c)\le0$ would give the same two bounds
  by Taylor's formula. The tangent line is nonnegative on the left
  and nonpositive on the right, so only the remainder can supply the
  required amplitudes. Hence every zero crosses strictly upwards.
  The zeros form a compact set of isolated points and are finite.
  Two consecutive upward crossings are impossible by continuity.
* For the first cell, $f(a)=0$ is already known. If there is another
  zero, Rolle's theorem gives a point $c$ in the cell with zero
  derivative. Integrate $|f'(x)|\le M|x-c|$ from $a$ to $b$ to get
  $|f(b)|\le M((c-a)^2+(b-c)^2)/2\le K$. Thus $B>K$ rules out a
  second zero. The known origin contributes nothing to our count.

**Why strict?** On normalized coordinates $x\in[0,1]$ suppose
the exact positive endpoints are $A,B$. The positive chord
$L(x)=(1-x)A+xB$ and the quadratic $L(x)-Kx(1-x)$ fit the same
readings and the same curvature bound. At
$K_*=(\sqrt A+\sqrt B)^2$ the quadratic is
$K_*(x-\sqrt{A/K_*})^2$ and touches zero. For $K>K_*$ it dips
below zero and crosses twice. Thus on this class of functions,
with only the two exact same-sign readings and the curvature bound,
we cannot relax the threshold. A particular wave may still have
no roots in an undecided cell. Extra structure can help.

## From a real inequality to an auditable count

We use the equivalent rational condition
$K<A+B$ or $(K-A-B)^2<4AB$. This avoids rounding a square root.
[NodeGuard.lean](NodeGuard.lean) proves the rational obstruction
given the two Taylor inequalities, equality at the threshold, and
the interpolation identity at tangency. The real-variable proof
above supplies the calculus, including the case of irrational $u$.

The exact target for each count is the stored finite sum

$$F(t)=2^{-52}\sum_{j=1}^{1024} b_j\sin(u_j t),
\qquad u_j=15j/4096,\qquad 0<t\le12.$$

The integer coefficients are rounded outputs of a floating-point
reconstruction. The certificate starts **after** this rounding.
It says nothing by itself about the accuracy of the preceding fit,
the completeness of the candidate search, or the distance to a
zero of an infinite L-function.

1. For $m=2,4$, $M_m=2^{-52}\sum_j |b_j|u_j^m$ bounds the
   corresponding derivative everywhere. The global scan uses $M_2$.
2. For the local scan, a centered second difference with step $d$
   estimates the second derivative at its center with error at most
   $M_4d^2/12$. Taylor-expand both neighbors about the **same**
   center. The two cubic terms cancel. Use $F''(0)=0$ and the global
   bound at the far edge. Over a cell of length $h$, linear
   interpolation of $F''$ adds at most $M_4h^2/8$ to the larger
   endpoint bound. Take the smaller of this and $M_2$.
   [Interpolation remainder](https://dlmf.nist.gov/3.3#i)
3. [The scanner](enclose.py) starts at spacing $1/2$, scales
   amplitudes by $2^{100}$ and uses $2^{46}$ ticks per unit of time.
   It evaluates the degree-191 [sine series](https://dlmf.nist.gov/4.19#E1)
   with exact integer moments. Since $|u_jt|\le45$, the remainder in
   these units is bounded by
   $2^{48}\sum |b_j|45^{192}/192!$. Round outwards, including the
   polynomial's final floor. Unknown noncentral signs and unresolved
   cells at depth 18 prevent a count. Refine only proven crossings.
4. [A second implementation](check_guard.py) uses a degree-221
   polynomial in $t/12$ and 100 extra binary places. Rounding down
   each coefficient and each multiplication costs less than one
   small unit apiece because $0\le t/12\le1$. It independently
   checks the edges, complete tiling, accessible neighbors, amplitude
   floors, curvature, counts and the first four sign brackets.
   Both ends of each bracket must round to the same nine decimals,
   with width at most $10^{-11}$.

The first panel has [two full scans](audit.json) per wave.
The [transfer grader](grade186.py) validates each narrow and
wide scan separately. [FormalGen](verification.json) checks the
five rational lemmas in Lean 4.35.0 and binds their receipt to
these records. It does not certify the numerical programs.

## What does a change of window predict?

Let $n,w$ be estimates of $x$ from the narrow and wide integrations,
$d=|n-w|$, and assume $|w-x|\le b$. The triangle inequalities give

$$\max(0,d-b)\le |n-x|\le d+b.$$

At tolerance $\tau$ the narrow result is safe for $d\le\tau-b$
and a definite miss for $d>\tau+b$. Between these thresholds the
two possible values $x=w\pm b$ give opposite outcomes when
$0\le b\le\tau$. This is a sharp abstention interval for these
data alone. The last two Lean lemmas prove the implications over
rationals. Whether the premise holds is an empirical question.
Agreement can fail completely as evidence when both estimates
share a bias. Set $n=w=.05$ and $x=0$ at tolerance $.01$.

## Can a wave test see prime 47?

The [continuous reference](../five_prime_validation/mellin_reference.py)
integrates the following contribution per unit of the coefficient
at $n$, in its own amplitude units. Take $r\ge0$, $t$ real and
$y\ge1$.

$$G_n(t)=n e^{\pi r/2}\int_1^\infty \sqrt y\,
 K_{ir}(2\pi n y)\sin(t\log y)\,dy.$$

Here we vary one column at fixed $r$ and all other coefficients.
An arbitrary perturbation need not extend to another automorphic
state. In particular it need not satisfy modular reflection.

For $0<\theta<\pi/2$ and $c=\cos\theta$, write the
[modified Bessel integral](https://dlmf.nist.gov/10.32#E9)
as $\frac12\int_{\mathbb R}e^{-x\cosh z+irz}\,dz$ along the real
line. Shift the line to imaginary part $\theta$. The integrand
is entire and on the two vertical sides at $\pm R$ its modulus is
at most $e^{-xc\cosh R}$. The sides vanish in the limit. Bounding
$\cosh v\ge1+v^2/2$ on the shifted line gives

$$|K_{ir}(x)|\le e^{-r\theta-xc}\sqrt{\frac{\pi}{2xc}}.$$

Insert $x=2\pi n y$, cancel $\sqrt y$, and integrate the resulting
exponential from $Y\ge1$ to infinity. For the corresponding tail,

$$\sup_t |G_{n,\ge Y}(t)|\le
\frac{\exp((\pi/2-\theta)r-2\pi n c Y)}
{4\pi\sqrt n\,c^{3/2}}.$$

With $n=47$, $r\le188$, $\theta=\pi/4$ and $Y=1$, the numerator
is at most $\exp(-47\pi(\sqrt2-1))$. For a coefficient change of
at most four, the resulting absolute amplitude change is **less
than $3\cdot10^{-28}$**, uniformly in real frequency. The slice
beyond Bessel argument 352 contributes less than $4\cdot10^{-45}$
to that difference. [Rational arithmetic](visibility.py) uses
$3.14<\pi<22/7$, lower bounds on the radicals and positive partial
sums for the exponential in the denominator. These are bounds on
the single column in this scaling. They do not bound the errors
from every other column, quadrature or normalization.

**Consequence for an observer.** If absolute reading errors up to
$1.5\cdot10^{-28}$ can occur independently at each frequency,
even the midpoint of the two entire amplitude curves is compatible
with either extreme weight. More samples at that accuracy cannot
guarantee distinguishing them by this direct response alone.
This conclusion depends on the error model and the freedom to
vary this coefficient independently.

**What about zeros?** An amplitude bound $\epsilon$ gives a
root displacement bound $\epsilon/m$ if both roots lie in an
interval where the original wave has $|Z'|\ge m>0$, by the mean
value theorem. A slope at one point does not supply that hypothesis.
Near tangencies small changes can even change the count. The
[intervention](visibility.json) compares roots numerically.

The [reflection measurements](../hidden_41/design.py) also use
$y<1$. In this band the scale $2\pi\cdot47\,y=r$ lies near
$y=.63$. The tail argument above loses force there. The geometry
of the chosen measurement can therefore differ sharply from that
of the fourth-zero test. Recovering the coefficient requires
checking it with a channel sensitive to it.

carrier: catalytic_tape
geometry: bounded curvature and hidden crossings
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B verify_guard.py --check
hardware dependency: none
