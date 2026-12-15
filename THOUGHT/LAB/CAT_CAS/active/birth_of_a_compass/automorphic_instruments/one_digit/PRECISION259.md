# Study 259. Sharp outer depth and a disk of complex uncertainty

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

This note extends [the fixed contract and the original box
certificate](SAMPLING258.md). The observer has one angular channel
at order 64, real part 7, and can choose exact real times. There is
one unknown constant log gain on the whole packet. Each error can
be chosen separately with absolute value at most
$\epsilon=9.5\,10^{-6}2^{-b}$. There is no timing error. All
bounds below refer to real arithmetic. A machine implementation
would also need a roundoff budget.

**Claim.** In the finite radius-68 free Gaussian product class with
the anchor separation $X\ge1/5$, the minimum integer depth that
guarantees .03 error in the signed difference at each outer prime
$p$ is the corresponding depth in [the price table](clock259.json).
This permits any finite number of samples, fixed channel, no side
information, and requires success for every allowed transcript.
Each target can have its own clock. The table need not minimize
the number of samples or the elapsed time.

The two sides were obtained separately. On the lower side,
[the direct multiplication check](audit257.py) reconstructs the
two products for each $p$ from [the earlier worlds](outer257.json).
Their differences at $p$ differ by more than .06. For normalized
nonconstant masses at most $M<1$ and coefficient gap of mass $G$,
the log magnitudes differ by at most $G/(1-M)$ at **every** time.
Integrate the log derivative on the segment, inside the disk of
radius $M$ centered at one. At one bit less, half this gap lies
inside each error budget. A common midpoint answers any adaptive
sequence. [The grader](grade259.py) verifies the match to the
independent upper depth for all 233 targets. This is a uniform
lower bound on recovery, even if an individual physical packet
could be easier.

## What the observer knows before the correction

Write $e_r(t)=\exp(-it\log r/2)$, $x_m=\beta_m$ for nonleading
odd norms and $y_k=\beta_{5\cdot2^k}$, $1\le k\le8$. Put
$y_0=1$ and $y_9=y_4(y_5-y_3/128)$. A mixed coefficient is
$x_m y_k$. Their clipped estimates use hats.
[The base sampler](thin258.json) gives
$|\delta\theta_m|\le v_m\epsilon$ for 620 free coefficients,
$\max v_m<2$ and $\sum v_m<925$. Use 44 iterations to cover
the registered depths through 34. The base solve is unchanged.

Let $c,s$ be the cosine and sine of the order-64 angle of $2+i$.
For $Y_n=(n/5)^{7/2}\beta_n$, the anchor sum is $S=Y_{25}/(2c)$
and $X^2$ comes from $Y_{125}$ and $S^2$ as in
[the decoder](observer258.py). Since $S,\hat S$ are in $[-4,4]$,
the following $C$ bounds $|\hat X^2-X^2|/\epsilon$.

$$
C=\frac{2v_{125}25^{7/2}
  +8|6c^2-1|\,v_{25}5^{7/2}/(2|c|)}{|2c^2-1|}.
$$

Projecting the square to $[.04,16]$ preserves the inequality.
Use the old answer when $\hat X<2.501$. Otherwise $X>2.5$,
since $X+\hat X\ge.4$ and $C\epsilon/.4<.001$ for $b\ge16$.
For the target let $h=|s/\sin(64\arg\pi_p)|(p/5)^{7/2}$.
If the high branch corrects $\beta_p$ to within $a\epsilon$,
the signed difference error is bounded by

$$
\epsilon\max\left\{
  2.501h v_p+\frac{4C}{.2(.2+.2)},\quad
  4h a+\frac{4C}{2.5(2.5+.2)}
\right\}.
$$

This follows by charging the coefficient error with $\hat X$,
and the anchor error with the true difference divided by $X$.
The prior price remains available for every key. The correction
only wins if its entire bound fits.

## Which harmonics survive the real part

Let $z=e_2$, $A=\sum x_m e_{m/5}$, $B_K=\sum_{k=0}^K y_kz^k$,
and $T$ contain the products beyond radius 68. Then
$F=(1+A)B_9-T$. For the true ramified weight $w$,
set $\alpha=2^{-7/2}$ and $D=1-w\alpha z+z^2/128$.
The Chebyshev recurrence gives exactly

$$
DB_K=1-y_{K+1}z^{K+1}+(y_K/128)z^{K+2}.
$$

Write $E=DB_9-1$. Then
$DF=(1+A)(1+E)-DT$. Both $E$ and $DT$ start beyond ratio
900. This is an identity for the **true** denominator. The
decoder need not produce a set of exact Hecke coefficients.

Telescope each product by
$xy-\hat x\hat y=(x-\hat x)y+\hat x(y-\hat y)$.
This expands $Z=(F-\hat F)/F$ as
$\sum_m \delta\theta_m e_{m/5} H_m$.
For an odd column, $H_m=DB_K/(DF)$ with
$K=\lfloor\log_2(4624/m)\rfloor$. An even column uses $D$
times one plus the compatible fitted odd factors and the
increment of $y_9$ wherever it occurs. The last increment uses
$(y_4-\hat y_4)(y_5-y_3/128)+\hat y_4(\delta y_5-\delta y_3/128)$.
After removing the column phase these introduce ratios 32, 16
and 64 respectively.

[The positive series calculation](major259.py) uses these rules.

* Where an old odd cap used the minimum anchor .2 it scales by
  $.2/2.5$ on this branch. Keep the original cap for 25 and
  single anchor multiples with only conjugation-fixed factors.
  For fitted odd factors add $v_m\epsilon_{16}$.
* Write bars for absolute coefficient majorants, and $\|\cdot\|_1$
  for their mass. The reciprocal is bounded coefficientwise
  by expanding the product of $(1+A)^{-1}$ and $(1+E)^{-1}$
  followed by the geometric series in $DT/((1+A)(1+E))$.
  Its mass is at most
  $1/[(1-\|\bar A\|_1)(1-\|\bar E\|_1)-\|\bar D\|_1\|\bar T\|_1]$.
  Below ratio 900 only $(1-\bar A)^{-1}$ is needed. Every
  nonconstant odd shift is at least 2, so this part terminates.
* Take the coefficientwise maximum numerator over the ten
  column types before bounding the common tail. Subtract the
  enumerated mass of **that same** majorant through 900. The
  total is below 1.245 and the omitted mass below $1.893\,10^{-6}$.
  Thus $|Z|<1400\epsilon$. The actual log residual without gain
  and noise is $-\Re\log(1-Z)$. Beyond $\Re Z$ its absolute
  remainder in units of $\epsilon$ is at most
  $R=1400^2\epsilon/[2(1-1400\epsilon)]$.

Here the complex plane gives an exactly known extra term.
If $2p>4624$, then $K=0$ and the numerator is just $D$.
No nonempty product of odd ratios above one can be a pure power
of two. Clearing the denominator gives an odd numerator larger
than the odd denominator. The constant coefficient is therefore
one and the **shift by four has coefficient $+1/128$**. Its
sign matters. Other resonant terms are charged in absolute value.

## A finite clock at the extrema

Set $L=\log(p/5)$ and $t_j=2\pi j/L$. The target cosine there
is $(-1)^j$. On indices from $-(2N-2)$ to $2N-2$ use the
convolution of two centered triangular probability weights.
Its Fourier response is
$K_N(u)=[\sin(Nu/2)/(N\sin(u/2))]^4$ with removable values one.
The ideal signal is even, so fold negative indices onto positive
ones and charge each purchased error with the folded weight.
Reuse index zero from the original packet.

Multiply these weights by $(-1)^j W(e_2(t_j))$ and subtract
their new sum times the original weights. The row now kills an
arbitrary common gain exactly. The plain window is one. For the
other choice set

$$
W(z)=\frac{|\sum_{i=1}^{15}i(16-i)z^{2i}|^2}
              {\sum_{i=1}^{15} i^2(16-i)^2}
     =\sum_{\ell=-28}^{28} w_\ell z^\ell .
$$

It is nonnegative, has unit constant, and has only even harmonics.
At $p=2837$ the two known direct terms give
$G=1+w_{-2}/128=8287/8224$. Plain rows have $G=1$.
Add the measured residual projection divided by $G$ to the
old coefficient. It reconstructs only one real column from
the real part of the analytic residual.

For a majorant atom of shift $r$ from coordinate $m$ set
$\Delta=\min_{k\text{ odd}}|\log(mr/5)+\ell\log2-kL|$.
For each $\ell$, the kernel contribution is at most
$\min(1,(L/(N\Delta))^4)$ by the sine chord bound. Both
signs of the Fourier expansion are accounted for by symmetry
of the even window. Remove only the two exact terms above
(one for the plain row). The following charges are in units of
$\epsilon$.

1. [The clock solver](clock259.py) sorts log ratios in units of
   $10^{-12}$, expands distances by 64 ticks to cover floors and
   products, and sums positive masses in dyadic distance bins.
   Source logs are between zero and seven and retained shift
   logs are below seven. With $|\ell|\le28$ and $L>5$, odd
   images through 7 in both directions suffice. Distances beyond
   .04 are charged by the total mass times the kernel bound at .04.
2. For every fixed omitted shift, source logs on the circle of
   length $2L$ have spacing at least $g=1/1200$. Their span is
   below seven and the period exceeds ten. After the nearest,
   the $j$th distance is at least $jg/2$. Charge the common
   tail times $\max v_m[1+2(2L/(Ng))^4]$, using
   $\sum_{j\ge1}j^{-4}<2$. Sum with $w_\ell$.
3. The uncentered row sum has absolute value at most $d$,
   obtained by applying the odd kernel to the constant.
   Centering costs at most $1400d$ in linear leakage.
   Nonnegativity of $W$ bounds the raw noise norm $J$ by the
   **unsigned** window sum plus $d$. Compute the former with
   even images of the constant.
4. With all linear leakage charged to $U$, use
   $a=[J(1+R)+U]/G$. No square-root noise reduction is allowed.

The search tries powers of two from $2^{12}$ to $2^{26}$.
A filter skipping very optimistic candidates can only lose an
upper bound. The proof of necessity comes from the separate
worlds. The selected orders never exceed $2^{20}$.

## Reusing the first packet

For the shorter alternative replace the original $2\cos(\omega_p j)$
by the odd polynomial
$(2\cos(\omega_p j))^k/\binom{k}{(k-1)/2}$ for odd $k$ through 11.
Here $\omega_p=.435\log(p/5)$. Its two fundamental Fourier
coefficients are one, with higher coefficients given by the
binomial expansion. Center each row in its own trapezoidal
weights. The target correction has gain one.

[The short solver](short259.py) measures the absolute moment
before centering using Arb at all 10,240 sites, and charges the
mean separately. For lengths $a,b$ summing to 20,480, the
absolute kernel at angular distance $d$ is

$$
\left|\frac{\sin(ad/2)\sin(bd/2)}{ab\sin^2(d/2)}\right|.
$$

For each harmonic evaluate the positive and negative images.
The retained support stays more than .12 from zero and $2\pi$,
so no immediate neighbor wraps across the cut. Source spacing
is at least $g=1/2700$. At distances through .12, floor the
angular arguments at $10^{-10}$ and widen by 40 ticks for
the clock, period folds and all odd multipliers. For each
numerator use the upper sine table with widened argument
($60a$ or $60b$ ticks) and cap the individual normalized sinc
by one. The extra denominator factor is at most
$(1-.121^2/24)^{-2}\le501/500$. At unresolved zero distance
use one. Remove only the registered fundamental.

For distance at least $d_0=.12$ on the circle, the sum of
kernel magnitudes for one shift is at most
$2(1+4/d_0^2+4/(g d_0))/(ab)$, by the first term and the
integral of $\csc^2(d/2)$ on each side. For arbitrary shifts
it is at most $1+27/(abg^2)$ by the nearest point and
$\sum_{j\ge1}j^{-2}=\pi^2/6$. Use the first bound times the full
mass on far arcs and the second times the tail for omitted
shifts. Multiply by the largest coordinate radius, include
both images and the DC subtraction, then use the same
nonlinear remainder $R$. This settles 103 of the 141 reductions
without purchasing new sites.

[The interval replay](audit259.py) shares the exact input
majorants and the price conversion. It recomputes both classes of
kernel directly with Arb, positive distances, independent sorting,
and the actual centered short moment. It first moves small atoms
into a common absolute tail, then restores them if required.
It checks all 141 peak schedules and all 103 successful short
rows. The first version assumed a source log span below six and
stopped at that check. The correct elementary bound is
$\log(4624/10)<7$, still inside both periods, which exceed ten.
This correction to the independent check changed no predictions.

## The rest of the complex plane

A sine channel in the Gaussian plane and a complex spectral
argument play different roles. The first selects the real
coefficients. The second varies their relative damping and
phase. On this disk, the normalized entire finite sum is

$$
F(\sigma+it)=1+\sum_{n>5}
  \beta_n(n/5)^{(7-\sigma)/2} e_{n/5}(t).
$$

Its measurement is real. Its forecast includes both quadratures.
[Telescope](tube259.py) the 620 radii into all 1,267 nonleading
coefficients. Let $b_n$ bound the absolute coefficient and $u_n$
bound its error in units of $\epsilon$. A product uses
$u_{mn}=b_m u_n+b_n u_m$ for the odd and ramified factors in
the normalized lift, with the norm index scaled as in the
original formula. In particular the bound at 2560 is
$v_{80}(b_{160}+b_{40}/128)+b_{80}(v_{160}+v_{40}/128)$.
Define two decreasing functions

$$
M(\sigma)=\sum b_n(n/5)^{(7-\sigma)/2},\qquad
E_b(\sigma)=\epsilon_b\sum u_n(n/5)^{(7-\sigma)/2}.
$$

For **every** time, $|F-1|\le M$, $|F-\hat F|\le E_b$.
The first disk excludes zero if $M<1$. Whenever
$E_b<(1-M)\sin(.03)$, geometry of the tangent to the error disk
bounds the circular phase error by .03 radians. [Interval
bisection](phase259.json) brackets the .03 complex error crossing
in $[.765976,.765977]$ at depth 27. The mass reaches one in
$[5.687279,5.687280]$ and the global .03 phase criterion changes
in $[5.687280,5.687281]$. These are thresholds of sufficient
bounds. No lower theorem for phase precision is implied.

A stronger local test is
$|\hat F|\sin(.03)>E_b$. When reporting two components rounded
to $10^{-12}$, enlarge the radius by $10^{-12}$ first. This
rounding term covers the export grid only. Close to a zero, phase
can be unstable while both component errors are tiny. Far from
zero the reverse distinction is useful. An angle can be safe
even when a .03 complex error cannot be guaranteed. Global
conjugation changes the sign of every $C_n$ and $C_5$ together.
The normalized phase is relative. The missing absolute sign of
the unnormalized wave does not come back.

Finally take any $p>4624/5$ in this family. A supported norm
divisible by $p$ can only be $p$, $2p$ or $4p$, since $3p$ has
an inert prime to odd exponent. Each coefficient uses the
same difference of the pair above $p$. Translate **both** weights
by a common admissible amount, independently for each outer
pair. All $C_n$ stay fixed, hence even the full complex wave on
the entire plane is identical. [The direct control](compare259.py)
checks all 233 shifts by $+1/2$ in one product. Any proposed
extra sensor built solely from this wave, including derivatives
or phase, inherits this ambiguity. A channel sensitive to the
even part or a separate message must supply new information.

The reference wave uses a direct expansion with the signed
Gaussian factors, closed polynomials and 144-bit complex balls.
It shares the Gaussian factorization routine with generation.
The forecasts are ordinary floating point. No critical-line
conclusion for an infinite series, certification of a cusp form
or gravitational observation follows from this finite extension.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh audit259.py --check
hardware dependency: none
