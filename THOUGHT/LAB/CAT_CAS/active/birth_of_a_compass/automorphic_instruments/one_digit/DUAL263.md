# How the measurements bound a complex zero and a midpoint

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Findings](STUDY263.md) / [Input comparison](CONTOUR260.md) /
[Analytic pair](FANPROOF262.md)

## From signed measurements to a complex disk

Use the normalized order-64 finite wave and its previous error model.
Put $\lambda_m=\log(m/5)/2$ and
$F(s)=1+\sum_m \beta_m\exp((7-s)\lambda_m)$.
All coefficients are real. There are 620 independent coordinates and
647 derived coefficients. At $s_j=7+.87ij$ the input is
$y_j=g+\log|F(s_j)|+\eta_j$. One unknown constant $g$ is shared
within each column. The noise cap includes rounding. Write
$E=9.5\,10^{-6}/2^{27}$. The archive uses $1.01 E$ at fine depth
and eight times that cap at coarse depth. Gain cannot vary by site.

Keep the previous comparison, disk census and fitted coordinates.
For the precise [product lift](posterior260.py) one has

$$
\delta=\beta-\hat\beta=Tu+Q(u)+d,\qquad |u_i|\le h_i=\gamma v_i.
$$

$T$ is the derivative at the fit. The products are exactly quadratic.
For every odd supported $m$ and allowed $k$, the mixed term at
$m2^k$ is $u_m u_{5\cdot2^k}$. The extra term at 2560 is
$u_{80}(u_{160}-u_{40}/128)$. The actual archive assumes an
additional defect $d$ supported on **derived** entries with
$\|d\|_1\le4\,10^{-15}$. The earlier comparison includes this
defect divided by .61 in the log budget used to obtain $h$.
The independent table check and interpretation are in
[Study 260](STUDY260.md). The signed calculation is conditional on
these same input bounds. It never estimates them from a graded zero.

Let $Q_m^+$ bound the absolute quadratic change at $h$ and let
$B=\sum |T_{mi}|h_i+\sum Q_m^++4\,10^{-15}$. Write
$\phi_{jm}=\exp(-.87ij\lambda_m)$ and
$A_{jm}=\Re(\phi_{jm}/\hat F(s_j))$. Since $|\hat F|>.62$,

$$
r=y-\log|\hat F|=g{\bf1}+\eta+A\delta+H,\qquad
\|H\|_\infty\le (B/.62)^2/(2(1-B/.62)).
$$

This uses the complex log series at the fitted value before taking
real parts. For a complex location $s$ put $c_m=\exp((7-s)\lambda_m)$.
Take a complex row $w$ with $\sum w_j=0$, set $l=c-w\widetilde A$
and assume $|A_{jm}-\widetilde A_{jm}|\le3\,10^{-6}$.
Then, with ordinary transpose and no complex conjugation,

$$
 c\delta=wr-w(\eta+H+(A-\widetilde A)\delta)+l\delta .
$$

The last term costs at most

$$
 \sum_i|(lT)_i|h_i+\sum_m|l_m|Q_m^+
 +4\,10^{-15}\max_{m\ {\rm derived}} |l_m|.
$$

For a one-sided real projection apply the identity to its real $c$
and any real zero-sum $w$. The other terms have upper price
$w\tilde r+e\sum |w_j|$, with $e$ the sum of the observation cap,
the log tail, $3\,10^{-6}B$ and the $6/2^{60}$ residual allowance.
Subtracting a common residual origin costs zero. The reference to the
first entry cancels exactly, including its own rounding. A common
offset was added back during the arithmetic check. The previous
nonzero-sum weights in the analytic control fail this equality test.

[The first design](signed263.py) uses the same complex row on 16 lines
modulo $\pi$. It projects both parts of $wr$ and the row onto each
line, uses the absolute signed shift or the old residual half-span,
then divides the largest sensor price by $\cos(\pi/32)$. The lifted
term is charged separately in modulus. Trigonometric projections
of integer rows use nearest ticks at $2^{-22}$ with the half-unit
error on each component paid explicitly.

[The registered repair](TILT263.md) permits 32 independent rows,
one for each ray of a full turn. Form a floating projection onto
the approximate affine equations for $w$ and alternate it with
soft thresholding. The shifted objective moves the input to the
threshold by a multiple of the centered residual. The control
omits that shift. Both versions recheck all signed prices.
For each ray take the lowest **verified** upper price over steps
0, 1, 2, 4, 8, 16, 32 and 64. Each bound holds simultaneously
for every wave consistent with the same observations. Data-dependent
choice among them is valid. Even a negative upper price is meaningful
on one side. Divide the largest of the 32 final prices by
$\cos(\pi/32)$. Every complex value points within $\pi/32$ of a ray.
Neither convergence nor optimality of the optimizer is required.

To extend from center to circle, the previous joint error $J$ at real
part .5 includes the direct table charge. Moving a distance $\rho$
adds at most $J(\exp(3.42\rho)-1)$ by the exponential series. The
[degree-140 comparison](contour260.py) with an additional price tick
then requires strict dominance of the linear Taylor term over
constant, higher terms and both uncertainty costs. The circle stays
within the old one-root disk, which preserves the root identity.
A failed check falls back to the previous certificate. Angular rays
cover the center price. The analytic variation bound covers every
point of the circle.

### Numerical checks

[Grid arithmetic](grid263.py) uses phase scale $P=2^{22}$ and
coefficient scale $V=2^{30}$. The complex phase error from two
rounded factors and final rounding is below
$2/V+1/V^2+.71/P<1/P$. The error in the wave used for the
derivative is at most $.38/P+(1+1/P)1267/(2V)<7\,10^{-7}$.
The reciprocal perturbation is bounded by this error divided
by the product of the two lower magnitude bounds. Add $2/2^{28}$
for the reciprocal and the final phase and entry rounding.
The rational checks in the program give less than $3\,10^{-6}$ per
log derivative entry. No bound on a derivative of that derivative
is used. The two reversed phase signs cancel under the real part.

The intermediate reciprocal uses 28 fractional bits. The **final**
matrix has entries strictly smaller than $2P$ in integer units.
Integer phase products fit signed 64-bit words. Every absolute
dot sum used with binary64 integers is bounded by $PV$ or
$2P\,2^{29}$, both below $2^{53}$. Each price row is quantized
on a common dyadic scale and repaired at site zero before pricing.
Integer residual products use unbounded integers. The direct audit
compared 20,272 complex quotients at eight sites including block
seams and 196 long dot products. These are regression controls.
The deterministic bounds apply to all sites.

## The constructed subfamily with free gain

Put $s_0=.75+10i$ and center coordinates at $s_0$.
[The exact baseline](double261.py) has $F_0(z)=a_2z^2+a_3z^3+\cdots$
with $a_2\ne0$. Keep the 139 real box coordinates of
[the outer-prime construction](offer262.py). They are large
enough that their doubles lie beyond the finite support.
All other coordinates and the baseline are known. Write

$$
F_v=F_0+U_v,\quad U_v(z)=\sum_p x_p v_p e^{-\lambda_p z},\qquad
x_p=E\exp((7-s_0)\lambda_p),\quad |v_p|\le1 .
$$

This branch uses the exact finite product and cap $E$.
The two quantities priced by the reader are $U_v(0)$ and

$$
 L(v)=\frac{(a_3/a_2)U_v(0)-U'_v(0)}{2a_2}.
$$

$L$ is the first variation of the midpoint. Ten scalar targets
are its eight projections at multiples of $\pi/8$ and both real
components of $U_v(0)$. The program scales out $CE$, $C=10^9$.

### Exact simultaneous tangent cost

With $G_j=F_0(s_j-s_0)$ use $A_{jp}=\Re(\phi_{jp}/G_j)$.
The normalized tangent problem is to estimate $c^T v$ from
$Av+h{\bf1}+\xi$, $h$ free, $|\xi_j|\le1$. For each objective form
the square basis $B$ of selected rows of $[A,{\bf1}]$ and their
sign vector $s$. [The interval verifier](opt263.py) encloses

$$
 (v,h)=B^{-1}s,\qquad y=B^{-T}(c,0).
$$

In all twenty bases $v$ is strictly within the box, all unused
sensor inequalities are strict and $s_i y_i>0$. The last dual
equation gives exact zero sum. The linear estimator has worst
error at most $\sum|y_i|$. The opposite primal worlds with
opposite gains and cancelling noise produce **the same zero
transcript** and attain that bound. Hence it is minimax even
among nonlinear decision rules for this linear observation model.

Omitting an active sensor $j$ allows a step along $s_j B^{-1}e_j$.
All other active readings are unchanged. Half the smallest inactive
or box margin divided by a common bound for the change per unit step
keeps the other constraints feasible. The bound is $100/99$ times
the maximum column one-norm of the inverse, including the gain
entry. The objective increases by the step times $s_jy_j$.
Negate the new primal point and gain to obtain another pair
on the identical all-zero transcript of all remaining sites.
A deterministic adaptive reader must therefore query every site
in the union along this one path to attain *every component's
own exact optimum*. Reading the union suffices. The two grids
give 363 of 384 and 656 of 10,240 sites. This is a query count
with exact processing. Rounded prices for the finite task
are checked separately.

The stronger statement for one unweighted maximum loss fails.
[The rational example](check263.py) uses two variables, a free
offset, rows $(0,0),(3,-1),(3,1),(1,3)$ and targets $(3,0)$
and $(1,1)$. Removing the last site raises the second optimum
from 1 to $4/3$. The first stays 2. The maximum stays 2 too.

### From a tangent to any observed tape

For each selected row $|G_j|>.99$. Let
$t=139E/.99$ and $T=t^2/(2(1-t))$. The nonlinear log displacement
differs from $E Av$ by at most $T$. When two worlds produce the
same tape, their half-difference $d=(v-w)/2$ obeys the unit
box and $|Ad+h{\bf1}|\le 1+T/E$ for a suitable real $h$.
Include a further $0.5\,10^{-18}/E$ to cover comparisons against
a rounded nominal column or a fitted surrogate. For any **integer
zero-sum** price after rescaling, a valid scalar upper width is

$$
 CE\left[\left(1+\frac{T+0.5\,10^{-18}}{E}\right)\|y\|_1
       +\|c-A^Ty\|_1\right].
$$

Intersect the midpoint strips and check the farthest vertex.
Denote its radius by $S$. The two value strips give $W$ by
the Euclidean norm of their widths. Thus $|L(d)|\le S$,
$|U_d(0)|\le W$. The [earlier circle estimate](fan262.py)
multiplies numerator and denominator by $e^{3.3z}$. At
$R=.2$ it verifies that the quadratic term of the baseline
dominates the tail. There are exactly two zeros there.
It gives a boundary margin of at least .087822187473.
With $H_v=U_v/F_0$ the full box obeys $|H_v|\le b<.095$ on
the circle from the sum of absolute terms. The same test on
$d$, using $S,W$ for its first two coefficients, bounds
$|H_d|\le q$. Both inequalities are uniform. Each perturbed
wave still has exactly two zeros inside by Rouche's theorem.

### Why a small part of the expansion suffices

Define $A_v(z)=z^2H_v(z)$, analytic on the closed disk by
the baseline count. The midpoint offset $M(v)$ is half the
sum of the two local roots, counted with multiplicity.
By the argument principle, subtract the baseline and integrate
the logarithmic derivative by parts. The ratio $1+H_v$ has
a single-valued log near the circle since $b<1$. Its series
converges uniformly there. Residues give

$$
 M(v)=-\frac1{4\pi i}\oint\log(1+H_v)\,dz
     =\sum_{n\ge1}\frac{(-1)^n}{2n}[z^{2n-1}]A_v^n.
$$

For $M(v)-M(w)$ factor the difference of powers as $2 A_d$
times the sum of $n$ mixed products. If $B,D$ are coefficientwise
absolute majorants of $A_v$ for all prior worlds and $A_d$ for
half-differences respectively, the order $n$ price is at most
$[z^{2n-1}]D B^{n-1}$. The first term is bounded by $2S$.
On the circle the order $n$ price is also at most $Rq b^{n-1}$.
Use coefficients through order six and pay $Rq b^6/(1-b)$ for
everything higher. This retains the quadratic interaction with
the unknown mean. Expanding at that mean and silently using the
baseline derivative instead would miss this interaction.

[The coefficient verifier](jet263.py) divides $z^2$ by $F_0$,
checks the product through degree 11, and forms
$g_k(l)=[z^k]e^{-lz}z^2/F_0$. For the prior take the maximum
sum of absolute real projections of $x_p g_k(\lambda_p)$ over
64 lines, divided by $\cos(\pi/128)$. To tighten $D$, use the
complex tangent $\alpha+\beta l$ of $g_k$ at the middle frequency
and keep every remainder $\rho_p=g_k(\lambda_p)-\alpha-\beta\lambda_p$.
The two moments already paid for satisfy

$$
 \sum_p\lambda_p x_p d_p=-(a_3/a_2)U_d(0)-a_2[z]A_d.
$$

Consequently a valid price is

$$
 |\alpha-\beta a_3/a_2|W+|\beta a_2|\,2S+
 \sup_{|d_p|\le1}\left|\sum_p x_p d_p\rho_p\right|.
$$

Pay the final real box by the same directional cover. No
convexity, independence of the coefficients or favorable
phases are assumed.

### A point estimate and its limit

[The reader](pick263.py) centers the charged integers, subtracts
the known baseline log differences and divides by $E$.
It proposes a box point and free intercept minimizing the
largest residual and accepts only if interval arithmetic
certifies the relaxed strips with the half-tick allowance.
The true point is feasible before that allowance. For a true
point and an accepted surrogate the same half-difference bound
therefore holds. The surrogate need not generate the tape.
The formula for $M$ through order ten leaves a tail of at most
$R b^{11}/(22(1-b))$. At $b\le.1$, two ticks of $10^{-12}$
cover it and rounding the two coordinates. Add these two ticks
to the uniform diameter for the reported radius.

This gives a constructive finite fallback in principle. Centering
the first equation bounds the fitted intercept of a true solution
by $139/.99+1+T/E<142$. Rounding all 140 variables to a grid of
$10^{-12}$ within their intervals increases each residual by
at most $(139/.99+1)5\,10^{-13}$, much less than the reserved
half tick divided by $E$. A finite search with interval upper
tests could find such a point. The working implementation uses
one numerical proposal and abstains if verification fails.
No worst-case running time or optimal point radius is claimed.
The adversarial diameter only lower-bounds worst point error
by half its value.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay263.py --check
hardware dependency: none
