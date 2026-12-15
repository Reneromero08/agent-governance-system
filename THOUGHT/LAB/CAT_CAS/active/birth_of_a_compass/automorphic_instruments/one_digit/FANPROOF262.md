# How far can a pair of zeros move without changing the recorded magnitudes?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fan262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Study](STUDY262.md) / [Initial challenge](COHERENT262.md) /
[Follow-up](FAN262.md) / [Sparse test](BASIS262.md)

## Scope and price of the instrument

Use the constructed finite wave $F_0$ of [Study 261](double261.py)
with a double zero at $z_0=.75+10i$. Fix the common gain to one
for this test. Work on the same $N=10240$ sites
$s_j=7+.87ij$, $0\le j<N$, at depth 27 with absolute
log-magnitude error $E=9.5\cdot10^{-6}/2^{27}$.
The integer on file is $10^{18}$ plus the nearest integer to
$10^{18}\log|F_0(s_j)|$. Any allowed log error may yield
that reading. The two noiseless logs need not round to the same
tick. Rounding alone would be a much stronger observation model.

Put $\lambda_p=\log(p/5)/2$ and $U_p(s)=e^{(7-s)\lambda_p}$.
The possible changes are

$$
W_v=E\sum_p v_p U_p,\quad F_v=F_0+W_v,\quad
v_p\in[-1,1]\ \text{real}.
$$

There are 139 split directions with $2p>4624$ inside the
frozen disk. Each changes the ordered weights of one conjugate
pair in opposite directions. There is no nonunit multiple in
the support. At real part seven the exact response per unit
weight is the signed real number computed by
[basis](offer262.py). Divide $Ev_p$ by it to change that
weight. All 139 full intervals fit the original weight box.
Other directions are fixed. These are admissible finite prime
products. No eigenform or arithmetic existence conclusion
follows. The upper price below uses this restricted model
and the specified tape. The two-world lower bound also applies
to a larger class containing both waves.

## The first prediction and its failure

In local coordinates $w=s-z_0$ write
$F_0=a_2w^2+a_3w^3+\cdots$. The mean of the two interior zeros
is analytic for small perturbations even at a double zero.
For a change $tU$ differentiate the contour integral of
$w(F_0+tU)'/(F_0+tU)$ and integrate the resulting derivative
by parts. Half the sum of the changes has first derivative

$$
L(U)=-\tfrac12\operatorname{Res}_{w=0}(U/F_0)
=\frac{(a_3/a_2)U(0)-U'(0)}{2a_2}.
$$

Here $U(0)$ denotes the value at $z_0$. For $U_p$ this gives
$L_p=U_p(0)(\lambda_p+a_3/a_2)/(2a_2)$. The sensor derivative
is $A_{jp}=\Re(U_p(s_j)/F_0(s_j))$. The first linear problem
maximized $c\cdot v$ for $c=\Re L/10^9$ with
$\|Av\|_\infty\le1$ and $\|v\|_\infty\le1$.

For any signed vector $y$ and any sensor limit $b$,

$$
c\cdot v=y\cdot Av+(c-A^\top y)\cdot v
\le b\|y\|_1+\|c-A^\top y\|_1.
$$

This is also an absolute bound by symmetry. The optimizer
suggested vectors only. [Direct verification](coherent262.py)
reconstructed the true matrix and objective with interval
arithmetic. With the proposed primal rounded to $10^{-10}$
and multiplied by $49999/50000$, the optimum at $b=1$
lies in $[.425132594340,.425141121430]$. Both signs of the
actual perturbation pass all 10,240 integer constraints. The
largest error is at most $7.0779599917\cdot10^{-14}$,
strictly below $E$. Every weight magnitude is below .503
among the 139 perturbed directions.

Each signed wave is independently translated to the reference
origin and checked by winding and local dominance. The grader
accounts for the whole rectangle, all 128 group circles on
each sign, and four disjoint root enclosures of radius
$10^{-10}$. Every cross-sign root distance is at least
.009139695467. The nearest cross-sign distance in the old
4549-only example was about .008278203. No common estimate
can match both new pairs at radius below .0045698477335.
Unlike the single-prime example this proof of a common reading
is only for the stated grid.

The midpoint separation is about .0000602753, with certified
lower bound .000060275071. The predicted .0001 displacement
[failed](coherent262.json). Optimizing the real derivative
alone cannot give an upper bound on finite complex motion.

## Covering every direction and paying for the Taylor remainder

For $|v_p|\le1$, $|U_p(s_j)|=1$, $|F_0(s_j)|>.99$,
the relative perturbation is at most $\tau=139 E/.99<1$.
If $F_v$ is consistent with the recorded integer, expand the
log ratio at the baseline. Pay for both rounding and the tail.

$$
\|Av\|_\infty\le
1+\frac{1/(2\cdot10^{18})+\tau^2/(2(1-\tau))}{E}
<1.000008.
$$

Only the retained observations need satisfy this bound if
using a subset. Gain one is essential to this particular
calculation. The loose cap is used for a check, the actual
rational expression for the [angular prices](fan262.py).

Take the eight projections
$\Re(e^{-ik\pi/8} L)$ for $0\le k<8$.
The nearest signed axis is within $\pi/16$ of any direction.
Divide the maximum of their absolute dual bounds by
$\cos(\pi/16)$. Restore the normalization $10^9 E$.
The result is $|L(W_v)|\le S=.000030681456$. Separately
bound the real and imaginary parts of $W_v(0)$ using two
more duals and take their Euclidean norm. This yields
$|W_v(0)|\le B=.000146282258$. All displayed upper bounds
are rounded upward. The [calculation](fan262.json) retains
the tighter internal values.

Weight both waves by $e^{3.3w}$ without changing their ratio.
The derivative identity bounds the weighted numerator on a
circle of radius $r$ by

$$
B+r(|3.3+a_3/a_2|B+2|a_2|S)
 + E\sum_p |U_p(0)|\,h_p^2 e^{h_p}/2,
\qquad h_p=r|3.3-\lambda_p|.
$$

Bound the weighted denominator below by $|a_2|r^2$ less the
absolute Taylor charges of orders 3 through 12, subtracting
the positive exponential tail from order 13. These bounds
prove two zeros in each circle for every feasible $v$ by
domination of the quadratic term, first for $F_0$, then for
$F_v$. The .048 circle fits inside the pilot disk, which
fits inside the .2 circle. Thus the group is the same.

| Radius | Baseline lower bound | Perturbation upper bound | Ratio upper bound |
| ---: | ---: | ---: | ---: |
| .048 | .006949067039 | .000165148948 | .023765628731 |
| .2 | .087822187473 | .000225820208 | .002571334353 |

On the larger circle put $q=\sup |W_v/F_0|$. Removing the
linear term from the [log integral](DISK262.md) costs at most
$r q^2/[4(1-q)]\le .000000331441$ for the mean of a pair.
This holds independently for each world. The upper bound
on separation of **any two admissible midpoints** is
$2(S+\text{remainder})$, rounded after calculation to
.000062025793. No symmetry between the two changes is needed.

For the single common transcript, returning $z_0$ under
this known-baseline promise achieves error at most
.0000310128965. The two witnesses force worst-case error at
least .0000301375355. This is a conditional radius interval
of relative width below 3 percent. The baseline information
was withheld from the blind reader, whose tilted bound is
necessarily assessed separately.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh fan262.py --check
hardware dependency: none
