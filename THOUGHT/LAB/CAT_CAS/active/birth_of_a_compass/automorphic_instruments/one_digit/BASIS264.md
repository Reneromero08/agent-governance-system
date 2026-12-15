# From log magnitudes to tilted complex bounds and mandatory observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Model and residue derivation](DUAL263.md) /
[General hit proof](CompassCover.lean) / [Results](STUDY264.md)

## A price applies to a whole set of readings

Keep the exact finite order-64 wave with known baseline $F_0$,
$s_0=.75+10i$ and $F_0(z)=a_2z^2+a_3z^3+\ldots$ in the local
coordinate $z=s-s_0$. The [baseline proof](double261.py) fixes
the double zero by an exact formula. For the 139 free outer
prime directions put $\lambda_p=\log(p/5)/2$,
$x_p=E\exp((7-s_0)\lambda_p)$ and
$U_v(z)=\sum_p x_p v_p \exp(-\lambda_p z)$.
Their doubles are outside the finite support. Vary
$v\in[-1,1]^{139}$, keeping all other coordinates fixed.
The wave is $F_0+U_v$. The observer seeks the midpoint $M(v)$
of the two complex zeros in $|z|<.2$, counted with multiplicity.
The target here is a Euclidean **diameter** in the complex plane.

For integer time $j$ let $s_j=7+.87ij$,
$G_j=F_0(s_j-s_0)$ and $A_{jp}=\Re(e^{-.87ij\lambda_p}/G_j)$.
At each queried time the log reading divided by its tick scale
$10^{18}$ differs from $g+\log|G_j+U_v(s_j-s_0)|$ by at most
$E=9.5\,10^{-6}2^{-27}$, rounding included. The unknown $g$ is
common to the entire column. The mathematical diameter argument
allows any such real gain. A transmitted integer has to fit
the declared signed 63-bit range.

Since $|G_j|>.99$, the log departure from its linearization
is at most $T=t^2/(2(1-t))$, $t=139E/.99$, by the absolute
series including the imaginary displacement. After subtraction
of the known baseline log and division by $E$, define the
relaxed feasibility test on $y$ by

$$\exists h:\ \|Av+h{\bf1}-y\|_\infty\le K,\qquad
K=1+(T+.5\,10^{-18})/E.$$

The half tick is a reserve. True waves already pass without it.
Centering the data only changes the free intercept. Any two
points in this relaxed set have a half-difference $d=(v-w)/2$
in the unit box with $\|Ad+h'{\bf1}\|_\infty\le K$. This
argument needs just the two signed inequalities in
[the Lean file](CompassCover.lean), used in each direction.
In particular the fitted surrogate can take the role of $w$.
Nonlinear compatibility of the surrogate would be required to
claim that it could have generated the data. We only return a point.

## What tilting a line buys

Let $C=10^9$ and
$L(d)=((a_3/a_2)U_d(0)-U'_d(0))/(2a_2)$. For the unit projection
at angle $\theta$ use $c^Td=\Re(e^{-i\theta}L(d))/(CE)$.
For any vector of integers $w$ of sum zero let $b=w/10^{12}$.
Insert $b^T(Ad+h'{\bf1})$ and subtract it again. Taking absolute
values gives the price

$$|\Re(e^{-i\theta}L(d))|\le CE(K\|b\|_1+\|c-A^Tb\|_1).$$

No exact row span assumption appears. Even an all-zero price
vector works if the full box price is paid. We may use fewer
than 139 sites because only projections need to be accurate.
The same calculation controls both components of $U_d(0)$.
Every integer vector is checked separately. LP optimality is
irrelevant to sufficiency. The solver chooses candidates only.

Intersect all midpoint strips. Their symmetric polygon is
bounded by the first three normals alone. A farthest point
occurs at a vertex. The [checker](angle264.py) takes both sign
choices for the second of each pair of lines and uses central
symmetry for the other two choices. It drops an intersection
only if an interval inequality proves that another bound
excludes it. Angles are distinct modulo $\pi$. A rounded
direction from the farthest corner proposes one more line.
The rounding affects selection only. We reprice that line
and cover the new polygon independently.

Let $S$ bound the polygon radius and $W$ the modulus from the
two value strips. The [residue calculation](jet263.py) and
[proof](DUAL263.md) apply directly to this pair. On $|z|=.2$,
$F_0$ has a proved boundary margin after multiplication by
$e^{3.3z}$. Every box perturbation satisfies $|U_v/F_0|\le b_0<.1$
and the half-difference satisfies $|U_d/F_0|\le q$ there.
Each perturbed wave therefore has exactly two roots in the disk.
For $A_v(z)=z^2 U_v/F_0$ the midpoint offset is

$$M(v)=\sum_{n\ge1}\frac{(-1)^n}{2n}[z^{2n-1}] A_v^n.$$

The first difference term is bounded by $2S$. Charge orders
2 through 6 by the absolute coefficient bounds from the two
moments, and the tail by $.2q b_0^6/(1-b_0)$. This gives a
uniform diameter. A reported center uses the order-ten expansion
at a verified surrogate. Its own rounding and tail cost two
more ticks. The comparator here is a true midpoint. When
comparing two approximate adversarial midpoints, pay **four**
ticks. The independent direct grading includes a separate
root enclosure error.

## Why the cover charges distinct observations

Use one complete, fixed column of nearest integer readings of
$1+\log|G_j|$ as the baseline path. At each node of the proof
take box vectors $v,-v$ and gains $1+Eh,1-Eh$. They can give
the same baseline answers on any set of sites satisfying

$$E|A_jv+h|+T+.5\,10^{-18}<E.$$

The absolute bound on perturbations holds at all 10,240 sites.
Off the queried path each world can use its own honest rounded
readings. The common path is also a valid baseline on its own.

Let $D=10^8$. The [bank](wall264.py) rounds $DA$ to the nearest
integer with interval checks. The proposal integers $Dv,Dh$
define the worlds exactly. If the absolute integer dot product,
including intercept, is at most $.99999D^2$, then
$|A_jv+h|\le.99999+139/(2D)$. The program checks the entire
log inequality above in rational arithmetic. Every partial
sum fits signed 64 bits by $(2\cdot139+143)D^2<2^{63}$.
The tree uses the larger exception set $R$ with dot magnitude
above $.99998D^2$ so that the granted blocks have a guard band.
Membership and disjointness are rechecked from scratch. Only
the stamped integers and analytic bounds matter to the checker.

Fix the **entire** sequence $s$ queried by any deterministic
observer on that path, including any repetitions. If it never
hits $R$, both worlds have exactly the same answers at every
query and the reader follows the same path. Whenever the
midpoints are farther apart than the target, that path cannot
guarantee the requested diameter. Thus every successful $s$
hits $R$. This is a necessary condition only.

Suppose a proof node has already granted all of $P$. Take
$R$ disjoint from $P$. Pick any hit $i$ in $R$ and grant an
entire block $B$ containing $i$. If every child forces $d-1$
distinct hits outside $P\cup B$, prefixing $i$ yields $d$
distinct hits outside $P$. The order of this proof need not
agree with the order of acquisition. The next $R$ need not
be contained in the previous one. The Lean proof constructs
a list of fresh hits contained in $s$ and bounds its length.
It also checks that agreement along a terminating decision
path preserves the queried sites. This argument concerns
deterministic worst-case guarantees. It supplies no probability
bound for a randomized policy allowed to fail sometimes.

[The checker](cover264.py) rebuilds each grant by splitting
sorted $R$ in consecutive blocks of nearly equal size and
verifies **every** child. It checks all 39 pairs used by the
proof with the order-ten series and, independently, by
[enclosing both displaced roots](grade261.py) of each wave.
The Lean theorem checks the combinatorial inference given
the hit premises. Numerical interval checks and the analytic
argument establish those premises outside the kernel.

[The reuse check](reuse264.py) separately drops the tree
structure and asks whether a short hitting list exists.
If a possible site hits a subset of what another hits on all
remaining masks, substitution cannot cost an extra observation.
That is the only nontrivial pruning. A returned list must be
tested on every original mask. A short hitting list can refute
a proposed stronger proof from this bank alone. It cannot
supply a recovery guarantee.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay264.py --check
hardware dependency: none
