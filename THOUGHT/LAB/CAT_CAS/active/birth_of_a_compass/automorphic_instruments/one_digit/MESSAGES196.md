# What can a sensor say in one message?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_alphabet196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**A bit can tell the observer which half of its uncertainty to
discard only if the sensor can tell those halves apart.** In
the [196–198 experiment](BAND196.md), all 14 ambiguous packets
admitted a successful bit from a sensor that could inspect all
twelve original weights at high precision. Only five admitted
a successful bit about any one weight. This page derives the
rule for a general number of replies and then tests it on those
same packets.

## A sharp criterion for any number of replies

Fix everything already observed. Let $v$ be the sensor's private
reading. Suppose each reading admits a nonempty bounded set of
scalar targets, with extremes $l(v),h(v)$. Holes inside that
range are harmless for worst absolute error. Assume the joint
set is compact in finite dimensions for attainment. Let
$L,U$ denote the overall extreme targets and write

$$ W=U-L,\qquad G=\max_v(h(v)-l(v)). $$

Here $W/2$ is the price of silence. $G/2$ is the error floor
even if the sensor discloses the full reading. Let $D_m$ be
twice the smallest possible worst absolute error when there
are $m\ge1$ available messages. Allow any deterministic encoder
of the reading and decoder of the message.

For a proposed diameter $d$, put an arrow from $u$ to $v$ when

$$ l(u)+d<h(v). $$

A self-loop is allowed. If an observer's error never exceeds
$d/2$, its answer at $v$ must be strictly larger than its answer
at $u$ along every arrow. Thus a walk of $m$ arrows rules out
$m$ messages.

Conversely, if no such walk exists, label each reading by the
length of the longest walk ending there. Length zero is always
possible. These labels are in $0,\ldots,m-1$ and increase
strictly along arrows. For any two readings with the same
label, the upper endpoint at either is at most $d$ above the
lower endpoint at the other. Therefore the entire class fits
inside an interval of length $d$. Return the midpoint of its
extremes, using infimum and supremum if needed. This proves
sufficiency for arbitrary sensors. Ties at the tolerance work.

Equivalently, choose $m-1$ readings independently. Write $x_i$
for a possible high value at reading $i$, $y_i$ for a possible
low value at that **same** reading. Set $y_0=L$ and $x_m=U$.
Then

$$ D_m=\max\ \min_{1\le i\le m}(x_i-y_{i-1}). $$

Indeed a walk can always start and end with readings attaining
the global extremes. Conversely such a chain with every gap
above $d$ gives a walk. Optimization can use pairs of feasible
targets directly, so compactness gives a maximum. For a polytope
and linear sensors this is a linear program. Introduce a common
lower bound on the gaps and maximize it. Repeated readings
are allowed.

## When does the simple formula work?

Summing all $m$ gaps cancels the intermediate terms except
the uncertainty retained at each reading. Consequently

$$
D_m\le H_m=G+\frac{W-G}{m}.
$$

For equality every internal pair must have width $G$ **and**
every gap must be $H_m$. This statement is exact in both
directions. The required internal pairs must start at

$$ y_i=L+i\frac{W-G}{m},\quad i=1,\ldots,m-1. $$

Suppose now that the joint set of readings and targets is
convex. The centers of pairs of width $G$ then form a closed
interval $[A,B]$. To see this, mix two such pairs with the
same mixing fraction for their upper and lower members. The
result still shares a reading within the pair and still has
gap $G$. Thus for $m\ge2$ it is enough to test the first and
last required centers:

$$ D_m=H_m \ \Longleftrightarrow\
 \max\{A-L-G/2,\ U-G/2-B\}\le (W-G)/m. $$

If the left side of the inequality is zero, this works for all
message counts. Otherwise divide $W-G$ by that deficit and
take the floor. This gives the largest alphabet for which
equality holds, with one always included. Beyond that point
the optimal error is **strictly smaller** than the simple
estimate. A failure of equality can be good news.

## An explicit counterexample

Take a reading $-5\le v\le5$. In the first system the smallest
target is $v-5$ and the largest is $v+5$. In the second take
the convex hull of $(-5,-10),(0,-5),(0,5),(5,10)$ in the
reading-target plane. In both systems $W=20$, $G=10$.
Both have $D_2=15$. In the first system the widest intervals
occur at all readings, so $D_3=40/3$. In the diamond the widest
interval occurs only at zero. There $D_3=12$.

For the diamond, answer $-4$ for $v\le-1$, $4$ for $v\ge1$,
and zero in between. The largest absolute error is six.
The walk $-5,-1,1,5$ has all three gaps equal to twelve, so
no smaller diameter works. The [finite enumeration](t196_alphabet_audit.json)
uses just those four readings to check this lower bound.
Their restricted binary diameter is 12. The full diamond also
includes zero, which is necessary for its larger binary cost.

## Computing an optimal bit

For $m=2$, maximize $\min(x-L,U-y)$ over pairs with identical
readings. It suffices to impose $x+y=L+U$. When the two gaps
differ, mix both solutions toward the same feasible extreme
until the gaps agree. This increases the smaller gap. Thus
the program in [the implementation](mixed196.py) maximizes
$x-L$ under one extra linear equality.

Write the underlying constraints as $X\theta+Bz=b$ with
$|z_j|\le1$ and let the target be the third coordinate of
$\theta$. Share the first twelve errors $v$ across both
copies. For optimal dual rows $p,q$, the unbounded parameters
require $X^Tp=\alpha e_3$ and $X^Tq=-(1-\alpha)e_3$.
Put $u=B^Tp$, $w=B^Tq$, and let $J$ be the shared indices.
For any feasible target $t$ at reading $v$,

$$\begin{aligned}
 \alpha(t-L)&\le p^Tb-\alpha L+\sum_{j\notin J}|u_j|
                     -\sum_{j\in J}u_jv_j = a(v),\\
 (1-\alpha)(U-t)&\le q^Tb+(1-\alpha)U+\sum_{j\notin J}|w_j|
                     -\sum_{j\in J}w_jv_j = b'(v).
\end{aligned}$$

The sum of the two upper bounds is at most the dual diameter
$D$ by maximizing over the shared box. A pair that attains the
dual diameter proves $D=D_2$. When $D<W$, applying these bounds
at the two extremes gives $\max(\alpha,1-\alpha)W\le D$, so
both weights are positive. Send the lower message exactly
when $a(v)\le\alpha D$. Return $L+D/2$ or $U-D/2$ accordingly.
If $D=W$, silence is just as good.

Releasing a shared coordinate increases the dual certificate by
$|u_j|+|w_j|-|u_j+w_j|$. Removing small contributions first
gives a cheaper sufficient query at a given tolerance. Another
dual could need fewer readings. The [previous state 22](t196_alphabet_audit.json)
admits a nine-input certificate this way, even though each
single input had a [strong collision](t194_bit.json).

## Evidence on the fourteen packets

In these cases $q=-p$ exactly, so doubling $p$ gives a
unit-normalized dual row. For a maximum-gap pair the unshared
errors with nonzero cost take opposite boundary signs. The
remaining 13 free error differences and four parameter
differences solve a nonsingular system. The [implementation](alphabet196.py)
checks that the half-difference produces $G/2$ and that
$W+G=2D_2$. Holding the half-difference fixed at $\delta$
leaves the mean errors bounded by $1-|\delta_j|$. We solved
for the two attainable center extremes and lifted each back to
two feasible solutions. This also demonstrates attainment of
$G$. Every calculation uses the exact rational values of the
stored decimal linear systems.

The [plan](ALPHABET196.md) followed inspection of the binary
duals. It preceded the [extremal calculations](t196_alphabet.json).
All three predictions passed. The count below is the number
of packets on which the simple formula is exact.

| Possible replies | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sharp cases of 14 | 14 | 14 | 13 | 12 | 11 | 8 | 7 | 2 |

The largest sharp alphabet ranged from 3 on packet 23 to 40
on packet 16, using zero-based packet indices. The [audit](verify_alphabet196.py)
checks every required center at the largest sharp alphabet
and checks failure at the next integer for each packet. It
does not compute all optimal diameters beyond those cutoffs.

[Lean](Mixed.lean) checked the mixed binary certificate and
obstruction. The [ordered-message proofs](Alphabet.lean) check
the walk and rank equivalence for arbitrary relations, rational
within-class width and walk bounds, and the diamond example.
[FormalGen](t196_alphabet_audit.json) checked the latter source.
The convex center criterion and its application to linear
programs are derived here. No nonlinear error envelope for
Maass forms follows from the rational identities.

carrier: catalytic_tape
geometry: ordered messages and the attainable centers of maximum ambiguity
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B verify_alphabet196.py --check
hardware dependency: none
