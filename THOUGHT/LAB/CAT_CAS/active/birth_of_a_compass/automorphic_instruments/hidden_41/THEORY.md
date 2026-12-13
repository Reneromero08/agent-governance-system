# When are two measurements enough?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states

Imagine two missing weights, $x$ and $z$. A single reading can
confuse a change in $x$ with a change in $z$. We need sites that
respond differently to the two weights. How much does that help?

## A design guarantee before looking at a reading

Fix a finite list of equations $y_i=A_i x+B_i z+e_i$, with known
$|e_i|\le h_i$. Here $h_i\ge0$, $B_i\ne0$, and at least two
ratios $A_i/B_i$ differ. The two weights are unrestricted. Every
combination of errors in the box is possible. This is a deterministic
assumption, with no probabilities. Write

$$m_i=y_i/B_i,\qquad s_i=A_i/B_i,\qquad w_i=h_i/|B_i|.$$

For **estimating $x$ alone**, the smallest uniform error any rule
using all readings can promise is

$$R=\min_{s_i<s_j}\frac{w_i+w_j}{s_j-s_i}.$$

Choose an attaining pair and report $(m_j-m_i)/(s_j-s_i)$. The
unknown $z$ cancels. By the triangle inequality its absolute error
is at most $R$. Clearing denominators gives exactly the determinant
score in [the registration](PROTOCOL.md).

To see why even a nonlinear observer cannot guarantee less, give
it **zero at every site**. At $x=R$, the possible $z$ values for
each site are the intervals $[-s_iR-w_i,-s_iR+w_i]$. Every left
endpoint is at most every right endpoint because
$R(s_j-s_i)\le w_i+w_j$ for all ordered pairs. Their largest left
endpoint $z_*$ belongs to them all. Both $(R,z_*)$ and $(-R,-z_*)$
therefore fit exactly the same readings. Any answer on those readings
misses at least one of these possibilities by $R$ or more.

This proof works over the reals. [Placement.lean](Placement.lean)
establishes both inequalities over the rationals, given the active
pair and all ordered inequalities. [verify.py](verify.py) checks
those conditions for each of the 523 **decimalized** designs,
constructs the two indistinguishable states with exact fractions,
and runs the Lean kernel and FormalGen receipt audit. The values
supplied to that proof are fixed responses and putative limits.
Accuracy of a Bessel integral or the size of an actual omitted tail
requires separate evidence. This is an instance of bounded-error
[optimal recovery](https://arxiv.org/abs/2004.00192). No priority
claim is intended.

## After a reading the question changes

For distinct slopes, eliminate $z$ again. Each pair $s_i<s_j$
gives an interval for $x$,

$$I_{ij}=\frac{m_j-m_i+[-w_i-w_j,w_i+w_j]}{s_j-s_i}.$$

Their intersection is **exact**. For any $x$ in it, all intervals
$[m_i-s_ix-w_i,m_i-s_ix+w_i]$ for $z$ overlap pairwise, so their
largest lower endpoint works. Equal slopes require the additional
test $|m_i-m_j|\le w_i+w_j$. An empty intersection falsifies the
box or the model for this reading. A nonempty intersection alone
does not establish that the true state is in it.

For slopes $(0,1,2)$ and limits $(1,1,1)$, the optimal pair is the
two endpoints and $R=1$. With readings $(0,2,0)$ those endpoints
allow $[-1,1]$. The first two sites require $x\ge0$, and the last
two require $x\le0$. Together they force $x=0$ and $z=1$.
A third measurement can settle a **particular** case exactly.

## What would break this interpretation?

* If the normalized errors all equal the same unknown shift, it
  cancels along with $z$. The independent box can vastly overstate
  uncertainty. In the actual experiment the same omitted prime
  contributes at many sites. A common shift is only an example.
* When all slopes agree, changes in $x$ can be absorbed in $z$.
  If $B_i=0$ and $A_i\ne0$, that site measures $x$ directly and
  should be handled before division.
* Bounds on $x,z$ or restricting alternatives to genuine modular
  states can exclude the two worst-case witnesses. Clipping happens
  only for point scores in this trial. The proof covers raw estimates.
* The best pair for $x$ need not be best for $z$. For example, take
  $(A,B,h)$ equal to $(-1,1,2),(1,1,1),(3,1,2)$. In lexicographic
  pair order the $x$ radii are $3/2,1,3/2$ and the $z$ radii
  are $3/2,2,5/2$. The best pair changes with the question.
* Choosing by the best worst-case guarantee does not imply the
  smallest mean error. Evaluating every design site also costs work.

carrier: catalytic_tape
geometry: two reflection sites with different responses to the next prime
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
