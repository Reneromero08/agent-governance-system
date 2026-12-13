# When does knowing one wave reading settle a question?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh theory218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**A single changed reading can reverse the answer even when
the other six are known exactly.** This happened at five
different packet and site combinations. Those reversals give
lower bounds on how many readings are necessary. Matching
upper bounds settle the cost for three decisions the guide
left open.

These are [retrospective tests](QUESTIONS218.md) on the
[exploratory intervention](INTERVENTION218.md). They concern
a finite product with just its final weight free in $[-2,2]$.
The weights before it remain fixed. A reading is the pair
of numerical targets at one site, one per mesh. Other targets
can move independently in the [original uncertainty disks](DISC214.md).
The [underlying experiment](BAND218.md) has a separate
prospective score.

## One question about the seven readings

Ask whether **some** last weight makes the gas readings agree
to strictly better than 10 ppm. The target vector determines
the answer. Two different target vectors can both admit a
solution without admitting the same weight. In each passing
case below a common witness worked for all remaining targets,
a stronger result than the question required.

| Packet | Last prime | Direct answer | Necessary and sufficient readings | Determined subsets | Ambiguous subsets |
|---:|---:|---|---|---:|---:|
| 2 | 137 | Yes | $t=100$ | 64 | 64 |
| 7 | 139 | Yes | $t=50,100$ | 32 | 96 |
| 12 | 163 | No | $t=5,100$ | 32 | 96 |

Here $t$ labels $s=2.5+it$. The other readings are at 3.5
and 4.5 on the real line and $t=1,20$. The seven disclosure
bits have $2^7=128$ subsets **per case**. All 384 subset
decisions were resolved. This total is three seven-dimensional
Boolean cubes counted together. Its numerical equality with
the order of the signed permutation group on four ports
carries no group-theoretic implication.

### What makes the lower bounds exact?

For a candidate target vector with the opposite answer,
mark every site at which it differs from the observed vector.
A collection of disclosures determines the answer exactly
when it hits every such difference set. Otherwise a vector
with the opposite answer still matches every disclosure.
[Disclosures.lean](Disclosures.lean) proves both directions.

The [witnesses](t218_questions.json) change exactly one site
at a time. For instance, changing only $t=50$ on packet 7
makes every proposed weight fail somewhere. Changing only
$t=100$ can do the same. Every sufficient set must therefore
include both sites. Conversely, disclosing those two values
on both meshes makes $x$ about $-1.092008$ work for all
remaining permitted targets. The exact fraction is in the
record. Packet 2 has a common witness near $1.428818$.
A numerical search proposed alternative targets. The checks
use their stored rational values, the original radii and
outward bounds for the products.

At packet 12, one mesh at $t=5$ requires approximately
$x>1.798130$, while another at $t=100$ requires approximately
$x<1.796032$. More precisely the certified gap exceeds .00209.
Disclose just these two sites and the opposite demands already
rule out a solution. Changing either one alone, while holding
the other six fixed, gives a passing example. Asking only
at $t=100$ works for one of the three cases. That reading
is necessary in all three.

For each row, every superset of the displayed set suffices.
Every other subset admits both answers. The largest ambiguous
subsets have six sites. The masks in the record use order
$3.5,4.5,1,5,20,50,100$, with the first two real arguments
and the last five imaginary parts. A set bit means disclosed.
The masks 64, 96, 72 are the unique minimal sufficient sets.
There are no undecided subsets. This is the cost at **these
answers** and gives no guarantee of finding them at that
cost before seeing any replies.

## A general asymmetry

Consider a finite family of intervals of allowed weights.
If the family has empty intersection then one member is
empty or two of them have empty intersection. This is the
one-dimensional case of [Helly's theorem, Theorem A12.3.1](https://people.cs.uchicago.edu/~laci/REU07/a12.pdf#page=5).
Take a site with the largest lower endpoint and one with
the smallest upper endpoint. A strict pass requires the
first endpoint to be below the second. Showing the two
offending readings certifies failure, however the others
are filled in.

For success the cost can be arbitrarily large. Suppose
$n\ge2$ sites each give $(-1,0)$, and any one can instead
give $(0,1)$. All intervals are individually nonempty.
Every undisclosed site could still break the intersection.
All $n$ answers are necessary at the original vector.

[IntervalQueries.lean](IntervalQueries.lean) proves this
bound and example for open rational intervals. A strict
continuous test over a closed design range with nonzero
width can be checked on the interior for **existence**.
A passing endpoint also passes just inside. The numerical
tests retain closed design bounds and use outward estimates
of any irrational roots. The reduction to intervals assumes
nonnegative curvature for the cleared quadratic losses.
A two-site bound for one endpoint does not imply a two-site
bound for ruling out an entire menu of ten endpoints.

The Lab has used related hitting sets for
[joint sampling](../../joint_sampling/LOCAL.md) and
[interval covers](../../two_paths/AUDIT.md). Here the
objects to hit are changes in gas targets that reverse an
answer. The target alternatives need not correspond to a
realizable spectrum. A smaller physical model of uncertainty
could remove some of these alternatives and reduce the cost.

## A test for the next band

After seeing the outcomes, I tried the following rule on
the original guide fields. If a single smaller-tolerance
test is already impossible, ask for the first such site.
Otherwise ask for the sites attaining the two ends of the
larger-tolerance interval, breaking ties by site order.
Ignore an end determined solely by the design range.
[The retrospective result](t218_theory.json) matches the
three minimal sets exactly. The procedure could fail to
resolve a decision, ask an unnecessary question or see no
open cases on another panel. A prospective run has to freeze
the proposed sites before comparing with any direct targets.

carrier: catalytic_tape
geometry: small conflicting sets and necessary disclosures in an interval problem
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh theory218.py --check
hardware dependency: none
