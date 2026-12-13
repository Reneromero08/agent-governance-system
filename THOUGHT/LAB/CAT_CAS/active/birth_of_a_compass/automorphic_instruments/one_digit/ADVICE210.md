# When does one bit replace a second gas measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh advice210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The useful bit identifies which test to run.** Suppose a rival
explains a measured gas ratio with a finite Euler product. Its
length is one of 11, 25, 27 or 28 factors. The observer knows
the packet and can choose one of seven independent ratios.
Can it reject the rival without knowing its length?

On [210–212](BAND210.md) the observer picked a site attaining
the largest certified minimum on every usable state. Even with
hindsight, one reading failed on state 26. On the unpadded
numerical targets, every two lengths share a site that rules out
both. No site rules out 25, 27 and 28 together. A graph of
incompatible pairs would miss this obstruction entirely.

![Which readings eliminate each rival](ADVICE210.png)

In the left table, $t=20$ eliminates 25 and 27 factors, $t=5$
eliminates 25 and 28, and $t=50$ eliminates 27 and 28. On the
right, padding the target removes the second pairing. A green
cell rules out every permitted weight vector for that length.
A gray cell has a passing vector. Each cell stands on its own.
When claiming a pair can be fooled we also require **one common
weight vector** to pass both sites on both numerical meshes.

## What the locked reader achieved

Use $W_j$ for the predicted normalized wave ratio and $P_{jk}$
for its point-product rival at site $j$ and length $k$. Sites
are $s=3.5,4.5$ and $s=2.5+it$ for $t=1,5,20,50,100$, all
normalized by $L(2.5)$. The four lengths end at 31, 97, 103,
107. These measurements lie in the convergent half-plane.
The critical-line zeros are a separate part of the
[identification experiment](BAND210.md).

The [registered reader](TRANSFER210.md) chose the site maximizing
$\min_k |P_{jk}/W_j-1|^2$ before seeing any measured ratio.
Computing seven forecasts is allowed. Buying one ratio assumes
the normalization is supplied. Full evaluation still computed
all seven. A success requires an exclusion at each length,
with relative error at least $10^{-5}$ over the entire expanded
box. Changing a point estimate after grading earns no credit.

| [Locked decisions](t210_decisions.json) | Original / 32 | With retries / 32 |
|---|---:|---:|
| Best fixed single site, chosen with hindsight | 21 | 22 |
| Choose between 50 and 100 | 25 | 28 |
| Choose for the 28-factor product only | 27 | 30 |
| Choose against all four lengths | **27** | **30** |
| Best one per packet with hindsight | 27 | 30 |
| Buy both 50 and 100, fixed from 208–210 | 25 | 28 |
| Buy both 20 and 50, selected from batch forecasts | 27 | 30 |
| Buy 20, 50 and 100, selected from batch forecasts | 28 | 31 |
| Buy a pair selected separately per packet | 28 | 31 |

State 17 failed its independent wave check. The first column
also counts three abstentions. The target for one reading was
at least 29/32 and strictly more than any fixed site. Only the
latter held on the original test. The new [menu design](MENU210.md)
followed the initial forecasts and preceded the gas answers.
The new pair missed one additional case under the original bound.

The old pair failed on states 27 and 26 at 25 factors, as
anticipated from the point products. It also failed on 14 at
28 factors. [Witnesses](t210_witnesses.json) give simultaneous
passing weights on both meshes for all three. On state 26 the
predicted winning site $t=20$ appeared 0.33% above the limit.
A feasible 28-factor vector brings it below 98.90% of the limit.
The preselected second site $t=50$ handles that length.

## A tighter bound after grading

Write $A$ and $D$ for products of local denominators at the
normalization and at the chosen site. The predicted ratio is
$A/D$. With target $R$, write $F=A-RD$. We bound
$|F|^2/|RD|^2$ using [integer enclosures](gas_boxes208.py).
The [input rules](gas_gap208.py) enclose comparison weights and
specified forecasts, padded by $5\times10^{-7}$. Each target
component encloses both meshes plus $10^{-7}$ on either side.
These are stipulated ranges. They do not enclose every possible
automorphic state by theorem.

Six individual comparisons remained open after searching for
passing vectors. Independent bounds on $A$ and $RD$ lose the
fact that the same weights enter both. The [refinement](support210.py)
uses a fixed real direction $u$ near an attainable complex
residual. Let $x$ include all weights and both target components.
For a box $X$ and anchor $x_0\in X$ use

$$
h=\inf u\cdot F(x_0)+\sum_i
\inf\big[(u\cdot \partial_i F)(X)(X_i-x_{0i})\big].
$$

The segment to each candidate stays in the box. Integrate the
directional derivative on that segment and apply Cauchy–Schwarz
to get

$$
\frac{|F(x)|^2}{|R D(x)|^2}
\ge \frac{\max(0,h)^2}{\|u\|^2\sup_X |R D|^2}.
$$

An anchor need not be optimal. We differentiate the shared
residual before bounding changes. The [six new bounds](t210_support.json)
all exclude. For the two open cells on state 11 at 28 factors,
the older bounds were 0.975 and 0.945 times the limit. The new
ones are 1.225 and 1.056 times the limit. Thus the batch pair
20 and 50 covers all **31 usable states** in this later analysis.
The registered row stays 30/32 with retries.

## Exact cost in these seven sites

With both observation sites paid for, different sites may
exclude different lengths. Across the two panels there are
33 earlier and 31 later usable states, including retries.
These are retrospective comparisons conditional on the boxes.

* On 208–210 the fixed pair 50 and 100 covered every state and
  length. The smallest margin was 1.19% above threshold.
* On 210–212 the fixed pair 20 and 50 covered all usable cases
  after refinement. Its smallest margin was 13.13% above
  threshold. All twenty competing pairs have a direct common
  passing assignment somewhere in that panel.
* Across both bands three sites suffice, 20, 50 and 100. Every
  fixed pair fails. State 7 on the earlier band defeats 20 and
  50 together with a 28-factor product. The [cross-band check](t210_cover.json)
  moves its endpoint weights inward before verifying both sites.
  This establishes the minimum cardinality. It does not establish
  uniqueness of the triple or predict it will cover other bands.

## What a message must preserve

For a given packet let $E_k$ contain sites that exclude length
$k$. A set $B$ of lengths can share a reading exactly when
$\bigcap_{k\in B} E_k$ is nonempty. A code mapping lengths to
messages works precisely when every message class has that
property on every packet. Equivalently, it must split every
subset with empty intersection. In a finite problem it suffices
to split the inclusion-minimal such subsets. These subsets are
the edges of a hypergraph. A successful code is a coloring
with no monochromatic edge. The [Lean proof](ProbeAdvice.lean)
establishes the criterion, its preservation under finer messages
and the two concrete obstruction rules.

Allow an external source to send a bit about the **rival length**
before selecting one ratio. This bit is additional information.
For each message the reader maximizes its predicted worst
separation over just the compatible lengths. [Checking every
split](t210_ambiguity.json) yields the following exact distinction.

| Target | Minimal obstructing lengths on state 26 | Working binary splits | Working partitions of any size |
|---|---|---:|---:|
| Both mesh values | 25, 27, 28 | 6 / 7 | 13 / 15 |
| Both meshes with component padding | 25, 28 | 4 / 7 | 10 / 15 |

Across all 64 usable cases, the same binary split works
whenever it works on state 26. The other 63 admit a single
reading without advice. One usable question with padding is
**“Does the product include 107?”** For state 26 the predicted
policy uses 100 if yes and 20 otherwise. The four working
splits all give 25 and 28 different messages. Seven splits
were tested after seeing outcomes. No bit was supplied during
the original run.

At $t=5$ and 28 factors, the direct lower bound is 1.00936
times the cutoff. The padded box admits a point at most
0.99535 times the cutoff. Nested target rectangles give
a monotone loss of exclusion. The cell still excludes at
$6.6623\times10^{-8}$ padding per component and admits a
point by $6.6672\times10^{-8}$. The bracket follows from
two endpoint certificates. It does not assume a monotone
optimization algorithm. The padding expresses an uncertainty
allowance. The observed mesh differences were much smaller.

## How far is the decision from having a saddle?

For a table $M$ of squared separations in units of $10^{-10}$,
write $a=\max_j\min_k M_{jk}$ and $b=\min_k\max_j M_{jk}$.
A hidden length matters at this cutoff when $a<1\le b$.
The [game theorem](ProbeGame.lean) gives the exact least
entrywise uniform perturbation to a table with a saddle,
$(b-a)/2$. The lower bound follows by testing a proposed saddle
row and column against the original extrema. For attainment,
move every entry in $[a,b]$ to the midpoint and leave all
others alone. This is a distance between score tables. It
does not measure movement of physical parameters.

For a true infimum table enclosed between $L$ and $U$, the
distance is at least $\max(0,(b_L-a_U)/2)$. Seven usable
states have a strictly positive bound even before refinement.
On 26 the distance lies between 0.38555 and 0.54613 in squared
tolerance units. A positive distance alone need not change
a decision at this particular cutoff.

If predicted site minima err by at most $e$, selecting the
largest loses at most $2e$. The range of the signed discrepancies
minus the predicted top-two gap, clipped below at zero, gives
a tighter regret bound. On 31 usable outputs the two sufficient
tests certified the winner 24 and 27 times. The selected site
actually attained the best minimum all 31 times. These
diagnostics use the answers and cannot guide the original choice.

See [replay and proof scope](REPLAY210.md). A useful new test
would fix the message about 107 and the three-site menu before
the next panel, then search specifically for a packet where
one of the two message classes lacks a common reading.

carrier: catalytic_tape
geometry: sets of lengths sharing a separating measurement and the messages that preserve them
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh advice210.py --check
hardware dependency: none
