# Can two readings tell when the gas needs a wrong prime weight?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh two_heights.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Among 166 products with a gas fit, 74 required an inaccurate
last weight and 92 allowed both accurate and inaccurate ones.
None forced the weight to be accurate.** A contradiction between
two gas readings can rule out a repair. It cannot flag any of
the 74 by itself. The same weight already passes every pair.

![The two readings both accept the original value and the repair on packet 27](TWO_HEIGHTS.png)

### What was compared

This is a new classification of three **previously disclosed**
bands, prompted by Neon's question about $t=5$ and $100$.
Use the midpoint predictions on [218–220](INTERVENTION218.md),
[220–222](DISCLOSURE220.md) and [222–224](DISCLOSURE222.md).
There were 35, 34 and 36 admissions. Of those, 35, 32 and 33
respectively had midpoint forecasts. Five abstentions remain
in the [inventory](check_heights_history.json). The 100 emissions
each supply ten tests, one for each last prime from 109 to 163.
The 1,000 rows share states, prefixes and comparison values.

In one test keep every earlier weight fixed at its estimate.
Vary the last one over $[-2,2]$. For each site require strictly
less than 10 ppm relative error on **both** direct meshes of
$L(s)/L(2.5)$. The sites are the real arguments 3.5 and 4.5,
then $2.5+it$ for $t=1,5,20,50,100$. These are gas ratios.
The held-out fourth zero is a different test on the critical line.

A weight is accurate if it is within .03 of **every** independent
estimate at that prime, allowing equality. Earlier weights pass
their own accuracy tests in all 166 feasible cases. We make
no inference about other products or a different tolerance.
The direct values are numerical references.

### What two readings missed

| Passing last weights at $t=5,100$ | No fit at seven | Only inaccurate at seven | Both kinds at seven |
|---|---:|---:|---:|
| None | 573 | 0 | 0 |
| Only inaccurate | 112 | 32 | 0 |
| Both kinds | 149 | 42 | 92 |

There were no cases with only accurate weights in either test.
The selected pair ruled out 573 of the 834 impossible products.
In 31 cases each site permitted a fit alone and the two
conflicted. The strongest fixed pair for rejecting products
in hindsight was $20,100$ with 653. Across all seven sites,
780 impossible products failed at an individual site. The
other 54 required a pair. Every impossible row had at least
one excluding pair.

On band 218–220, packet 12 at prime 163 illustrates a genuine
[contradiction between readings](DISCLOSURE218.md). Contrast it
with packet 27 at prime 139. Both $5$ and $100$ accept the
original weight near $-0.71643$ and the repair near $-0.77145$.
Adding the other readings leaves an upper bound near $-0.76386$.
Accuracy starts near $-0.74643$. Here $t=50$ is the **only**
single site that excludes the entire accurate interval.
On packet 28 at prime 157 that site is $t=100$.

Across the three bands all ten previously submitted interventions
passed their gas checks. All ten belong to the group of 74. Six
also met the original eligibility and guide-radius requirements.
The retrospective classification uses direct targets throughout,
independently of those guide assumptions. Keeping only eligible
emissions with valid guide radii gives 76 states and 760 tests.
Of these 631 were infeasible, 53 forced an inaccurate weight
and 76 permitted both kinds.

### Why one reading suffices once a fit exists

Let $S_i$ be the interval of last weights that pass a reading,
including its two mesh constraints and the design range. Each
cleared quadratic in this study had positive leading coefficient.
Let $A=[a,b]$ be a nonempty accuracy interval. Suppose $w$
passes **all** readings. Project $w$ to the nearest point of $A$.

If each site accepts some accurate $y_i$, that projected point
lies between $w$ and $y_i$ for every site. It must belong to
all the $S_i$. Consequently, if no accurate fit exists, **one
site by itself excludes the entire accuracy interval**.
The argument works for open passing intervals and does not
require a finite number of sites. It needs a common gas
witness and a separate accuracy interval. With neither, a
disagreement has a different meaning.

[FormalGen and Lean](AccuracyWitness.lean) checked this conditional
argument over rationals. The classification uses outward bounds
and independent interval arithmetic on the saved targets.
The Lean proof does not certify the numerical integrations.

### One decisive reading per case, five in a common list

In [57 of the 74 cases](check_heights_history.json) exactly one
site excluded all accurate answers. The distribution of those
unique sites was 2 at $t=1$, 7 at $5$, 12 at $20$, 24 at $50$ and
12 at $100$. Each site must therefore appear in any common menu
covering all 74. The five together suffice.

An [exhaustive comparison](height_menu_history.json) of all 128
subsets gives the following maximum coverage. These are
retrospective counts conditional on the existence of a gas fit
and on having the independent accuracy interval.

| Sites available | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cases exposed out of 74 | 0 | 34 | 53 | 65 | 72 | 74 | 74 | 74 |

The pair $5,100$ exposes 32 with the accuracy interval supplied.
The pair $50,100$ exposes 53. Knowing a short explanation exists
does not tell a blind observer where to look. The [prospective
supplement](HEIGHT_TRANSFER224.md) separates that problem from
the fixed [224–226 registration](TRANSFER224.md).

### Reproduction

From this directory use the same disk-backed Scratch and the
pinned Lean 4.35.0 toolchain as in [the previous replay](REPLAY222.md).
Run each command after the preceding one finishes.

~~~sh
bash ../compass_cpu.sh two_heights.py history --check
bash ../compass_cpu.sh check_heights.py history --check
bash ../compass_cpu.sh height_menu.py history --check
bash ../compass_cpu.sh figure_heights.py --check
~~~

The [first calculation](two_heights_history.json) uses integer
enclosures with outward roots and checks agreement with the
earlier feasibility and accuracy verdicts. The [second](check_heights.py)
rebuilds the factors and classifications from the same stored
inputs using 75-decimal complex intervals. It checks 21,000 pairs,
the witness values and all one-site exclusions. Both traversals
replay in reverse. All outputs use the original packet indices.

carrier: catalytic_tape
geometry: separate the existence of a gas fit from the accuracy of all its possible weights
tape-native loop: borrow and restore the frozen observations, intersect passing intervals, check independent witnesses
repro: bash ../compass_cpu.sh two_heights.py history --check
hardware dependency: none
